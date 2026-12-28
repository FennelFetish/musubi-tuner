"""Krea 2 loss-mask sidecar discovery, reduction and training switches.

Masks use OneTrainer's sidecar convention: ``image.jpg`` has a mask next to it at
``image-masklabel.png``. The label is configurable with an environment variable so this
fork-local feature does not need command-line plumbing.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
from PIL import Image
from musubi_tuner.utils import cv2_compat  # noqa: F401 - must be imported before `import cv2`
import cv2

MASK_SUFFIX_ENV = "MUSUBI_KREA2_MASK_SUFFIX"
DEFAULT_MASK_SUFFIX = "-masklabel.png"
MASK_AGG_ENV = "MUSUBI_KREA2_MASK_AGG"
DEFAULT_MASK_AGG = "min"
MASKED_LOSS_ENV = "MUSUBI_KREA2_MASKED_LOSS"
MASKED_LOSS_NORMALIZE_ENV = "MUSUBI_KREA2_MASKED_LOSS_NORMALIZE"

MASK_AGGREGATIONS = ("min", "max", "mean", "median")
MASK_SPATIAL_FACTOR = 8  # Qwen-Image VAE f8


def get_mask_file_suffix() -> str:
    """Returns the full filename suffix."""
    label = os.environ.get(MASK_SUFFIX_ENV, DEFAULT_MASK_SUFFIX).strip()
    if not label:
        raise ValueError(f"{MASK_SUFFIX_ENV} must not be empty")
    if os.path.basename(label) != label or (os.altsep is not None and os.altsep in label):
        raise ValueError(f"{MASK_SUFFIX_ENV} must be a filename suffix, not a path: {label!r}")
    return label


def is_mask_filename(filename: str, file_suffix: Optional[str] = None) -> bool:
    """Returns True for any file with the mask suffix, whether or not its image exists."""
    suffix = file_suffix if file_suffix is not None else get_mask_file_suffix()
    return os.path.basename(filename).endswith(suffix)


def get_mask_path(image_path: str, file_suffix: Optional[str] = None) -> str:
    suffix = file_suffix if file_suffix is not None else get_mask_file_suffix()
    return os.path.splitext(image_path)[0] + suffix


def get_mask_aggregation_mode() -> str:
    mode = os.environ.get(MASK_AGG_ENV, DEFAULT_MASK_AGG).strip().casefold()
    if mode not in MASK_AGGREGATIONS:
        raise ValueError(f"{MASK_AGG_ENV} must be one of {MASK_AGGREGATIONS}, got {mode!r}")
    return mode


def _get_bool_env(name: str) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return False
    value = raw.strip().casefold()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"{name} must be a boolean (1/0, true/false), got {raw!r}")


def is_masked_loss_enabled() -> bool:
    return _get_bool_env(MASKED_LOSS_ENV)


def is_masked_loss_normalized() -> bool:
    return _get_bool_env(MASKED_LOSS_NORMALIZE_ENV)


def resize_mask_to_bucket(mask: np.ndarray, bucket_size: tuple[int, int]) -> np.ndarray:
    """Resizes a 2D mask to the bucket geometry with nearest-neighbor interpolation.

    Uses the same scale and centre crop as ``resize_image_to_bucket`` so the mask stays
    aligned with the training image. ``bucket_size`` is ``(width, height)``.
    """
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2D (H, W), got shape {mask.shape}")
    bucket_width, bucket_height = bucket_size
    source_height, source_width = mask.shape

    scale = max(bucket_width / source_width, bucket_height / source_height)
    resized_width = int(source_width * scale + 0.5)
    resized_height = int(source_height * scale + 0.5)

    if (resized_width, resized_height) != (source_width, source_height):
        mask = cv2.resize(mask, (resized_width, resized_height), interpolation=cv2.INTER_NEAREST)

    crop_left = (resized_width - bucket_width) // 2
    crop_top = (resized_height - bucket_height) // 2
    return mask[crop_top : crop_top + bucket_height, crop_left : crop_left + bucket_width]


def reduce_mask_to_latent(mask: np.ndarray, mode: str) -> np.ndarray:
    """Aggregates each 8x8 block of a [0, 1] pixel mask into one latent cell."""
    if mode not in MASK_AGGREGATIONS:
        raise ValueError(f"invalid mask aggregation mode: {mode!r}")

    height, width = mask.shape
    if height % MASK_SPATIAL_FACTOR != 0 or width % MASK_SPATIAL_FACTOR != 0:
        raise ValueError(f"mask dimensions {height}x{width} must be divisible by {MASK_SPATIAL_FACTOR} for the latent grid")

    blocks = mask.reshape(
        height // MASK_SPATIAL_FACTOR,
        MASK_SPATIAL_FACTOR,
        width // MASK_SPATIAL_FACTOR,
        MASK_SPATIAL_FACTOR,
    )
    if mode == "min":
        reduced = blocks.min(axis=(1, 3))
    elif mode == "max":
        reduced = blocks.max(axis=(1, 3))
    elif mode == "mean":
        reduced = blocks.mean(axis=(1, 3), dtype=np.float32)
    else:
        reduced = np.median(blocks, axis=(1, 3))
    return np.ascontiguousarray(reduced, dtype=np.float32)


def load_and_reduce_mask(
    mask_path: str,
    source_size: tuple[int, int],
    bucket_size: tuple[int, int],
    mode: str,
) -> np.ndarray:
    """Loads a source mask, aligns it to the training geometry and reduces it to latent size."""
    with Image.open(mask_path) as mask_image:
        if mask_image.size != source_size:
            raise ValueError(f"mask {mask_path} has size {mask_image.size}, expected source image size {source_size}")

        first = mask_image if mask_image.mode == "L" else mask_image.getchannel(0)
        mask = np.asarray(first, dtype=np.float32) / 255.0

    mask = resize_mask_to_bucket(mask, bucket_size)
    reduced = reduce_mask_to_latent(mask, mode)
    if not np.any(reduced > 0.0):
        raise ValueError(f"mask {mask_path} is all zero after reduction to the latent grid")
    return reduced
