import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

from musubi_tuner.dataset.architectures import ARCHITECTURE_KREA2
from musubi_tuner.dataset.datasources import ImageDirectoryDatasource
from musubi_tuner.dataset.image_video_dataset import ImageDataset, ItemInfo
from musubi_tuner.dataset.media_utils import glob_images
from musubi_tuner.krea2 import krea2_mask
from musubi_tuner.krea2_cache_latents import encode_and_save_batch
from musubi_tuner.krea2_train_network import Krea2NetworkTrainer
from musubi_tuner.training.trainer_base import DiTOutput


def test_mask_suffix_default_and_custom(monkeypatch):
    monkeypatch.delenv(krea2_mask.MASK_SUFFIX_ENV, raising=False)
    assert krea2_mask.get_mask_file_suffix() == "-masklabel.png"
    assert krea2_mask.is_mask_filename("foo-masklabel.png")
    assert not krea2_mask.is_mask_filename("foo.png")

    monkeypatch.setenv(krea2_mask.MASK_SUFFIX_ENV, "-custom_mask.PNG")
    suffix = krea2_mask.get_mask_file_suffix()
    assert suffix == "-custom_mask.PNG"
    assert krea2_mask.is_mask_filename("foo-custom_mask.PNG", suffix)
    assert not krea2_mask.is_mask_filename("foo-custom_mask.png", suffix)
    assert krea2_mask.get_mask_path("/images/foo.bar.jpg", suffix) == "/images/foo.bar-custom_mask.PNG"


def test_glob_and_datasource_exclude_orphan_masks(tmp_path):
    for name in ("a.jpg", "b.png", "a-masklabel.png", "orphan-masklabel.png"):
        (tmp_path / name).touch()

    paths = glob_images(str(tmp_path), excluded_suffixes=("-masklabel.png",))
    assert [os.path.basename(path) for path in paths] == ["a.jpg", "b.png"]

    datasource = ImageDirectoryDatasource(str(tmp_path), excluded_image_suffixes=("-masklabel.png",))
    assert [os.path.basename(path) for path in datasource.image_paths] == ["a.jpg", "b.png"]

    dataset = ImageDataset(
        resolution=(64, 64),
        caption_extension=None,
        batch_size=1,
        num_repeats=1,
        enable_bucket=False,
        bucket_no_upscale=False,
        image_directory=str(tmp_path),
        architecture=ARCHITECTURE_KREA2,
    )
    assert [os.path.basename(path) for path in dataset.datasource.get_source_image_paths()] == ["a.jpg", "b.png"]


def test_mask_aggregation_modes():
    mask = np.full((16, 16), 0.25, dtype=np.float32)
    mask[:8, :8] = 0.5
    mask[0, 0] = 0.0
    mask[7, 7] = 0.8
    mask[8:, :8] = 0.75
    mask[8:, 8:] = 0.0
    mask[15, 15] = 1.0

    expected_mean = np.array(
        [
            [mask[:8, :8].mean(), 0.25],
            [0.75, mask[8:, 8:].mean()],
        ],
        dtype=np.float32,
    )

    np.testing.assert_allclose(krea2_mask.reduce_mask_to_latent(mask, "min"), [[0.0, 0.25], [0.75, 0.0]])
    np.testing.assert_allclose(krea2_mask.reduce_mask_to_latent(mask, "max"), [[0.8, 0.25], [0.75, 1.0]])
    np.testing.assert_allclose(krea2_mask.reduce_mask_to_latent(mask, "mean"), expected_mean)
    np.testing.assert_allclose(krea2_mask.reduce_mask_to_latent(mask, "median"), [[0.5, 0.25], [0.75, 0.0]])

    with pytest.raises(ValueError, match="divisible"):
        krea2_mask.reduce_mask_to_latent(np.ones((15, 16), dtype=np.float32), "min")


def test_load_mask_geometry_and_all_zero_rejection(tmp_path):
    mask_path = tmp_path / "image-masklabel.png"
    source = np.zeros((16, 32), dtype=np.uint8)
    source[:, 8:24] = 255  # centre survives the horizontal centre crop
    Image.fromarray(source).save(mask_path)

    reduced = krea2_mask.load_and_reduce_mask(str(mask_path), source_size=(32, 16), bucket_size=(16, 16), mode="min")
    np.testing.assert_array_equal(reduced, np.ones((2, 2), dtype=np.float32))

    full_size = krea2_mask.load_and_reduce_mask(str(mask_path), source_size=(32, 16), bucket_size=(32, 16), mode="mean")
    np.testing.assert_array_equal(full_size, [[0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0]])

    with pytest.raises(ValueError, match="expected source image size"):
        krea2_mask.load_and_reduce_mask(str(mask_path), source_size=(16, 16), bucket_size=(16, 16), mode="min")

    Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(mask_path)
    with pytest.raises(ValueError, match="all zero"):
        krea2_mask.load_and_reduce_mask(str(mask_path), source_size=(16, 16), bucket_size=(16, 16), mode="min")


class _FakeVAE:
    device = torch.device("cpu")
    dtype = torch.float32

    def encode_pixels_to_latents(self, pixels):
        batch, _, frames, height, width = pixels.shape
        return torch.zeros(batch, 4, frames, height // 8, width // 8, dtype=torch.float32)


def _make_cache_item(tmp_path, name):
    source_path = tmp_path / f"{name}.jpg"
    Image.fromarray(np.full((16, 16, 3), 128, dtype=np.uint8)).save(source_path)
    cache_path = tmp_path / "cache" / f"{name}_0016x0016_krea2.safetensors"
    item = ItemInfo(
        str(source_path),
        "",
        (16, 16),
        (16, 16),
        content=np.full((16, 16, 3), 128, dtype=np.uint8),
        latent_cache_path=str(cache_path),
    )
    return item


def test_caching_adds_masks_and_missing_sidecar_gets_ones(tmp_path):
    masked_item = _make_cache_item(tmp_path, "masked")
    plain_item = _make_cache_item(tmp_path, "plain")
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[:8, :8] = 255
    Image.fromarray(mask).save(tmp_path / "masked-masklabel.png")

    encode_and_save_batch(
        _FakeVAE(),
        [masked_item, plain_item],
        include_loss_masks=True,
        mask_suffix="-masklabel.png",
        mask_aggregation="min",
    )

    masked_cache = load_file(masked_item.latent_cache_path)
    plain_cache = load_file(plain_item.latent_cache_path)
    np.testing.assert_array_equal(masked_cache["loss_mask"].numpy(), [[1.0, 0.0], [0.0, 0.0]])
    np.testing.assert_array_equal(plain_cache["loss_mask"].numpy(), np.ones((2, 2), dtype=np.float16))

    all_zero_item = _make_cache_item(tmp_path, "zero")
    Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(tmp_path / "zero-masklabel.png")
    with pytest.raises(ValueError, match="all zero"):
        encode_and_save_batch(
            _FakeVAE(),
            [all_zero_item],
            include_loss_masks=True,
            mask_suffix="-masklabel.png",
            mask_aggregation="min",
        )


def _make_trainer(masked=True, normalize=False):
    trainer = Krea2NetworkTrainer()
    trainer.masked_loss_enabled = masked
    trainer.masked_loss_normalize = normalize
    return trainer


def _loss_args():
    return SimpleNamespace(weighting_scheme="none")


def _loss_output(pred, target, mask):
    extra = {} if mask is None else {"loss_mask": mask}
    return DiTOutput(pred=pred, target=target, extra=extra)


def test_masked_loss_weighting_and_normalization():
    # B=2, C=2, F=1, H=W=2. Constant MSE: image 0 is 1, image 1 is 3.
    pred = torch.zeros(2, 2, 1, 2, 2)
    target = torch.ones_like(pred)
    target[1] *= 3.0**0.5  # image 1 has per-element MSE 3
    mask = torch.ones(2, 2, 2)
    mask[1] = 0.25  # one of four spatial cells, i.e. 25% of the supervised area

    timesteps = torch.ones(2)
    args = _loss_args()

    unnormalized_trainer = _make_trainer(masked=True, normalize=False)
    unnormalized, _ = unnormalized_trainer.compute_loss(
        args, _loss_output(pred, target, mask), timesteps, None, torch.float32, torch.float32, 0
    )
    # image 0: 8 elements at loss 1; image 1: 2 elements at loss 3 -> (8 + 6) / 16.
    assert torch.allclose(unnormalized, torch.tensor(14.0 / 16.0))

    normalized_trainer = _make_trainer(masked=True, normalize=True)
    normalized, _ = normalized_trainer.compute_loss(
        args, _loss_output(pred, target, mask), timesteps, None, torch.float32, torch.float32, 0
    )
    # Per-image mean over supervised area: image 0 -> 1, image 1 -> 3, average -> 2.
    assert torch.allclose(normalized, torch.tensor(2.0))


def test_all_ones_mask_matches_unmasked_loss_and_shape_is_checked():
    torch.manual_seed(0)
    pred = torch.randn(2, 2, 1, 2, 2)
    target = torch.randn_like(pred)
    timesteps = torch.ones(2)
    args = _loss_args()

    base = _make_trainer(masked=False)
    base_loss, _ = base.compute_loss(args, _loss_output(pred, target, None), timesteps, None, torch.float32, torch.float32, 0)
    for normalize in (False, True):
        trainer = _make_trainer(masked=True, normalize=normalize)
        masked_loss, _ = trainer.compute_loss(
            args,
            _loss_output(pred, target, torch.ones(2, 2, 2)),
            timesteps,
            None,
            torch.float32,
            torch.float32,
            0,
        )
        assert torch.allclose(masked_loss, base_loss)

    trainer = _make_trainer(masked=True)
    with pytest.raises(ValueError, match="does not match"):
        trainer.compute_loss(
            args,
            _loss_output(pred, target, torch.ones(2, 3, 2)),
            timesteps,
            None,
            torch.float32,
            torch.float32,
            0,
        )
    with pytest.raises(ValueError, match="no 'loss_mask'"):
        trainer.compute_loss(
            args,
            _loss_output(pred, target, None),
            timesteps,
            None,
            torch.float32,
            torch.float32,
            0,
        )


def test_training_env_switches(monkeypatch):
    monkeypatch.setenv(krea2_mask.MASKED_LOSS_ENV, "1")
    monkeypatch.setenv(krea2_mask.MASKED_LOSS_NORMALIZE_ENV, "true")
    assert krea2_mask.is_masked_loss_enabled()
    assert krea2_mask.is_masked_loss_normalized()

    monkeypatch.setenv(krea2_mask.MASKED_LOSS_ENV, "maybe")
    with pytest.raises(ValueError, match="boolean"):
        krea2_mask.is_masked_loss_enabled()
