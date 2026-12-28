"""Cache image latents for Krea 2 (K2) training.

K2 uses the *same* Qwen-Image VAE as musubi's qwen_image integration, and the same
latent normalization (`(raw - mean) / std`), so this reuses `qwen_image_utils.load_vae`
and `encode_pixels_to_latents` directly. Plain text-to-image only (no control/edit).
"""

import logging
import os
from typing import List, Optional

import torch

from musubi_tuner.dataset import config_utils
from musubi_tuner.dataset.config_utils import BlueprintGenerator, ConfigSanitizer
from musubi_tuner.dataset.image_video_dataset import ItemInfo, save_latent_cache_krea2
from musubi_tuner.dataset.architectures import ARCHITECTURE_KREA2
from musubi_tuner.krea2 import krea2_mask
from musubi_tuner.qwen_image import qwen_image_utils
from musubi_tuner.qwen_image import qwen_image_autoencoder_kl
import musubi_tuner.cache_latents as cache_latents

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def encode_and_save_batch(
    vae: qwen_image_autoencoder_kl.AutoencoderKLQwenImage,
    batch: List[ItemInfo],
    include_loss_masks: bool = False,
    mask_suffix: Optional[str] = None,
    mask_aggregation: str = krea2_mask.DEFAULT_MASK_AGG,
):
    # Stack batch into (B, C, 1, H, W) in RGB order, normalized to [-1, 1].
    contents = []
    for item in batch:
        content = item.content
        content = content[0] if isinstance(content, list) else content  # (H, W, C)
        contents.append(torch.from_numpy(content))
    contents = torch.stack(contents, dim=0)  # (B, H, W, C)
    contents = contents.permute(0, 3, 1, 2)  # (B, C, H, W)
    contents = contents.unsqueeze(2)  # (B, C, 1, H, W), Qwen-Image VAE needs F axis
    contents = contents / 127.5 - 1.0  # normalize to [-1, 1]

    with torch.no_grad():
        latents = vae.encode_pixels_to_latents(contents.to(vae.device, dtype=vae.dtype))  # (B, C, 1, H, W)

    suffix = mask_suffix if mask_suffix is not None else krea2_mask.get_mask_file_suffix()
    for b, item in enumerate(batch):
        target_latent = latents[b]  # (C, 1, H, W)

        loss_mask = None
        if include_loss_masks:
            latent_h, latent_w = target_latent.shape[-2:]
            mask_path = krea2_mask.get_mask_path(item.item_key, suffix)
            if os.path.isfile(mask_path):
                bucket_width, bucket_height = item.content.shape[1], item.content.shape[0]
                loss_mask = torch.from_numpy(
                    krea2_mask.load_and_reduce_mask(
                        mask_path,
                        item.original_size,
                        (bucket_width, bucket_height),
                        mask_aggregation,
                    )
                )
            else:
                loss_mask = torch.ones((latent_h, latent_w), dtype=torch.float32)

        print(
            f"Saving cache for item {item.item_key} at {item.latent_cache_path}, latents shape: {target_latent.shape}"
            + (f", loss mask shape: {loss_mask.shape}" if loss_mask is not None else "")
        )
        save_latent_cache_krea2(item_info=item, latent=target_latent, loss_mask=loss_mask)


def main():
    parser = cache_latents.setup_parser_common()
    parser = cache_latents.hv_setup_parser(parser)  # VAE

    args = parser.parse_args()

    if args.vae_dtype is not None:
        raise ValueError("VAE dtype is not supported in Krea 2 (uses the Qwen-Image VAE default).")

    device = args.device if hasattr(args, "device") and args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)

    # Load dataset config
    blueprint_generator = BlueprintGenerator(ConfigSanitizer())
    logger.info(f"Load dataset config from {args.dataset_config}")
    user_config = config_utils.load_user_config(args.dataset_config)
    blueprint = blueprint_generator.generate(user_config, args, architecture=ARCHITECTURE_KREA2)
    train_dataset_group = config_utils.generate_dataset_group_by_blueprint(blueprint.dataset_group)

    datasets = train_dataset_group.datasets

    if args.debug_mode is not None:
        cache_latents.show_datasets(
            datasets, args.debug_mode, args.console_width, args.console_back, args.console_num_images, fps=16
        )
        return

    assert args.vae is not None, "VAE checkpoint is required"

    source_image_paths = []
    for dataset in datasets:
        source_image_paths.extend(dataset.datasource.get_source_image_paths())

    mask_suffix = krea2_mask.get_mask_file_suffix()
    mask_aggregation = krea2_mask.get_mask_aggregation_mode()

    mask_count = sum(os.path.isfile(krea2_mask.get_mask_path(path, mask_suffix)) for path in source_image_paths)
    include_loss_masks = mask_count > 0
    if include_loss_masks:
        logger.info(
            f"Found {mask_count} loss mask(s) for {len(source_image_paths)} image(s); "
            f"caching loss masks with {mask_aggregation!r} aggregation"
        )
    else:
        logger.info(f"No loss mask sidecars found with suffix {mask_suffix!r}; caching latents without loss masks")

    logger.info(f"Loading VAE model from {args.vae}")
    vae = qwen_image_utils.load_vae(args.vae, 3, device=device, disable_mmap=True)
    vae.to(device)

    def encode(batch: List[ItemInfo]):
        encode_and_save_batch(
            vae,
            batch,
            include_loss_masks=include_loss_masks,
            mask_suffix=mask_suffix,
            mask_aggregation=mask_aggregation,
        )

    cache_latents.encode_datasets(datasets, encode, args)


if __name__ == "__main__":
    main()
