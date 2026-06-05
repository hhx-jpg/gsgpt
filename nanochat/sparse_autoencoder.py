"""
GSGPT sparse 3D convolutional AutoEncoder backbone.

This module keeps the real MinkowskiEngine implementation path intact, but
imports MinkowskiEngine lazily so local CPU-only debugging can still validate
configuration and non-ME helpers.
"""

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

from .autoencoder import LFQ
from .gaussian_grid import OBJECT_FEATURE_DIM, SCENE_FEATURE_DIM

try:
    import MinkowskiEngine as ME
except ImportError:  # pragma: no cover - exercised only on machines without ME
    ME = None


Mode = Literal["scene", "object"]


def is_minkowski_available() -> bool:
    return ME is not None


def require_minkowski():
    if ME is None:
        raise ImportError(
            "MinkowskiEngine is required for Sparse3DAutoencoder. "
            "Install it in the CUDA/Linux environment used for final training."
        )
    return ME


@dataclass(frozen=True)
class AutoencoderConfig:
    mode: Mode
    input_channels: int
    stem_channels: int
    encoder_channels: tuple[int, ...]
    bottleneck_channels: int
    latent_channels: int
    decoder_stem_channels: int
    decoder_channels: tuple[int, ...]
    decoded_feature_dim: int
    codebook_size: int
    downsample_stages: int


def resolve_autoencoder_config(
    mode: Mode = "scene",
    *,
    input_channels: int | None = None,
    latent_channels: int = 4,
    codebook_size: int = 4096,
) -> AutoencoderConfig:
    if mode not in {"scene", "object"}:
        raise ValueError(f"mode must be 'scene' or 'object', got {mode!r}")

    expected_input = SCENE_FEATURE_DIM if mode == "scene" else OBJECT_FEATURE_DIM
    if input_channels is None:
        input_channels = expected_input
    if input_channels != expected_input:
        raise ValueError(f"{mode} autoencoder expects input_channels={expected_input}, got {input_channels}")

    if mode == "scene":
        encoder_channels = (256, 512, 512)
        decoder_channels = (512, 256, 128)
    else:
        encoder_channels = (256, 512)
        decoder_channels = (256, 128)

    return AutoencoderConfig(
        mode=mode,
        input_channels=input_channels,
        stem_channels=128,
        encoder_channels=encoder_channels,
        bottleneck_channels=512,
        latent_channels=latent_channels,
        decoder_stem_channels=512,
        decoder_channels=decoder_channels,
        decoded_feature_dim=128,
        codebook_size=codebook_size,
        downsample_stages=len(encoder_channels),
    )


class ResBlock(nn.Module):
    """Sparse residual block with optional 1x1 skip projection."""

    def __init__(self, in_ch: int, out_ch: int | None = None, dimension: int = 3):
        super().__init__()
        me = require_minkowski()
        out_ch = out_ch or in_ch
        self.conv1 = me.MinkowskiConvolution(in_ch, out_ch, kernel_size=3, dimension=dimension)
        self.bn1 = me.MinkowskiBatchNorm(out_ch)
        self.conv2 = me.MinkowskiConvolution(out_ch, out_ch, kernel_size=3, dimension=dimension)
        self.bn2 = me.MinkowskiBatchNorm(out_ch)
        self.relu = me.MinkowskiReLU()
        self.skip = None
        if in_ch != out_ch:
            self.skip = me.MinkowskiConvolution(in_ch, out_ch, kernel_size=1, dimension=dimension)

    def forward(self, x):
        residual = self.skip(x) if self.skip is not None else x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + residual
        return self.relu(out)


class DownBlock(nn.Module):
    """Two residual blocks followed by stride-2 sparse convolution."""

    def __init__(self, in_ch: int, out_ch: int, dimension: int = 3):
        super().__init__()
        me = require_minkowski()
        self.res1 = ResBlock(in_ch, out_ch, dimension)
        self.res2 = ResBlock(out_ch, out_ch, dimension)
        self.down = nn.Sequential(
            me.MinkowskiConvolution(out_ch, out_ch, kernel_size=3, stride=2, dimension=dimension),
            me.MinkowskiBatchNorm(out_ch),
            me.MinkowskiReLU(),
        )

    def forward(self, x):
        x = self.res1(x)
        x = self.res2(x)
        return self.down(x)


class UpBlock(nn.Module):
    """Two residual blocks followed by generative transpose convolution."""

    def __init__(self, in_ch: int, out_ch: int, dimension: int = 3):
        super().__init__()
        me = require_minkowski()
        self.res1 = ResBlock(in_ch, out_ch, dimension)
        self.res2 = ResBlock(out_ch, out_ch, dimension)
        self.up = me.MinkowskiGenerativeConvolutionTranspose(
            out_ch,
            out_ch,
            kernel_size=3,
            stride=2,
            dimension=dimension,
        )
        self.occ_head = me.MinkowskiConvolution(out_ch, 1, kernel_size=1, dimension=dimension)

    def forward(self, x):
        x = self.res1(x)
        x = self.res2(x)
        x = self.up(x)
        occ_logits = self.occ_head(x)
        return x, occ_logits


class Sparse3DAutoencoder(nn.Module):
    """
    GSGPT sparse CNN AutoEncoder backbone.

    Scene path:
      224 -> 128 -> 256 -> 512 -> 512 -> latent 4

    Object path:
      416 -> 128 -> 256 -> 512 -> latent 4

    LFQ currently receives 4-channel latents. Until Step 4 moves the inferred
    4 -> 12 bits -> 4 mapping into LFQ itself, this module projects the current
    LFQ bit output back to 4 channels for the decoder.
    """

    def __init__(
        self,
        in_channels: int | None = None,
        *,
        mode: Mode = "scene",
        latent_channels: int = 4,
        codebook_size: int = 4096,
        dimension: int = 3,
    ):
        super().__init__()
        me = require_minkowski()
        self.config = resolve_autoencoder_config(
            mode=mode,
            input_channels=in_channels,
            latent_channels=latent_channels,
            codebook_size=codebook_size,
        )
        cfg = self.config
        self.mode = cfg.mode
        self.in_channels = cfg.input_channels
        self.latent_channels = cfg.latent_channels
        self.codebook_size = cfg.codebook_size

        self.stem = nn.Sequential(
            me.MinkowskiConvolution(cfg.input_channels, cfg.stem_channels, kernel_size=3, dimension=dimension),
            me.MinkowskiBatchNorm(cfg.stem_channels),
            me.MinkowskiReLU(),
        )

        encoder_blocks = []
        prev = cfg.stem_channels
        for out_ch in cfg.encoder_channels:
            encoder_blocks.append(DownBlock(prev, out_ch, dimension))
            prev = out_ch
        self.encoder_blocks = nn.ModuleList(encoder_blocks)
        self.bottleneck = ResBlock(prev, cfg.bottleneck_channels, dimension)
        self.to_latent = me.MinkowskiConvolution(
            cfg.bottleneck_channels,
            cfg.latent_channels,
            kernel_size=1,
            dimension=dimension,
        )

        self.lfq = LFQ(in_channels=cfg.latent_channels, codebook_size=cfg.codebook_size)
        self.lfq_to_latent = nn.Linear(self.lfq.codebook_dim, cfg.latent_channels)

        self.from_latent = nn.Sequential(
            me.MinkowskiConvolution(cfg.latent_channels, cfg.decoder_stem_channels, kernel_size=3, dimension=dimension),
            me.MinkowskiBatchNorm(cfg.decoder_stem_channels),
            me.MinkowskiReLU(),
        )

        decoder_blocks = []
        prev = cfg.decoder_stem_channels
        for out_ch in cfg.decoder_channels:
            decoder_blocks.append(UpBlock(prev, out_ch, dimension))
            prev = out_ch
        self.decoder_blocks = nn.ModuleList(decoder_blocks)

        self.dec_final = nn.Sequential(
            ResBlock(prev, cfg.decoded_feature_dim, dimension),
            ResBlock(cfg.decoded_feature_dim, cfg.decoded_feature_dim, dimension),
        )

        # Temporary simple prediction heads. Step 5 replaces these with the
        # Appendix C residual MLP heads and adds offset/color-specific outputs.
        self.head_scales = me.MinkowskiConvolution(cfg.decoded_feature_dim, 3, kernel_size=1, dimension=dimension)
        self.head_rotations = me.MinkowskiConvolution(cfg.decoded_feature_dim, 4, kernel_size=1, dimension=dimension)
        self.head_opacities = me.MinkowskiConvolution(cfg.decoded_feature_dim, 1, kernel_size=1, dimension=dimension)
        attr_tail_dim = 12 if cfg.mode == "object" else 3
        self.head_tail = me.MinkowskiConvolution(cfg.decoded_feature_dim, attr_tail_dim, kernel_size=1, dimension=dimension)

    def encode(self, sparse_tensor):
        x = self.stem(sparse_tensor)
        for block in self.encoder_blocks:
            x = block(x)
        x = self.bottleneck(x)
        return self.to_latent(x)

    def quantize(self, latent_sparse):
        me = require_minkowski()
        bit_features, indices = self.lfq(latent_sparse.F)
        quantized_latents = self.lfq_to_latent(bit_features)
        quantized_sparse = me.SparseTensor(
            features=quantized_latents,
            coordinate_map_key=latent_sparse.coordinate_map_key,
            coordinate_manager=latent_sparse.coordinate_manager,
        )
        return quantized_sparse, quantized_latents, indices

    def decode(self, quantized_sparse):
        x = self.from_latent(quantized_sparse)
        occ_logits = []
        for block in self.decoder_blocks:
            x, occ = block(x)
            occ_logits.append(occ)
        decoded = self.dec_final(x)
        return decoded, occ_logits

    def forward(self, sparse_tensor):
        latent_sparse = self.encode(sparse_tensor)
        quantized_sparse, quantized_latents, indices = self.quantize(latent_sparse)
        decoded, occ_logits = self.decode(quantized_sparse)

        pred_scales = self.head_scales(decoded).F
        pred_rotations = self.head_rotations(decoded).F
        pred_opacities = self.head_opacities(decoded).F
        pred_tail = self.head_tail(decoded).F

        return (
            quantized_latents,
            indices,
            pred_scales,
            pred_rotations,
            pred_opacities,
            pred_tail,
            occ_logits,
        )


if __name__ == "__main__":
    for mode in ("scene", "object"):
        cfg = resolve_autoencoder_config(mode=mode)
        print(f"=== GSGPT Sparse3DAutoencoder ({mode}) ===")
        print(f"  input_channels: {cfg.input_channels}")
        print(f"  stem_channels: {cfg.stem_channels}")
        print(f"  encoder_channels: {cfg.encoder_channels}")
        print(f"  downsample_stages: {cfg.downsample_stages}")
        print(f"  latent_channels: {cfg.latent_channels}")
        print(f"  decoder_channels: {cfg.decoder_channels}")
        print(f"  decoded_feature_dim: {cfg.decoded_feature_dim}")
    if not is_minkowski_available():
        print("MinkowskiEngine is not installed; model construction skipped.")
