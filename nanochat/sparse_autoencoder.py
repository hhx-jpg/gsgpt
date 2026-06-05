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
import torch.nn.functional as F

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


def _coord_keys(coords: torch.Tensor) -> set[tuple[int, ...]]:
    coords = coords.detach().long().cpu()
    return {tuple(row.tolist()) for row in coords}


def downsample_occupancy_coords(coords: torch.Tensor, factor: int) -> torch.Tensor:
    """Downsample integer sparse coordinates by floor-dividing spatial dims."""
    if factor < 1:
        raise ValueError(f"factor must be >= 1, got {factor}")
    if coords.ndim != 2 or coords.shape[-1] not in {3, 4}:
        raise ValueError(f"coords must have shape (N, 3) or (N, 4), got {tuple(coords.shape)}")
    coords = coords.long()
    out = coords.clone()
    spatial_start = 1 if coords.shape[-1] == 4 else 0
    out[:, spatial_start:] = torch.div(out[:, spatial_start:], factor, rounding_mode="floor")
    return torch.unique(out, dim=0)


def occupancy_targets_for_coords(pred_coords: torch.Tensor, gt_coords: torch.Tensor) -> torch.Tensor:
    """Return 1 for predicted coordinates that exist in gt_coords, else 0."""
    if pred_coords.ndim != 2 or gt_coords.ndim != 2:
        raise ValueError("pred_coords and gt_coords must be 2D tensors")
    if pred_coords.shape[-1] != gt_coords.shape[-1]:
        raise ValueError(f"coordinate dims differ: {pred_coords.shape[-1]} vs {gt_coords.shape[-1]}")
    gt_keys = _coord_keys(gt_coords)
    values = [1.0 if tuple(row.tolist()) in gt_keys else 0.0 for row in pred_coords.detach().long().cpu()]
    return torch.tensor(values, device=pred_coords.device, dtype=torch.float32).unsqueeze(-1)


def occupancy_loss_for_logits(occ_logits, input_coords: torch.Tensor, *, downsample_stages: int) -> torch.Tensor:
    """
    Build multi-scale occupancy targets from input coords and compute BCE loss.

    occ_logits are ordered decoder-coarse to decoder-fine. For a scene with 3
    downsample stages, the predicted occupancy scales correspond to factors
    4, 2, 1 relative to the input grid.
    """
    if not occ_logits:
        return torch.zeros((), device=input_coords.device)
    losses = []
    for stage_idx, occ in enumerate(occ_logits):
        remaining_downsample = downsample_stages - stage_idx - 1
        factor = 2 ** remaining_downsample
        gt_coords = downsample_occupancy_coords(input_coords, factor)
        target = occupancy_targets_for_coords(occ.C, gt_coords).to(dtype=occ.F.dtype)
        losses.append(F.binary_cross_entropy_with_logits(occ.F, target))
    return torch.stack(losses).mean()


def occupancy_prune_mask(logits: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Boolean inference mask for occupancy pruning."""
    return torch.sigmoid(logits) > threshold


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


class DenseResidualMLP(nn.Module):
    """Dense residual MLP block used by Appendix C decoder heads."""

    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(channels, channels),
            nn.ReLU(),
            nn.Linear(channels, channels),
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class GaussianDecoderHead(nn.Module):
    """
    Appendix C decoder head:
      Linear feature_dim -> 64
      ResidualMLP(64)
      ResidualMLP(64)
      Linear -> attribute_dim
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        hidden_dim: int = 64,
        activation: Literal["identity", "softplus", "sigmoid", "normalize_quaternion"] = "identity",
        bias_init: float = 0.0,
    ):
        super().__init__()
        self.activation = activation
        self.input = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU())
        self.res1 = DenseResidualMLP(hidden_dim)
        self.res2 = DenseResidualMLP(hidden_dim)
        self.output = nn.Linear(hidden_dim, out_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.constant_(self.output.bias, bias_init)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.input(features)
        x = self.res1(x)
        x = self.res2(x)
        x = self.output(x)
        if self.activation == "softplus":
            return F.softplus(x) + 1e-6
        if self.activation == "sigmoid":
            return torch.sigmoid(x)
        if self.activation == "normalize_quaternion":
            fallback = torch.zeros_like(x)
            fallback[..., 0] = 1.0
            norm = x.norm(dim=-1, keepdim=True)
            return torch.where(norm > 1e-6, x / norm.clamp_min(1e-6), fallback)
        return x


class GaussianDecoderHeads(nn.Module):
    """Per-attribute Gaussian prediction heads operating on decoded sparse features."""

    def __init__(self, feature_dim: int, *, mode: Mode = "scene"):
        super().__init__()
        if mode not in {"scene", "object"}:
            raise ValueError(f"mode must be 'scene' or 'object', got {mode!r}")
        self.mode = mode
        self.offset = GaussianDecoderHead(feature_dim, 3, bias_init=0.0)
        self.scale = GaussianDecoderHead(feature_dim, 3, activation="softplus", bias_init=-4.0)
        self.rotation = GaussianDecoderHead(feature_dim, 4, activation="normalize_quaternion", bias_init=0.0)
        with torch.no_grad():
            self.rotation.output.bias[0] = 1.0
        self.opacity = GaussianDecoderHead(feature_dim, 1, activation="sigmoid", bias_init=0.0)
        self.color = GaussianDecoderHead(feature_dim, 3, activation="sigmoid", bias_init=0.0)
        self.sh = GaussianDecoderHead(feature_dim, 12, bias_init=0.0) if mode == "object" else None

    def forward(self, decoded_features: torch.Tensor) -> dict[str, torch.Tensor]:
        out = {
            "offset": self.offset(decoded_features),
            "scale": self.scale(decoded_features),
            "rotation": self.rotation(decoded_features),
            "opacity": self.opacity(decoded_features),
            "color": self.color(decoded_features),
        }
        if self.sh is not None:
            out["sh"] = self.sh(decoded_features)
        return out


class Sparse3DAutoencoder(nn.Module):
    """
    GSGPT sparse CNN AutoEncoder backbone.

    Scene path:
      224 -> 128 -> 256 -> 512 -> 512 -> latent 4

    Object path:
      416 -> 128 -> 256 -> 512 -> latent 4

    LFQ maps 4-channel sparse latents to 4096 token indices and back to
    4-channel quantized latents.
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

        self.lfq = LFQ(latent_channels=cfg.latent_channels, codebook_size=cfg.codebook_size)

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

        self.feature_refiner = nn.Sequential(
            ResBlock(prev, cfg.decoded_feature_dim, dimension),
            ResBlock(cfg.decoded_feature_dim, cfg.decoded_feature_dim, dimension),
        )

        self.gaussian_heads = GaussianDecoderHeads(cfg.decoded_feature_dim, mode=cfg.mode)

    def encode(self, sparse_tensor):
        x = self.stem(sparse_tensor)
        for block in self.encoder_blocks:
            x = block(x)
        x = self.bottleneck(x)
        return self.to_latent(x)

    def quantize(self, latent_sparse):
        me = require_minkowski()
        quantized_latents, indices = self.lfq(latent_sparse.F)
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
        decoded = self.feature_refiner(x)
        return decoded, occ_logits

    def forward(self, sparse_tensor):
        latent_sparse = self.encode(sparse_tensor)
        quantized_sparse, quantized_latents, indices = self.quantize(latent_sparse)
        decoded, occ_logits = self.decode(quantized_sparse)

        pred = self.gaussian_heads(decoded.F)

        return {"quantized_latents": quantized_latents, "indices": indices, "pred": pred, "occ_logits": occ_logits}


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
