"""
GSGPT Section 3.1: Project 3D Gaussian primitives into a sparse 3D feature grid.

Flow per the paper:
1. Define a grid in world coords, assign each Gaussian to its voxel by position
2. Replace absolute positions with relative offsets from voxel centers
3. Randomly subsample when multiple Gaussians fall in the same voxel
4. Per-attribute lightweight encoding heads → concatenate → per-Gaussian feature
5. Mean-pool per-Gaussian features within each voxel → output sparse feature grid
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Mapping


EPS = 1e-6
OPACITY_LOGIT_MIN = -10.0
OPACITY_LOGIT_MAX = 10.0
SCENE_FEATURE_DIM = 224
OBJECT_FEATURE_DIM = 416


@dataclass(frozen=True)
class GaussianAttributes:
    """
    Canonical AutoEncoder input contract.

    Scene fields:
      xyz:      (N, 3)
      scale:    (N, 3), world-space positive size
      rotation: (N, 4), normalized quaternion
      opacity:  (N, 1), logit space clamped to [-10, 10]
      color:    (N, 3), clamped to [0, 1]

    Object mode additionally carries first-order SH:
      sh:       (N, 12)
    """

    xyz: torch.Tensor
    scale: torch.Tensor
    rotation: torch.Tensor
    opacity: torch.Tensor
    color: torch.Tensor
    sh: torch.Tensor | None = None

    @property
    def num_gaussians(self) -> int:
        return self.xyz.shape[0]

    @property
    def mode(self) -> str:
        return "object" if self.sh is not None else "scene"


def _pick(data: Mapping[str, torch.Tensor], aliases: tuple[str, ...], required: bool = True):
    for name in aliases:
        if name in data and data[name] is not None:
            return data[name]
    if required:
        raise KeyError(f"Missing required Gaussian field. Tried aliases: {aliases}")
    return None


def _as_float_tensor(value, *, device=None, dtype=None) -> torch.Tensor:
    if not torch.is_tensor(value):
        value = torch.as_tensor(value)
    if dtype is None and not value.is_floating_point():
        dtype = torch.float32
    return value.to(device=device, dtype=dtype)


def _expect_last_dim(name: str, value: torch.Tensor, dim: int) -> torch.Tensor:
    if value.ndim != 2 or value.shape[-1] != dim:
        raise ValueError(f"{name} must have shape (N, {dim}), got {tuple(value.shape)}")
    return value


def _canonical_color(color: torch.Tensor) -> torch.Tensor:
    if color.ndim == 3 and color.shape[1] == 1 and color.shape[2] == 3:
        color = color[:, 0, :]
    return _expect_last_dim("color", color, 3).clamp(0.0, 1.0)


def _flatten_sh(sh: torch.Tensor) -> torch.Tensor:
    if sh.ndim == 3:
        sh = sh.reshape(sh.shape[0], -1)
    if sh.ndim != 2:
        raise ValueError(f"sh must have shape (N, C) or (N, C, 3), got {tuple(sh.shape)}")
    return sh


def normalize_quaternion(rotation: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    rotation = _expect_last_dim("rotation", rotation, 4)
    fallback = torch.zeros_like(rotation)
    fallback[..., 0] = 1.0
    norm = rotation.norm(dim=-1, keepdim=True)
    return torch.where(norm > eps, rotation / norm.clamp_min(eps), fallback)


def scale_to_world_size(scale: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    scale = _expect_last_dim("scale", scale, 3)
    return scale.clamp_min(eps)


def raw_scale_to_world_size(raw_scale: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    return F.softplus(_expect_last_dim("raw_scale", raw_scale, 3)) + eps


def opacity_to_logit(opacity: torch.Tensor) -> torch.Tensor:
    opacity = _expect_last_dim("opacity", opacity, 1)
    if torch.is_floating_point(opacity) and bool(((opacity >= 0.0) & (opacity <= 1.0)).all()):
        opacity = torch.logit(opacity.clamp(EPS, 1.0 - EPS))
    return opacity.clamp(OPACITY_LOGIT_MIN, OPACITY_LOGIT_MAX)


def logit_to_opacity(opacity_logit: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(_expect_last_dim("opacity_logit", opacity_logit, 1))


def canonicalize_gaussians(
    data: Mapping[str, torch.Tensor],
    *,
    mode: str = "scene",
    device=None,
    dtype=None,
) -> GaussianAttributes:
    """
    Convert common Gaussian checkpoint field names into the paper-aligned contract.
    """
    if mode not in {"scene", "object"}:
        raise ValueError(f"mode must be 'scene' or 'object', got {mode!r}")

    xyz = _as_float_tensor(_pick(data, ("xyz", "positions", "position")), device=device, dtype=dtype)
    scale = _as_float_tensor(_pick(data, ("scale", "scales", "size", "sizes")), device=device, dtype=dtype)
    rotation = _as_float_tensor(
        _pick(data, ("rotation", "rotations", "quaternion", "quaternions")),
        device=device,
        dtype=dtype,
    )
    opacity = _as_float_tensor(_pick(data, ("opacity", "opacities")), device=device, dtype=dtype)
    color = _as_float_tensor(_pick(data, ("color", "colors", "rgb", "features_dc")), device=device, dtype=dtype)

    xyz = _expect_last_dim("xyz", xyz, 3)
    scale = scale_to_world_size(scale)
    rotation = normalize_quaternion(rotation)
    opacity = opacity_to_logit(opacity)
    color = _canonical_color(color)

    sh = None
    raw_sh = _pick(data, ("sh", "shs", "spherical_harmonics", "features_rest"), required=(mode == "object"))
    if raw_sh is not None:
        sh = _flatten_sh(_as_float_tensor(raw_sh, device=device, dtype=dtype))
        if mode == "object" and sh.shape[-1] != 12:
            raise ValueError(f"object mode expects first-order SH with 12 dims, got {sh.shape[-1]}")

    n = xyz.shape[0]
    fields = {"scale": scale, "rotation": rotation, "opacity": opacity, "color": color}
    if sh is not None:
        fields["sh"] = sh
    for name, value in fields.items():
        if value.shape[0] != n:
            raise ValueError(f"{name} has N={value.shape[0]}, expected {n}")

    return GaussianAttributes(xyz=xyz, scale=scale, rotation=rotation, opacity=opacity, color=color, sh=sh)


def voxelize_positions(xyz: torch.Tensor, voxel_size: float) -> tuple[torch.Tensor, torch.Tensor]:
    xyz = _expect_last_dim("xyz", xyz, 3)
    voxel_coords = torch.floor(xyz / voxel_size).long()
    voxel_centers = (voxel_coords.to(dtype=xyz.dtype) + 0.5) * voxel_size
    offsets = xyz - voxel_centers
    return voxel_coords, offsets


def pack_gaussian_features(
    attrs: GaussianAttributes,
    offsets: torch.Tensor,
    *,
    include_sh: bool | None = None,
) -> torch.Tensor:
    offsets = _expect_last_dim("offsets", offsets, 3)
    if offsets.shape[0] != attrs.num_gaussians:
        raise ValueError(f"offsets has N={offsets.shape[0]}, expected {attrs.num_gaussians}")
    if include_sh is None:
        include_sh = attrs.sh is not None
    parts = [offsets, attrs.scale, attrs.rotation, attrs.opacity, attrs.color]
    if include_sh:
        if attrs.sh is None:
            raise ValueError("include_sh=True requires attrs.sh")
        parts.append(attrs.sh)
    return torch.cat(parts, dim=-1)


def unpack_gaussian_features(features: torch.Tensor, *, sh_dim: int = 0) -> dict[str, torch.Tensor]:
    if features.ndim != 2:
        raise ValueError(f"features must have shape (N, C), got {tuple(features.shape)}")
    min_dim = 3 + 3 + 4 + 1 + 3
    expected = min_dim + sh_dim
    if features.shape[-1] != expected:
        raise ValueError(f"features dim must be {expected}, got {features.shape[-1]}")

    i = 0
    offsets = features[:, i:i + 3]
    i += 3
    scale = scale_to_world_size(features[:, i:i + 3])
    i += 3
    rotation = normalize_quaternion(features[:, i:i + 4])
    i += 4
    opacity = features[:, i:i + 1].clamp(OPACITY_LOGIT_MIN, OPACITY_LOGIT_MAX)
    i += 1
    color = _canonical_color(features[:, i:i + 3])
    i += 3
    out = {
        "offset": offsets,
        "scale": scale,
        "rotation": rotation,
        "opacity": opacity,
        "color": color,
    }
    if sh_dim:
        out["sh"] = features[:, i:i + sh_dim]
    return out


class ResidualMLP(nn.Module):
    """Residual MLP block used by GaussianGPT attribute heads."""

    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class AttributeEncoderHead(nn.Module):
    """Linear 16x expansion followed by a same-width residual MLP."""

    def __init__(self, in_dim: int, expansion: int = 16):
        super().__init__()
        out_dim = in_dim * expansion
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            ResidualMLP(out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GaussianEncodingHeads(nn.Module):
    """
    Paper-aligned per-attribute Gaussian encoder heads.

    Appendix C states that each attribute is expanded by a factor of 16 with a
    linear layer, then passed through a residual MLP preserving dimensionality.

    Scene output:
      offset 48 + scale 48 + rotation 64 + opacity 16 + color 48 = 224

    Object output:
      scene 224 + first-order SH 192 = 416
    """

    def __init__(
        self,
        sh_dim: int = 0,
        *,
        mode: str = "scene",
        expansion: int = 16,
        hidden_dim: int | None = None,
    ):
        super().__init__()
        if mode not in {"scene", "object"}:
            raise ValueError(f"mode must be 'scene' or 'object', got {mode!r}")
        if hidden_dim is not None:
            raise ValueError("hidden_dim is deprecated; GaussianGPT uses 16x per-attribute expansion")
        if mode == "object" and sh_dim != 12:
            raise ValueError(f"object mode expects first-order SH with sh_dim=12, got {sh_dim}")
        if mode == "scene" and sh_dim not in {0, 12}:
            raise ValueError("scene mode does not use SH; pass sh_dim=0")

        self.mode = mode
        self.sh_dim = sh_dim if mode == "object" else 0
        self.pos_head = AttributeEncoderHead(3, expansion)
        self.scale_head = AttributeEncoderHead(3, expansion)
        self.rot_head = AttributeEncoderHead(4, expansion)
        self.opacity_head = AttributeEncoderHead(1, expansion)
        self.color_head = AttributeEncoderHead(3, expansion)
        self.sh_head = AttributeEncoderHead(self.sh_dim, expansion) if self.sh_dim else None
        self.out_dim = (
            self.pos_head.out_dim
            + self.scale_head.out_dim
            + self.rot_head.out_dim
            + self.opacity_head.out_dim
            + self.color_head.out_dim
            + (self.sh_head.out_dim if self.sh_head is not None else 0)
        )

    def forward(self, pos_offset, scales, rotations, opacities, colors, shs=None):
        pos_offset = _expect_last_dim("pos_offset", pos_offset, 3)
        scales = scale_to_world_size(scales)
        rotations = normalize_quaternion(rotations)
        opacities = opacity_to_logit(opacities)
        colors = _canonical_color(colors)

        parts = [
            self.pos_head(pos_offset),
            self.scale_head(scales),
            self.rot_head(rotations),
            self.opacity_head(opacities),
            self.color_head(colors),
        ]
        if self.sh_head is not None:
            if shs is None:
                raise ValueError("object GaussianEncodingHeads requires shs")
            shs = _expect_last_dim("shs", _flatten_sh(shs), self.sh_dim)
            parts.append(self.sh_head(shs))
        return torch.cat(parts, dim=-1)


def make_minkowski_coords(voxel_coords: torch.Tensor, batch_index: int | torch.Tensor = 0) -> torch.Tensor:
    """Build MinkowskiEngine-style integer coordinates: (batch, x, y, z)."""
    if voxel_coords.ndim != 2 or voxel_coords.shape[-1] != 3:
        raise ValueError(f"voxel_coords must have shape (N, 3), got {tuple(voxel_coords.shape)}")
    voxel_coords = voxel_coords.int()
    if torch.is_tensor(batch_index):
        batch = batch_index.to(device=voxel_coords.device, dtype=torch.int32)
        if batch.ndim == 0:
            batch = batch.expand(voxel_coords.shape[0])
        if batch.shape != (voxel_coords.shape[0],):
            raise ValueError(f"batch_index tensor must have shape (N,), got {tuple(batch.shape)}")
        batch = batch.unsqueeze(-1)
    else:
        batch = torch.full((voxel_coords.shape[0], 1), int(batch_index), device=voxel_coords.device, dtype=torch.int32)
    return torch.cat([batch, voxel_coords], dim=-1)


def project_gaussians_to_grid(
    positions,        # (N, 3)  float, world XYZ
    scales,           # (N, 3)  float
    rotations,        # (N, 4)  float, quaternions
    opacities,        # (N, 1)  float
    colors,           # (N, 3)  float, RGB color
    voxel_size=0.025,           # base voxel size in metres (paper default 0.025m)
    max_gaussians_per_voxel=8,  # random subsample cap per voxel
    encoding_heads=None,        # optional pre-built GaussianEncodingHeads module
    shs=None,                   # (N, 12) object-only first-order SH
    generator=None,
):
    """
    Project an unstructured set of 3D Gaussians into a sparse voxel feature grid.

    Returns:
        voxel_coords  : (M, 3)  int, occupied voxel indices (i, j, k)
        voxel_features: (M, D)  float, aggregated feature per voxel
    """
    device = positions.device

    # ---- 1. Assign to voxels, compute relative offsets ----
    voxel_indices, pos_offsets = voxelize_positions(positions, voxel_size)

    # ---- 2. Per-Gaussian encoding ----
    if encoding_heads is None:
        # Raw concat fallback: no learned encoding heads, just pack attributes
        attrs = GaussianAttributes(
            xyz=_expect_last_dim("positions", positions, 3),
            scale=scale_to_world_size(scales),
            rotation=normalize_quaternion(rotations),
            opacity=opacity_to_logit(opacities),
            color=_canonical_color(colors),
            sh=_flatten_sh(shs) if shs is not None else None,
        )
        features = pack_gaussian_features(attrs, pos_offsets)
    else:
        features = encoding_heads(pos_offsets, scales, rotations, opacities, colors, shs=shs)

    # ---- 3. Random subsample within each voxel, then mean-pool ----
    # Find unique voxels and map each gaussian to its voxel ID
    unique_coords, inverse = torch.unique(voxel_indices, dim=0, return_inverse=True)
    M = unique_coords.shape[0]  # number of occupied voxels

    # Sort by voxel ID so all gaussians in the same voxel are contiguous
    sort_idx = torch.argsort(inverse)
    sorted_inv = inverse[sort_idx]
    sorted_feats = features[sort_idx]

    # For each voxel, determine the slice [start:end) in the sorted arrays
    # diff: mark where voxel ID changes
    boundaries = torch.cat([
        torch.tensor([0], device=device),
        torch.where(sorted_inv[1:] != sorted_inv[:-1])[0] + 1,
        torch.tensor([features.shape[0]], device=device),
    ])

    pooled_features = []
    rng = generator if generator is not None else torch.Generator(device=device)
    for v in range(M):
        start, end = boundaries[v].item(), boundaries[v + 1].item()
        count = end - start
        if count <= max_gaussians_per_voxel:
            pooled = sorted_feats[start:end].mean(dim=0)
        else:
            # Random subsample
            perm = torch.randperm(count, generator=rng, device=device)[:max_gaussians_per_voxel]
            pooled = sorted_feats[start:end][perm].mean(dim=0)
        pooled_features.append(pooled)

    voxel_features = torch.stack(pooled_features, dim=0)
    return unique_coords, voxel_features


if __name__ == "__main__":
    # Quick smoke test
    N = 10000
    positions = torch.randn(N, 3) * 2.0
    scales = torch.rand(N, 3)
    rotations = torch.randn(N, 4)
    opacities = torch.rand(N, 1)
    colors = torch.rand(N, 3)
    shs = torch.randn(N, 12)

    # Without encoding heads
    coords, feats = project_gaussians_to_grid(
        positions, scales, rotations, opacities, colors, voxel_size=0.1
    )
    print(f"=== Without encoding heads ===")
    print(f"  Gaussians: {N}, Occupied voxels: {coords.shape[0]}")
    print(f"  Voxel feature dim: {feats.shape[1]}")

    # With scene encoding heads
    heads = GaussianEncodingHeads(mode="scene")
    coords2, feats2 = project_gaussians_to_grid(
        positions, scales, rotations, opacities, colors,
        voxel_size=0.1, encoding_heads=heads,
    )
    print(f"=== With scene encoding heads ===")
    print(f"  Gaussians: {N}, Occupied voxels: {coords2.shape[0]}")
    print(f"  Voxel feature dim: {feats2.shape[1]}")

    # With object encoding heads
    object_heads = GaussianEncodingHeads(mode="object", sh_dim=12)
    coords3, feats3 = project_gaussians_to_grid(
        positions, scales, rotations, opacities, colors,
        voxel_size=0.1, encoding_heads=object_heads, shs=shs,
    )
    print(f"=== With object encoding heads ===")
    print(f"  Gaussians: {N}, Occupied voxels: {coords3.shape[0]}")
    print(f"  Voxel feature dim: {feats3.shape[1]}")
