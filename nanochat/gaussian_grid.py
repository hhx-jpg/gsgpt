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


class GaussianEncodingHeads(nn.Module):
    """
    Lightweight per-attribute encoding heads for a single Gaussian's properties.
    Encodes each attribute group into a hidden dim, then fuses via concatenation + linear.

    Input attributes (total dims = 3+3+4+1+C):
      - position_offset : 3  (relative to voxel center)
      - scale           : 3
      - rotation        : 4  (quaternion)
      - opacity         : 1
      - sh              : C  (spherical harmonics coefficients)
    """

    def __init__(self, sh_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.pos_head = nn.Linear(3, hidden_dim)
        self.scale_head = nn.Linear(3, hidden_dim)
        self.rot_head = nn.Linear(4, hidden_dim)
        self.opacity_head = nn.Linear(1, hidden_dim)
        self.sh_head = nn.Linear(sh_dim, hidden_dim)
        self.fuse = nn.Linear(hidden_dim * 5, hidden_dim * 2)

    def forward(self, pos_offset, scales, rotations, opacities, shs):
        f_pos = F.relu(self.pos_head(pos_offset))
        f_scale = F.relu(self.scale_head(scales))
        f_rot = F.relu(self.rot_head(rotations))
        f_opacity = F.relu(self.opacity_head(opacities))
        f_sh = F.relu(self.sh_head(shs))
        combined = torch.cat([f_pos, f_scale, f_rot, f_opacity, f_sh], dim=-1)
        return F.relu(self.fuse(combined))


@torch.no_grad()
def project_gaussians_to_grid(
    positions,        # (N, 3)  float, world XYZ
    scales,           # (N, 3)  float
    rotations,        # (N, 4)  float, quaternions
    opacities,        # (N, 1)  float
    shs,              # (N, C)  float, spherical harmonics
    voxel_size=0.025,           # base voxel size in metres (paper default 0.025m)
    max_gaussians_per_voxel=8,  # random subsample cap per voxel
    encoding_heads=None,        # optional pre-built GaussianEncodingHeads module
):
    """
    Project an unstructured set of 3D Gaussians into a sparse voxel feature grid.

    Returns:
        voxel_coords  : (M, 3)  int, occupied voxel indices (i, j, k)
        voxel_features: (M, D)  float, aggregated feature per voxel
    """
    N = positions.shape[0]
    device = positions.device
    dtype = positions.dtype

    # ---- 1. Assign to voxels, compute relative offsets ----
    voxel_indices = torch.floor(positions / voxel_size).long()      # (N, 3)
    voxel_centers = (voxel_indices.float() + 0.5) * voxel_size      # (N, 3)
    pos_offsets = positions - voxel_centers                          # (N, 3)

    # ---- 2. Per-Gaussian encoding ----
    if encoding_heads is None:
        # Raw concat fallback: no learned encoding heads, just pack attributes
        features = torch.cat([pos_offsets, scales, rotations, opacities, shs], dim=-1)
    else:
        features = encoding_heads(pos_offsets, scales, rotations, opacities, shs)

    D = features.shape[-1]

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
        torch.tensor([N], device=device),
    ])

    voxel_features = torch.zeros(M, D, device=device, dtype=dtype)
    rng = torch.Generator(device=device)

    for v in range(M):
        start, end = boundaries[v].item(), boundaries[v + 1].item()
        count = end - start
        if count <= max_gaussians_per_voxel:
            pooled = sorted_feats[start:end].mean(dim=0)
        else:
            # Random subsample
            perm = torch.randperm(count, generator=rng, device=device)[:max_gaussians_per_voxel]
            pooled = sorted_feats[start:end][perm].mean(dim=0)
        voxel_features[v] = pooled

    return unique_coords, voxel_features


if __name__ == "__main__":
    # Quick smoke test
    N = 10000
    positions = torch.randn(N, 3) * 2.0
    scales = torch.rand(N, 3)
    rotations = torch.randn(N, 4)
    opacities = torch.rand(N, 1)
    shs = torch.randn(N, 16)

    # Without encoding heads
    coords, feats = project_gaussians_to_grid(
        positions, scales, rotations, opacities, shs, voxel_size=0.1
    )
    print(f"=== Without encoding heads ===")
    print(f"  Gaussians: {N}, Occupied voxels: {coords.shape[0]}")
    print(f"  Voxel feature dim: {feats.shape[1]}")

    # With encoding heads
    heads = GaussianEncodingHeads(sh_dim=16, hidden_dim=32)
    coords2, feats2 = project_gaussians_to_grid(
        positions, scales, rotations, opacities, shs,
        voxel_size=0.1, encoding_heads=heads,
    )
    print(f"=== With encoding heads ===")
    print(f"  Gaussians: {N}, Occupied voxels: {coords2.shape[0]}")
    print(f"  Voxel feature dim: {feats2.shape[1]}")
