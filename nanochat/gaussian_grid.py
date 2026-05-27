import torch

def project_gaussians_to_grid(positions, scales, rotations, opacities, shs, voxel_size=0.01):
    """
    Project 3D Gaussian primitives into a sparse 3D feature grid.
    
    Args:
        positions: (N, 3) float tensor, XYZ coordinates
        scales: (N, 3) float tensor, scale factors
        rotations: (N, 4) float tensor, quaternions
        opacities: (N, 1) float tensor, alpha values
        shs: (N, C) float tensor, spherical harmonics (colors)
        voxel_size: float, the size of each voxel grid cell
    
    Returns:
        unique_coords: (M, 3) integer coordinates of the occupied voxels
        voxel_features: (M, D) aggregated features for each occupied voxel
    """
    # 1. Concatenate all features into a single high-dimensional tensor
    # D = 3 (scales) + 4 (rotations) + 1 (opacities) + C (shs)
    features = torch.cat([scales, rotations, opacities, shs], dim=-1)
    
    # 2. Discretize continuous positions to integer voxel coordinates
    coords = torch.floor(positions / voxel_size).int()
    
    # 3. Find unique voxels and the inverse mapping
    unique_coords, inverse_indices = torch.unique(coords, dim=0, return_inverse=True)
    
    # 4. Pool/Aggregate features that fall into the same voxel
    # Here we use mean pooling: average the properties of all Gaussians in the same voxel
    M = unique_coords.shape[0]
    D = features.shape[-1]
    
    # We use scatter_reduce for efficient pooling (requires PyTorch >= 1.12)
    voxel_features = torch.zeros(M, D, device=features.device, dtype=features.dtype)
    # inverse_indices needs to be broadcasted across the feature dimension
    index = inverse_indices.unsqueeze(-1).expand(-1, D).long()
    voxel_features.scatter_reduce_(dim=0, index=index, src=features, reduce='mean')
    
    return unique_coords, voxel_features

if __name__ == "__main__":
    # Test the projection
    N = 10000 # 10k random gaussians
    positions = torch.randn(N, 3) * 2.0
    scales = torch.rand(N, 3)
    rotations = torch.randn(N, 4)
    opacities = torch.rand(N, 1)
    shs = torch.randn(N, 16) # assuming 16 dims for SH
    
    coords, feats = project_gaussians_to_grid(positions, scales, rotations, opacities, shs, voxel_size=0.1)
    print(f"Original Gaussians: {N}")
    print(f"Num Occupied Voxels: {coords.shape[0]}")
    print(f"Voxel Feature Dim: {feats.shape[1]}")
