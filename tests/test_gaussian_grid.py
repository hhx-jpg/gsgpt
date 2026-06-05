import torch

from nanochat.gaussian_grid import (
    GaussianEncodingHeads,
    OBJECT_FEATURE_DIM,
    OPACITY_LOGIT_MAX,
    OPACITY_LOGIT_MIN,
    SCENE_FEATURE_DIM,
    canonicalize_gaussians,
    logit_to_opacity,
    make_minkowski_coords,
    pack_gaussian_features,
    project_gaussians_to_grid,
    unpack_gaussian_features,
    voxelize_positions,
)


def test_canonicalize_scene_gaussians_normalizes_ranges():
    data = {
        "positions": torch.tensor([[0.01, 0.03, -0.02], [0.04, 0.05, 0.06]]),
        "scales": torch.tensor([[0.0, 0.2, 0.3], [-1.0, 0.4, 0.5]]),
        "rotations": torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]),
        "opacities": torch.tensor([[0.0], [1.0]]),
        "colors": torch.tensor([[-1.0, 0.5, 2.0], [0.2, 0.3, 0.4]]),
    }

    attrs = canonicalize_gaussians(data, mode="scene")

    assert attrs.mode == "scene"
    assert attrs.xyz.shape == (2, 3)
    assert attrs.scale.shape == (2, 3)
    assert attrs.scale.min() > 0
    assert torch.allclose(attrs.rotation.norm(dim=-1), torch.ones(2), atol=1e-6)
    assert attrs.opacity.min() >= OPACITY_LOGIT_MIN
    assert attrs.opacity.max() <= OPACITY_LOGIT_MAX
    assert attrs.color.min() >= 0
    assert attrs.color.max() <= 1
    assert attrs.sh is None
    assert logit_to_opacity(attrs.opacity).shape == (2, 1)


def test_canonicalize_object_requires_first_order_sh():
    data = {
        "xyz": torch.zeros(3, 3),
        "scale": torch.ones(3, 3),
        "rotation": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(3, 1),
        "opacity": torch.zeros(3, 1),
        "color": torch.ones(3, 3),
        "sh": torch.arange(36, dtype=torch.float32).reshape(3, 12),
    }

    attrs = canonicalize_gaussians(data, mode="object")

    assert attrs.mode == "object"
    assert attrs.sh is not None
    assert attrs.sh.shape == (3, 12)


def test_pack_and_unpack_gaussian_features_round_trip_shapes():
    data = {
        "xyz": torch.tensor([[0.02, 0.03, 0.04], [0.10, 0.11, 0.12]]),
        "scale": torch.ones(2, 3),
        "rotation": torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5]]),
        "opacity": torch.tensor([[0.5], [0.25]]),
        "color": torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
        "sh": torch.randn(2, 12),
    }
    attrs = canonicalize_gaussians(data, mode="object")
    coords, offsets = voxelize_positions(attrs.xyz, voxel_size=0.025)

    packed = pack_gaussian_features(attrs, offsets)
    unpacked = unpack_gaussian_features(packed, sh_dim=12)

    assert coords.shape == (2, 3)
    assert packed.shape == (2, 26)
    assert unpacked["offset"].shape == (2, 3)
    assert unpacked["scale"].shape == (2, 3)
    assert unpacked["rotation"].shape == (2, 4)
    assert unpacked["opacity"].shape == (2, 1)
    assert unpacked["color"].shape == (2, 3)
    assert unpacked["sh"].shape == (2, 12)


def test_voxelize_positions_uses_relative_offsets_from_voxel_centers():
    xyz = torch.tensor([[0.01, 0.03, -0.02]])

    coords, offsets = voxelize_positions(xyz, voxel_size=0.025)

    assert coords.tolist() == [[0, 1, -1]]
    expected_center = torch.tensor([[0.0125, 0.0375, -0.0125]])
    assert torch.allclose(offsets, xyz - expected_center)


def test_encoding_heads_match_paper_scene_and_object_dims():
    n = 5
    offsets = torch.randn(n, 3)
    scales = torch.rand(n, 3)
    rotations = torch.randn(n, 4)
    opacities = torch.rand(n, 1)
    colors = torch.rand(n, 3)
    shs = torch.randn(n, 12)

    scene_heads = GaussianEncodingHeads(mode="scene")
    object_heads = GaussianEncodingHeads(mode="object", sh_dim=12)

    scene_features = scene_heads(offsets, scales, rotations, opacities, colors)
    object_features = object_heads(offsets, scales, rotations, opacities, colors, shs=shs)

    assert scene_heads.out_dim == SCENE_FEATURE_DIM
    assert object_heads.out_dim == OBJECT_FEATURE_DIM
    assert scene_features.shape == (n, SCENE_FEATURE_DIM)
    assert object_features.shape == (n, OBJECT_FEATURE_DIM)


def test_project_gaussians_to_grid_uses_trainable_encoder_heads():
    positions = torch.tensor([[0.01, 0.01, 0.01], [0.012, 0.011, 0.013], [0.08, 0.08, 0.08]])
    scales = torch.ones(3, 3)
    rotations = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(3, 1)
    opacities = torch.full((3, 1), 0.5)
    colors = torch.rand(3, 3)
    heads = GaussianEncodingHeads(mode="scene")

    coords, features = project_gaussians_to_grid(
        positions,
        scales,
        rotations,
        opacities,
        colors,
        voxel_size=0.025,
        encoding_heads=heads,
    )

    assert coords.shape == (2, 3)
    assert features.shape == (2, SCENE_FEATURE_DIM)
    loss = features.square().mean()
    loss.backward()
    assert heads.pos_head.net[0].weight.grad is not None


def test_project_gaussians_to_grid_subsamples_and_mean_pools_raw_features():
    positions = torch.tensor([[0.001, 0.001, 0.001], [0.002, 0.002, 0.002], [0.003, 0.003, 0.003]])
    scales = torch.ones(3, 3)
    rotations = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(3, 1)
    opacities = torch.zeros(3, 1)
    colors = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [1.0, 1.0, 1.0]])

    coords, features = project_gaussians_to_grid(
        positions,
        scales,
        rotations,
        opacities,
        colors,
        voxel_size=0.025,
        max_gaussians_per_voxel=3,
    )

    assert coords.tolist() == [[0, 0, 0]]
    assert features.shape == (1, 14)
    assert torch.allclose(features[0, -3:], torch.tensor([0.5, 0.5, 0.5]))


def test_make_minkowski_coords_prefixes_batch_index():
    coords = torch.tensor([[1, 2, 3], [4, 5, 6]])

    me_coords = make_minkowski_coords(coords, batch_index=7)

    assert me_coords.dtype == torch.int32
    assert me_coords.tolist() == [[7, 1, 2, 3], [7, 4, 5, 6]]
