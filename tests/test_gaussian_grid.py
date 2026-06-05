import torch

from nanochat.gaussian_grid import (
    OPACITY_LOGIT_MAX,
    OPACITY_LOGIT_MIN,
    canonicalize_gaussians,
    logit_to_opacity,
    pack_gaussian_features,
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
