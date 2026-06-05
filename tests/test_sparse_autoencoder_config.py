import pytest
import torch

from nanochat.gaussian_grid import OBJECT_FEATURE_DIM, SCENE_FEATURE_DIM
from nanochat.sparse_autoencoder import (
    GaussianDecoderHeads,
    Sparse3DAutoencoder,
    downsample_occupancy_coords,
    is_minkowski_available,
    occupancy_loss_for_logits,
    occupancy_prune_mask,
    occupancy_targets_for_coords,
    resolve_autoencoder_config,
)


class MockSparseTensor:
    def __init__(self, coords, features):
        self.C = coords
        self.F = features


def test_scene_autoencoder_config_matches_gsgpt_channels():
    cfg = resolve_autoencoder_config(mode="scene")

    assert cfg.input_channels == SCENE_FEATURE_DIM
    assert cfg.stem_channels == 128
    assert cfg.encoder_channels == (256, 512, 512)
    assert cfg.bottleneck_channels == 512
    assert cfg.latent_channels == 4
    assert cfg.decoder_stem_channels == 512
    assert cfg.decoder_channels == (512, 256, 128)
    assert cfg.decoded_feature_dim == 128
    assert cfg.downsample_stages == 3
    assert cfg.codebook_size == 4096


def test_object_autoencoder_config_uses_two_downsampling_stages():
    cfg = resolve_autoencoder_config(mode="object")

    assert cfg.input_channels == OBJECT_FEATURE_DIM
    assert cfg.stem_channels == 128
    assert cfg.encoder_channels == (256, 512)
    assert cfg.latent_channels == 4
    assert cfg.decoder_channels == (256, 128)
    assert cfg.decoded_feature_dim == 128
    assert cfg.downsample_stages == 2


def test_config_rejects_wrong_input_channels():
    with pytest.raises(ValueError, match="input_channels"):
        resolve_autoencoder_config(mode="scene", input_channels=OBJECT_FEATURE_DIM)


def test_sparse_autoencoder_has_clear_error_without_minkowski():
    if is_minkowski_available():
        pytest.skip("MinkowskiEngine is installed in this environment")

    with pytest.raises(ImportError, match="MinkowskiEngine is required"):
        Sparse3DAutoencoder(mode="scene")


def test_scene_gaussian_decoder_heads_match_attribute_contract():
    heads = GaussianDecoderHeads(feature_dim=128, mode="scene")
    features = torch.randn(6, 128)

    pred = heads(features)

    assert set(pred) == {"offset", "scale", "rotation", "opacity", "color"}
    assert pred["offset"].shape == (6, 3)
    assert pred["scale"].shape == (6, 3)
    assert pred["rotation"].shape == (6, 4)
    assert pred["opacity"].shape == (6, 1)
    assert pred["color"].shape == (6, 3)
    assert pred["scale"].min() > 0
    assert pred["opacity"].min() >= 0
    assert pred["opacity"].max() <= 1
    assert pred["color"].min() >= 0
    assert pred["color"].max() <= 1
    assert torch.allclose(pred["rotation"].norm(dim=-1), torch.ones(6), atol=1e-6)


def test_object_gaussian_decoder_heads_include_sh():
    heads = GaussianDecoderHeads(feature_dim=128, mode="object")
    features = torch.randn(4, 128)

    pred = heads(features)

    assert pred["sh"].shape == (4, 12)


def test_downsample_occupancy_coords_uses_floor_spatial_division():
    coords = torch.tensor([
        [0, 0, 0, 0],
        [0, 1, 1, 1],
        [0, 2, 2, 2],
        [0, 3, 3, 3],
    ])

    down = downsample_occupancy_coords(coords, factor=2)

    assert down.tolist() == [[0, 0, 0, 0], [0, 1, 1, 1]]


def test_occupancy_targets_include_positive_and_negative_examples():
    pred_coords = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 1], [0, 9, 9, 9]])
    gt_coords = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 1]])

    target = occupancy_targets_for_coords(pred_coords, gt_coords)

    assert target.squeeze(-1).tolist() == [1.0, 1.0, 0.0]


def test_occupancy_loss_for_logits_uses_multiscale_targets():
    input_coords = torch.tensor([
        [0, 0, 0, 0],
        [0, 2, 2, 2],
        [0, 4, 4, 4],
    ])
    occ_logits = [
        MockSparseTensor(
            torch.tensor([[0, 0, 0, 0], [0, 9, 9, 9]]),
            torch.tensor([[2.0], [-2.0]], requires_grad=True),
        ),
        MockSparseTensor(
            torch.tensor([[0, 0, 0, 0], [0, 1, 1, 1], [0, 9, 9, 9]]),
            torch.tensor([[2.0], [2.0], [-2.0]], requires_grad=True),
        ),
        MockSparseTensor(
            torch.tensor([[0, 0, 0, 0], [0, 2, 2, 2], [0, 4, 4, 4], [0, 9, 9, 9]]),
            torch.tensor([[2.0], [2.0], [2.0], [-2.0]], requires_grad=True),
        ),
    ]

    loss = occupancy_loss_for_logits(occ_logits, input_coords, downsample_stages=3)
    loss.backward()

    assert loss.item() > 0
    assert occ_logits[0].F.grad is not None


def test_occupancy_prune_mask_thresholds_sigmoid_logits():
    logits = torch.tensor([[-10.0], [0.0], [10.0]])

    mask = occupancy_prune_mask(logits, threshold=0.5)

    assert mask.squeeze(-1).tolist() == [False, False, True]
