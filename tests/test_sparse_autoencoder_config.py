import pytest

from nanochat.gaussian_grid import OBJECT_FEATURE_DIM, SCENE_FEATURE_DIM
from nanochat.sparse_autoencoder import (
    Sparse3DAutoencoder,
    is_minkowski_available,
    resolve_autoencoder_config,
)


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
