import torch

from scripts.gsgpt_train_autoencoder import (
    CODEBOOK_SIZE,
    LATENT_CHUNK_SIZE,
    build_latent_token_payload,
    bbox_mask,
    chunk_bounds_world,
    checkpoint_payload,
    masked_l1_loss,
    run_smoke_test,
    sample_cameras_for_chunk,
    score_camera_for_chunk,
    validate_batch_sizes,
)


def identity_camera():
    return {
        "full_proj_transform": torch.eye(4),
        "world_view_transform": torch.eye(4),
        "camera_center": torch.zeros(3),
    }


def test_chunk_bounds_world_converts_voxel_origin_to_metric_bounds():
    bmin, bmax = chunk_bounds_world(torch.tensor([2, 4, 6]), (10, 20, 30), voxel_size=0.5)

    assert torch.allclose(bmin, torch.tensor([1.0, 2.0, 3.0]))
    assert torch.allclose(bmax, torch.tensor([6.0, 12.0, 18.0]))


def test_score_camera_for_chunk_uses_projected_bbox_area():
    camera = identity_camera()
    bmin = torch.tensor([-0.5, -0.5, 0.0])
    bmax = torch.tensor([0.5, 0.5, 0.5])

    score, bbox = score_camera_for_chunk(camera, bmin, bmax, h=100, w=100)

    assert score > 0
    assert bbox is not None


def test_sample_cameras_for_chunk_falls_back_when_no_projection_available():
    cameras = [{"world_view_transform": torch.eye(4), "camera_center": torch.zeros(3)} for _ in range(3)]

    indices, bboxes, mode = sample_cameras_for_chunk(
        cameras,
        torch.tensor([10.0, 10.0, 10.0]),
        torch.tensor([11.0, 11.0, 11.0]),
        h=64,
        w=64,
        num_images=2,
    )

    assert len(indices) == 2
    assert len(bboxes) == 2
    assert mode == "fallback_unscored"


def test_bbox_mask_and_masked_l1_loss_restrict_loss_region():
    pred = torch.ones(3, 4, 4)
    target = torch.zeros(3, 4, 4)
    mask = bbox_mask((0, 0, 1, 1), h=4, w=4)

    loss = masked_l1_loss(pred, target, mask)

    assert mask.sum().item() == 4
    assert torch.isclose(loss, torch.tensor(1.0))


def test_validate_batch_sizes_returns_grad_accum():
    assert validate_batch_sizes(device_batch_size=2, total_batch_size=8) == 4


def test_checkpoint_payload_contains_standard_fields():
    model = torch.nn.Linear(2, 2)
    heads = torch.nn.Linear(2, 2)
    optim = torch.optim.Adam(list(model.parameters()) + list(heads.parameters()))

    payload = checkpoint_payload(3, model, heads, optim, {"mode": "scene"})

    assert set(payload) == {"step", "model", "encoding_heads", "optimizer", "config"}
    assert payload["step"] == 3
    assert payload["config"]["mode"] == "scene"


def test_run_smoke_test_builds_serializer_sequence():
    result = run_smoke_test("scene")

    assert result["mode"] == "scene"
    assert result["pos_tokens_shape"] == (5,)
    assert result["feat_tokens_shape"] == (5,)
    assert result["sequence_shape"] == (10,)
    assert result["rope_coords_shape"] == (10, 4)
    assert result["feat_vocab_size"] == CODEBOOK_SIZE + 2


def test_build_latent_token_payload_serializes_latent_grid():
    coords = torch.tensor([[1, 2, 3], [0, 0, 0], [2, 2, 2]])
    indices = torch.tensor([42, 0, CODEBOOK_SIZE - 1])

    payload = build_latent_token_payload(
        coords,
        indices,
        chunk_origin=torch.tensor([4, 5, 6]),
        voxel_size=0.025,
        latent_voxel_size=0.2,
        mode="scene",
        chunk_size=LATENT_CHUNK_SIZE,
        codebook_size=CODEBOOK_SIZE,
    )

    assert payload["mode"] == "scene"
    assert payload["latent_coords"].shape == (3, 3)
    assert payload["indices"].shape == (3,)
    assert payload["sequence"].shape[0] == 10
    assert payload["rope_coords"].shape == (10, 4)
    assert payload["loss_mask"].sum().item() == 8
