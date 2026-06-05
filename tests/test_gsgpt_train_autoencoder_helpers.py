import torch

from scripts.gsgpt_train_autoencoder import (
    bbox_mask,
    chunk_bounds_world,
    masked_l1_loss,
    sample_cameras_for_chunk,
    score_camera_for_chunk,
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
