"""
Train the GSGPT Sparse 3D Convolutional Autoencoder (CNN + LFQ).

Training parameters from:
  - GSGPT Section 4.2 (loss weights, optimizer, schedule)
  - GSGPT Appendix C (chunk/camera sampling, encoder/decoder heads)
  - L3DG Section 3.4 (CNN architecture details, occupancy loss)

Loss function (GSGPT Eq. 1):
  L = λ_RGB·L_RGB + λ_perc·L_perc + λ_occ·L_occ + λ_LFQ·softplus(L_LFQ + 5)

Usage:
  python -m scripts.gsgpt_train_autoencoder --data-root DATA_PATH
"""

import os, sys, time, math, argparse, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.transforms.functional import resize

from nanochat.gaussian_grid import project_gaussians_to_grid, GaussianEncodingHeads, make_minkowski_coords
from nanochat.sparse_autoencoder import Sparse3DAutoencoder, occupancy_loss_for_logits
from nanochat.serialization import GridSerializer

try:
    import MinkowskiEngine as ME
except ImportError:  # pragma: no cover - depends on CUDA/Linux runtime
    ME = None

try:
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
except ImportError:  # pragma: no cover - depends on CUDA extension runtime
    GaussianRasterizationSettings = None
    GaussianRasterizer = None


def require_training_extensions():
    missing = []
    if ME is None:
        missing.append("MinkowskiEngine")
    if GaussianRasterizationSettings is None or GaussianRasterizer is None:
        missing.append("diff_gaussian_rasterization")
    if missing:
        raise ImportError(
            "GSGPT autoencoder training requires CUDA/Linux runtime extensions: "
            + ", ".join(missing)
        )


# ==============================================================================
# Paper hyperparameters (GSGPT Sec 4.2 & Appendix C)
# ==============================================================================

# --- Voxel / chunk ---
VOXEL_SIZE        = 0.025    # base voxel size (m)
CHUNK_SIZE_M      = (3.2, 3.2, 2.4)  # chunk extent in metres (X, Y, Z)
CHUNK_VOXELS      = tuple(int(s / VOXEL_SIZE) for s in CHUNK_SIZE_M)  # (128, 128, 96)
MIN_OCCUPANCY     = 0.2      # minimum chunk occupancy fraction
MAX_CHUNK_TRIES   = 10       # candidate chunks per step

# --- Loss weights (GSGPT Sec 4.2, scenes) ---
LAMBDA_RGB        = 7.5
LAMBDA_PERC       = 0.3
LAMBDA_OCC        = 1.0
LAMBDA_LFQ        = 0.1
NUM_RENDER_IMAGES = 12       # images per training step
CAMERA_CANDIDATE_MULTIPLIER = 8
MIN_ASE_CHUNK_COVERAGE = 0.4

# --- Optimizer (GSGPT Sec 4.2) ---
AE_LR             = 1e-4
AE_BETAS          = (0.9, 0.999)      # Adam default betas
AE_EPS            = 1e-8
COSINE_DECAY_TO   = 0.1               # decay to 10% of initial LR

# --- LFQ ---
CODEBOOK_SIZE     = 4096
LATENT_VOXEL_SIZE = VOXEL_SIZE * 8
LATENT_CHUNK_SIZE = (12, 16, 16)  # (Z, Y, X) for 2.4m x 3.2m x 3.2m scene chunks at 0.2m

# --- Rendering ---
RENDER_H          = 512
RENDER_W          = 512
FOV_Y             = 60.0              # vertical FOV in degrees
ZNEAR             = 0.01
ZFAR              = 100.0
SH_DEGREE         = 0                 # no view-dependent effects for scenes


# ==============================================================================
# Data utilities
# ==============================================================================

def mode_settings(mode):
    if mode == "scene":
        return {
            "num_render_images": 12,
            "total_batch_size": 8,
            "lambda_rgb": 7.5,
            "lambda_perc": 0.3,
            "chunk_voxels": CHUNK_VOXELS,
            "latent_chunk_size": LATENT_CHUNK_SIZE,
        }
    if mode == "object":
        return {
            "num_render_images": 4,
            "total_batch_size": 24,
            "lambda_rgb": 12.5,
            "lambda_perc": 0.1,
            "chunk_voxels": (128, 128, 128),
            "latent_chunk_size": (32, 32, 32),
        }
    raise ValueError(f"mode must be 'scene' or 'object', got {mode!r}")


def validate_batch_sizes(device_batch_size, total_batch_size):
    if device_batch_size <= 0 or total_batch_size <= 0:
        raise ValueError("device_batch_size and total_batch_size must be positive")
    if total_batch_size % device_batch_size != 0:
        raise ValueError(
            f"total_batch_size ({total_batch_size}) must be divisible by device_batch_size ({device_batch_size})"
        )
    return total_batch_size // device_batch_size


def checkpoint_payload(step, model, encoding_heads, optimizer, config):
    return {
        "step": step,
        "model": model.state_dict(),
        "encoding_heads": encoding_heads.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "config": config,
    }


def run_smoke_test(mode="scene"):
    settings = mode_settings(mode)
    serializer = GridSerializer(settings["latent_chunk_size"], CODEBOOK_SIZE)
    coords = torch.tensor([[0, 0, 0], [1, 2, 3], [15, 15, 11]], dtype=torch.long)
    if mode == "object":
        coords = torch.tensor([[0, 0, 0], [1, 2, 3], [31, 31, 31]], dtype=torch.long)
    indices = torch.tensor([0, 42, CODEBOOK_SIZE - 1], dtype=torch.long)
    pos_tokens, feat_tokens, sort_idx = serializer.encode(coords, indices)
    seq, rope_coords, loss_mask = serializer.make_interleaved_sequence(pos_tokens, feat_tokens)
    return {
        "mode": mode,
        "pos_tokens_shape": tuple(pos_tokens.shape),
        "feat_tokens_shape": tuple(feat_tokens.shape),
        "sequence_shape": tuple(seq.shape),
        "rope_coords_shape": tuple(rope_coords.shape),
        "loss_mask_true": int(loss_mask.sum().item()),
        "sort_idx": sort_idx.tolist(),
        "pos_vocab_size": serializer.pos_vocab_size,
        "feat_vocab_size": serializer.feat_vocab_size,
    }

def load_scene_data(data_root, scene_name):
    """
    Load a single scene: Gaussians from Scaffold-GS + rendered images + cameras.

    Expected directory structure:
      data_root/
        scene_name/
          gaussians.pt         # dict: positions, scales, rotations, opacities, shs
          images/              # rendered RGB images (512×512)
          cameras.pt           # dict: world_view_transform, projection_matrix, etc.

    Returns a dict or None if data is missing.
    """
    scene_dir = os.path.join(data_root, scene_name)
    gauss_path = os.path.join(scene_dir, "gaussians.pt")
    cam_path = os.path.join(scene_dir, "cameras.pt")
    img_dir = os.path.join(scene_dir, "images")

    if not all(os.path.exists(p) for p in [gauss_path, cam_path, img_dir]):
        return None

    gaussians = torch.load(gauss_path, map_location="cpu", weights_only=True)
    cameras = torch.load(cam_path, map_location="cpu", weights_only=True)
    image_files = sorted([
        os.path.join(img_dir, f) for f in os.listdir(img_dir)
        if f.endswith((".png", ".jpg", ".jpeg"))
    ])

    # Position is under "positions" or "xyz"
    if "positions" in gaussians:
        positions = gaussians["positions"]
    elif "xyz" in gaussians:
        positions = gaussians["xyz"]
    else:
        raise KeyError("Gaussian data missing 'positions'/'xyz' key")

    shs = gaussians.get("shs", gaussians.get("features_rest", None))
    colors = gaussians.get("colors", gaussians.get("color", gaussians.get("features_dc", None)))
    if colors is None:
        colors = torch.zeros(positions.shape[0], 3)
    if colors.ndim == 3 and colors.shape[1] == 1 and colors.shape[2] == 3:
        colors = colors[:, 0, :]

    return {
        "positions": positions,          # (N, 3)
        "scales":    gaussians["scales"],        # (N, 3) or (N, 6) [diagonal]
        "rotations": gaussians["rotations"],      # (N, 4) quaternions
        "opacities": gaussians["opacities"],      # (N, 1)
        "colors":    colors,             # (N, 3)
        "shs":       shs,                # optional (N, C) or (N, C, 3)
        "cameras":   cameras,
        "image_files": image_files,
    }


# ==============================================================================
# Chunk sampling (GSGPT Appendix C)
# ==============================================================================

def sample_chunk(positions, chunk_voxels, voxel_size, min_occupancy=MIN_OCCUPANCY):
    """
    Sample a spatial chunk from the scene.
    Returns (chunk_origin_voxel, chunk_mask) or raises if no valid chunk found.
    """
    voxel_coords = torch.floor(positions / voxel_size).long()
    cv_x, cv_y, cv_z = chunk_voxels  # (X, Y, Z) in voxels

    # Scene bounds in voxels
    vmin = voxel_coords.min(dim=0).values
    vmax = voxel_coords.max(dim=0).values

    best_origin = None
    best_occ = 0.0

    for _ in range(MAX_CHUNK_TRIES):
        ox = random.randint(vmin[0].item(), max(vmin[0].item(), vmax[0].item() - cv_x))
        oy = random.randint(vmin[1].item(), max(vmin[1].item(), vmax[1].item() - cv_y))
        oz = random.randint(vmin[2].item(), max(vmin[2].item(), vmax[2].item() - cv_z))

        in_chunk = (
            (voxel_coords[:, 0] >= ox) & (voxel_coords[:, 0] < ox + cv_x) &
            (voxel_coords[:, 1] >= oy) & (voxel_coords[:, 1] < oy + cv_y) &
            (voxel_coords[:, 2] >= oz) & (voxel_coords[:, 2] < oz + cv_z)
        )
        occ = in_chunk.float().mean().item()
        if occ >= min_occupancy:
            return torch.tensor([ox, oy, oz]), in_chunk
        if occ > best_occ:
            best_occ = occ
            best_origin = torch.tensor([ox, oy, oz])

    # No chunk met threshold — use best
    in_chunk = (
        (voxel_coords[:, 0] >= best_origin[0]) & (voxel_coords[:, 0] < best_origin[0] + cv_x) &
        (voxel_coords[:, 1] >= best_origin[1]) & (voxel_coords[:, 1] < best_origin[1] + cv_y) &
        (voxel_coords[:, 2] >= best_origin[2]) & (voxel_coords[:, 2] < best_origin[2] + cv_z)
    )
    return best_origin, in_chunk


# ==============================================================================
# Camera sampling and chunk-aware image masks (GSGPT Appendix C)
# ==============================================================================

def chunk_bounds_world(chunk_origin_voxel, chunk_voxels, voxel_size, device=None):
    origin = torch.as_tensor(chunk_origin_voxel, dtype=torch.float32, device=device) * voxel_size
    extent = torch.as_tensor(chunk_voxels, dtype=torch.float32, device=device) * voxel_size
    return origin, origin + extent


def chunk_bbox_corners(bounds_min, bounds_max):
    xs = torch.stack([bounds_min[0], bounds_max[0]])
    ys = torch.stack([bounds_min[1], bounds_max[1]])
    zs = torch.stack([bounds_min[2], bounds_max[2]])
    corners = torch.stack(torch.meshgrid(xs, ys, zs, indexing="ij"), dim=-1).reshape(-1, 3)
    return corners


def project_points_to_screen(points, camera, h, w):
    transform = camera.get("full_proj_transform", camera.get("projection_matrix"))
    if transform is None:
        return None
    transform = transform.to(device=points.device, dtype=points.dtype)
    ones = torch.ones(points.shape[0], 1, device=points.device, dtype=points.dtype)
    hom = torch.cat([points, ones], dim=-1)
    clip = hom @ transform
    valid = clip[:, 3].abs() > 1e-6
    if not valid.any():
        return None
    ndc = clip[valid, :3] / clip[valid, 3:4].clamp_min(1e-6)
    in_front = ndc[:, 2] >= -1.0
    if not in_front.any():
        return None
    ndc = ndc[in_front]
    x = (ndc[:, 0] * 0.5 + 0.5) * (w - 1)
    y = (1.0 - (ndc[:, 1] * 0.5 + 0.5)) * (h - 1)
    return torch.stack([x, y], dim=-1)


def bbox_from_projected_points(points_2d, h, w):
    if points_2d is None or points_2d.numel() == 0:
        return None
    x0 = points_2d[:, 0].min().clamp(0, w - 1)
    x1 = points_2d[:, 0].max().clamp(0, w - 1)
    y0 = points_2d[:, 1].min().clamp(0, h - 1)
    y1 = points_2d[:, 1].max().clamp(0, h - 1)
    if x1 <= x0 or y1 <= y0:
        return None
    return int(x0.floor().item()), int(y0.floor().item()), int(x1.ceil().item()), int(y1.ceil().item())


def bbox_area_score(bbox, h, w):
    if bbox is None:
        return 0.0
    x0, y0, x1, y1 = bbox
    return max(0.0, (x1 - x0 + 1) * (y1 - y0 + 1) / float(h * w))


def bbox_mask(bbox, h, w, device=None):
    mask = torch.zeros(1, h, w, device=device, dtype=torch.float32)
    if bbox is None:
        return mask
    x0, y0, x1, y1 = bbox
    mask[:, y0:y1 + 1, x0:x1 + 1] = 1.0
    return mask


def depth_chunk_mask(depth_map, bounds_min, bounds_max, camera, h, w):
    # Dataset depth conventions vary. Until camera-specific unprojection is
    # wired, use the projected bbox and depth validity as a conservative mask.
    bbox = projected_chunk_bbox(bounds_min, bounds_max, camera, h, w)
    if bbox is None:
        return None
    mask = bbox_mask(bbox, h, w, device=depth_map.device)
    if depth_map.ndim == 2:
        depth_valid = depth_map.unsqueeze(0) > 0
    else:
        depth_valid = depth_map[:1] > 0
    if depth_valid.shape[-2:] != (h, w):
        depth_valid = resize(depth_valid.float(), [h, w]) > 0.5
    return mask * depth_valid.to(dtype=mask.dtype)


def projected_chunk_bbox(bounds_min, bounds_max, camera, h, w):
    corners = chunk_bbox_corners(bounds_min, bounds_max)
    points_2d = project_points_to_screen(corners, camera, h, w)
    return bbox_from_projected_points(points_2d, h, w)


def score_camera_for_chunk(camera, bounds_min, bounds_max, h, w, min_coverage=0.0):
    bbox = projected_chunk_bbox(bounds_min, bounds_max, camera, h, w)
    score = bbox_area_score(bbox, h, w)
    if score < min_coverage:
        score = 0.0
    return score, bbox


def sample_cameras_for_chunk(cameras, bounds_min, bounds_max, h, w, num_images, candidate_multiplier=8):
    if len(cameras) == 0 or num_images <= 0:
        return [], [], "none"

    candidate_count = min(len(cameras), max(num_images, num_images * candidate_multiplier))
    candidate_indices = random.sample(range(len(cameras)), candidate_count)
    scored = []
    for idx in candidate_indices:
        score, bbox = score_camera_for_chunk(cameras[idx], bounds_min, bounds_max, h, w)
        scored.append((idx, score, bbox))

    positive = [item for item in scored if item[1] > 0]
    if not positive:
        chosen = scored[:num_images]
        return [x[0] for x in chosen], [x[2] for x in chosen], "fallback_unscored"

    weights = torch.tensor([x[1] for x in positive], dtype=torch.float32)
    sample_count = min(num_images, len(positive))
    sampled = torch.multinomial(weights, sample_count, replacement=False).tolist()
    chosen = [positive[i] for i in sampled]
    return [x[0] for x in chosen], [x[2] for x in chosen], "projected_bbox"


def chunk_mask_for_camera(cam_raw, bbox, bounds_min, bounds_max, h, w, device):
    depth = cam_raw.get("depth", cam_raw.get("depth_map", None))
    if depth is not None:
        depth = depth.to(device)
        mask = depth_chunk_mask(depth, bounds_min.to(device), bounds_max.to(device), cam_raw, h, w)
        if mask is not None and mask.sum() > 0:
            return mask.to(device), "depth"
    mask = bbox_mask(bbox, h, w, device=device)
    if mask.sum() > 0:
        return mask, "projected_bbox"
    return torch.ones(1, h, w, device=device), "full_image_fallback"


def masked_l1_loss(pred, target, mask):
    mask = mask.to(device=pred.device, dtype=pred.dtype)
    if mask.shape[-2:] != pred.shape[-2:]:
        mask = resize(mask, list(pred.shape[-2:]))
    denom = mask.sum().clamp_min(1.0) * pred.shape[0]
    return (pred - target).abs().mul(mask).sum() / denom


def build_latent_token_payload(latent_coords, indices, *, chunk_origin, voxel_size, latent_voxel_size, mode, chunk_size, codebook_size):
    serializer = GridSerializer(chunk_size, codebook_size)
    pos_tokens, feat_tokens, sort_idx = serializer.encode(latent_coords.long(), indices.long())
    sequence, rope_coords, loss_mask = serializer.make_interleaved_sequence(pos_tokens, feat_tokens)
    return {
        "mode": mode,
        "latent_coords": latent_coords[sort_idx].long().cpu(),
        "indices": indices[sort_idx].long().cpu(),
        "chunk_origin": torch.as_tensor(chunk_origin).long().cpu(),
        "voxel_size": voxel_size,
        "latent_voxel_size": latent_voxel_size,
        "chunk_size": tuple(chunk_size),
        "codebook_size": codebook_size,
        "pos_tokens": pos_tokens.cpu(),
        "feat_tokens": feat_tokens.cpu(),
        "sequence": sequence.cpu(),
        "rope_coords": rope_coords.cpu(),
        "loss_mask": loss_mask.cpu(),
    }


def export_latents(args):
    require_training_extensions()
    device = torch.device(args.device_type or ("cuda" if torch.cuda.is_available() else "cpu"))
    settings = mode_settings(args.mode)
    scene_names = sorted([
        d for d in os.listdir(args.data_root)
        if os.path.isdir(os.path.join(args.data_root, d))
    ])
    if not scene_names:
        raise FileNotFoundError(f"No scene folders found in {args.data_root}")

    encoding_heads = GaussianEncodingHeads(mode=args.mode, sh_dim=12 if args.mode == "object" else 0).to(device)
    model = Sparse3DAutoencoder(
        in_channels=encoding_heads.out_dim,
        mode=args.mode,
        codebook_size=CODEBOOK_SIZE,
    ).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    encoding_heads.load_state_dict(checkpoint["encoding_heads"])
    model.eval()
    encoding_heads.eval()

    os.makedirs(args.out_dir, exist_ok=True)
    exported = []
    with torch.no_grad():
        for scene_name in scene_names:
            scene_data = load_scene_data(args.data_root, scene_name)
            if scene_data is None:
                continue
            positions = scene_data["positions"].to(device)
            scales = scene_data["scales"].to(device)
            rotations = scene_data["rotations"].to(device)
            opacities = scene_data["opacities"].to(device)
            colors = scene_data["colors"].to(device)

            chunk_origin, chunk_mask = sample_chunk(positions, settings["chunk_voxels"], VOXEL_SIZE)
            chunk_pos = positions[chunk_mask]
            chunk_origin_world = chunk_origin.float().to(device) * VOXEL_SIZE
            chunk_pos_rel = chunk_pos - chunk_origin_world.unsqueeze(0)
            voxel_coords, voxel_features = project_gaussians_to_grid(
                chunk_pos_rel,
                scales[chunk_mask],
                rotations[chunk_mask],
                opacities[chunk_mask],
                colors[chunk_mask],
                voxel_size=VOXEL_SIZE,
                encoding_heads=encoding_heads,
            )
            me_coords = make_minkowski_coords(voxel_coords, batch_index=0)
            sparse_in = ME.SparseTensor(features=voxel_features, coordinates=me_coords)
            latent_sparse = model.encode(sparse_in)
            _, _, indices = model.quantize(latent_sparse)
            latent_coords = latent_sparse.C[:, 1:].long()
            payload = build_latent_token_payload(
                latent_coords,
                indices,
                chunk_origin=chunk_origin,
                voxel_size=VOXEL_SIZE,
                latent_voxel_size=LATENT_VOXEL_SIZE,
                mode=args.mode,
                chunk_size=settings["latent_chunk_size"],
                codebook_size=CODEBOOK_SIZE,
            )
            out_path = os.path.join(args.out_dir, f"{scene_name}_latents.pt")
            torch.save(payload, out_path)
            exported.append(out_path)
            print(f"exported {out_path}")
    return exported


# ==============================================================================
# Rendering helper
# ==============================================================================

def render_gaussians(positions, scales, rotations, opacities, colors, camera, h, w):
    """
    Render Gaussians from a single camera viewpoint.

    Args:
        positions: (N, 3)
        scales:    (N, 3) or (N, 6)
        rotations: (N, 4) quaternions (w, x, y, z)
        opacities: (N, 1)
        colors:    (N, 3) RGB
        camera:    dict with keys: world_view_transform, full_proj_transform, camera_center
        h, w:      image dimensions

    Returns:
        rendered: (3, h, w) RGB image
    """
    N = positions.shape[0]
    if N == 0:
        return torch.zeros(3, h, w, device=positions.device)

    tanfovx = math.tan(FOV_Y * math.pi / 360)
    tanfovy = tanfovx * h / w

    raster_settings = GaussianRasterizationSettings(
        image_height=h,
        image_width=w,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=torch.tensor([0.0, 0.0, 0.0], device=positions.device),
        scale_modifier=1.0,
        viewmatrix=camera["world_view_transform"],
        projmatrix=camera["full_proj_transform"],
        sh_degree=SH_DEGREE,
        campos=camera["camera_center"],
        prefiltered=False,
        debug=False,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    # Ensure correct shapes
    if scales.shape[-1] == 6:
        scales_3 = scales[:, :3]
    else:
        scales_3 = scales

    # Quaternion format: (w, x, y, z) for the rasterizer
    if rotations.shape[-1] == 4:
        rots = rotations
    else:
        rots = torch.cat([torch.ones(N, 1, device=rotations.device), rotations], dim=-1)

    # Colors: (N, 3) RGB in [0, 1]
    if colors.shape[-1] != 3:
        colors = colors.expand(-1, 3)

    rendered, _, _ = rasterizer(
        means3D=positions,
        means2D=torch.zeros(N, 2, device=positions.device),  # dummy, computed internally
        shs=None,
        colors_precomp=colors,
        opacities=opacities.squeeze(-1),
        scales=scales_3,
        rotations=rots,
        cov3D_precomp=None,
    )
    return rendered  # (3, h, w)


def build_camera_dict(cam_raw):
    """
    Convert a raw camera entry to the dict format expected by render_gaussians.
    Adapt to your actual camera format — this is a template.
    """
    return {
        "world_view_transform": cam_raw["world_view_transform"],
        "full_proj_transform":  cam_raw["full_proj_transform"],
        "camera_center":        cam_raw["camera_center"],
    }


# ==============================================================================
# VGG19 Perceptual Loss (GSGPT Eq. 1, L3DG Eq. 9)
# ==============================================================================

class VGGPerceptualLoss(nn.Module):
    """VGG19 perceptual loss — first 5 feature layers before maxpool."""

    def __init__(self):
        super().__init__()
        vgg = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1).features
        self.layers = nn.ModuleList()
        self.layer_names = []
        count = 0
        for layer in vgg:
            self.layers.append(layer)
            if isinstance(layer, nn.Conv2d):
                count += 1
                self.layer_names.append(f"conv{count}")
            if count == 5:
                break
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, pred, target):
        """
        Args:
            pred, target: (B, 3, H, W), both in [0, 1] or normalized.
        Returns:
            scalar loss
        """
        loss = 0.0
        x, y = pred, target
        for name, layer in zip(self.layer_names, self.layers):
            x = layer(x)
            y = layer(y)
            # Normalize each layer by sqrt(num_elements) per L3DG Eq. 9
            n = math.sqrt(x.numel() // x.shape[0])
            loss += F.mse_loss(x, y) / n
        return loss / len(self.layer_names)


# ==============================================================================
# Training
# ==============================================================================

def train(args):
    require_training_extensions()
    device = torch.device(args.device_type or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    settings = mode_settings(args.mode)
    effective_total_batch_size = args.total_batch_size or settings["total_batch_size"]
    grad_accum = validate_batch_sizes(args.device_batch_size, effective_total_batch_size)

    # --- Discover scenes ---
    scene_names = sorted([
        d for d in os.listdir(args.data_root)
        if os.path.isdir(os.path.join(args.data_root, d))
    ])
    print(f"Found {len(scene_names)} scenes")

    # --- Infer in_channels from first scene ---
    scene_data = load_scene_data(args.data_root, scene_names[0])
    if scene_data is None:
        raise FileNotFoundError(f"No valid data found in {args.data_root}")
    # Scene training does not model view-dependent appearance; use color only.
    encoding_heads = GaussianEncodingHeads(mode=args.mode, sh_dim=12 if args.mode == "object" else 0).to(device)
    in_channels = encoding_heads.out_dim
    print(f"  encoded in_channels: {in_channels}")

    # --- Build model ---
    model = Sparse3DAutoencoder(
        in_channels=in_channels,
        mode=args.mode,
        codebook_size=CODEBOOK_SIZE,
    ).to(device)
    # Perceptual loss
    perceptual_loss_fn = VGGPerceptualLoss().to(device)

    num_params = sum(p.numel() for p in model.parameters())
    enc_params = sum(p.numel() for p in encoding_heads.parameters())
    print(f"  Autoencoder params: {num_params/1e6:.2f}M")
    print(f"  Encoding heads params: {enc_params/1e6:.2f}M")

    # --- Optimizer ---
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(encoding_heads.parameters()),
        lr=AE_LR, betas=AE_BETAS, eps=AE_EPS,
    )
    total_steps = args.num_iterations

    def get_lr(step):
        progress = step / max(1, total_steps - 1)
        return AE_LR * (COSINE_DECAY_TO + (1 - COSINE_DECAY_TO) * 0.5 * (1 + math.cos(math.pi * progress)))

    # --- Training loop ---
    print(f"\nTraining: {total_steps} steps, device_batch={args.device_batch_size}, "
          f"grad_accum={grad_accum}, total_batch={effective_total_batch_size}")

    start_time = time.time()
    step = 0
    scene_idx = 0
    mask_fallback_modes_seen = set()

    while step < total_steps:
        optimizer.zero_grad()
        accum_loss = 0.0
        accum_rgb = 0.0
        accum_perc = 0.0
        accum_occ = 0.0
        accum_lfq = 0.0

        for micro_step in range(grad_accum):
            # Load scene (round-robin through scenes)
            scene_data = load_scene_data(args.data_root, scene_names[scene_idx % len(scene_names)])
            scene_idx += 1
            if scene_data is None:
                continue
            positions = scene_data["positions"].to(device)
            scales    = scene_data["scales"].to(device)
            rotations = scene_data["rotations"].to(device)
            opacities = scene_data["opacities"].to(device)
            colors    = scene_data["colors"].to(device)
            cameras   = scene_data["cameras"]

            # --- Chunk sampling ---
            chunk_origin, chunk_mask = sample_chunk(positions, CHUNK_VOXELS, VOXEL_SIZE)
            # Filter Gaussians to chunk and make coordinates relative to chunk
            chunk_pos = positions[chunk_mask]
            chunk_origin_world = chunk_origin.float() * VOXEL_SIZE
            chunk_pos_rel = chunk_pos - chunk_origin_world.unsqueeze(0).to(device)
            chunk_scales    = scales[chunk_mask]
            chunk_rotations = rotations[chunk_mask]
            chunk_opacities = opacities[chunk_mask]
            chunk_colors    = colors[chunk_mask]

            if chunk_pos.shape[0] < 4:
                continue  # too few Gaussians

            # --- Project to sparse grid ---
            voxel_coords, voxel_features = project_gaussians_to_grid(
                chunk_pos_rel, chunk_scales, chunk_rotations, chunk_opacities, chunk_colors,
                voxel_size=VOXEL_SIZE, encoding_heads=encoding_heads,
            )
            # Build ME.SparseTensor
            # MinkowskiEngine expects coords as (batch_idx, x, y, z)
            me_coords = make_minkowski_coords(voxel_coords, batch_index=0)
            sparse_in = ME.SparseTensor(features=voxel_features, coordinates=me_coords)

            # --- Autoencoder forward ---
            ae_out = model(sparse_in)
            quantized_features = ae_out["quantized_latents"]
            indices = ae_out["indices"]
            pred = ae_out["pred"]
            occ_logits = ae_out["occ_logits"]

            # --- Convert predicted voxel features back to Gaussians ---
            # Voxel coordinates are the same as input (or decoded coordinates)
            # For reconstruction, predicted Gaussians are at voxel centers + predicted offsets
            pred_voxel_centers = (voxel_coords.float() + 0.5) * VOXEL_SIZE
            pred_positions = pred_voxel_centers + pred["offset"]
            pred_scales = pred["scale"]
            pred_rotations = pred["rotation"]
            pred_opacities = pred["opacity"]
            pred_colors = pred["color"]

            # --- Camera sampling (GSGPT Appendix C) ---
            bounds_min, bounds_max = chunk_bounds_world(chunk_origin, CHUNK_VOXELS, VOXEL_SIZE, device=device)
            num_needed = min(settings["num_render_images"], len(cameras))
            cam_indices, cam_bboxes, camera_sampling_mode = sample_cameras_for_chunk(
                cameras,
                bounds_min.detach().cpu(),
                bounds_max.detach().cpu(),
                RENDER_H,
                RENDER_W,
                num_needed,
                candidate_multiplier=CAMERA_CANDIDATE_MULTIPLIER,
            )

            # --- Render & compute RGB + perceptual losses ---
            loss_rgb = 0.0
            loss_perc = 0.0

            for ci, chunk_bbox in zip(cam_indices, cam_bboxes):
                cam_raw = cameras[ci]
                cam_dict = build_camera_dict(cam_raw)

                # Load GT image for this camera
                gt_img = torchvision.io.read_image(
                    scene_data["image_files"][ci]
                ).float().to(device) / 255.0  # (3, H, W)

                # Render predicted Gaussians
                pred_img = render_gaussians(
                    pred_positions, pred_scales, pred_rotations,
                    pred_opacities, pred_colors, cam_dict, RENDER_H, RENDER_W,
                )
                pred_img = pred_img.clamp(0, 1)

                chunk_mask_img, mask_mode = chunk_mask_for_camera(
                    cam_raw,
                    chunk_bbox,
                    bounds_min,
                    bounds_max,
                    pred_img.shape[-2],
                    pred_img.shape[-1],
                    device,
                )
                if mask_mode not in mask_fallback_modes_seen and mask_mode != "depth":
                    print(f"  chunk mask fallback: {mask_mode} (camera_sampling={camera_sampling_mode})")
                    mask_fallback_modes_seen.add(mask_mode)

                loss_rgb += masked_l1_loss(pred_img, gt_img, chunk_mask_img)
                loss_perc += perceptual_loss_fn(
                    (pred_img * chunk_mask_img).unsqueeze(0),
                    (gt_img * chunk_mask_img).unsqueeze(0),
                )

            loss_rgb = loss_rgb / num_needed
            loss_perc = loss_perc / num_needed

            # --- Occupancy loss (BCE) ---
            loss_occ = occupancy_loss_for_logits(
                occ_logits,
                me_coords,
                downsample_stages=model.config.downsample_stages,
            )

            # --- LFQ entropy loss (GSGPT Eq. 1) ---
            # LFQ returns a normalized codebook usage loss; Eq. 1 wraps it with
            # an offset softplus to keep the term positive.
            loss_lfq = F.softplus(model.lfq.codebook_usage_loss(indices) + 5)

            # --- Combined loss (GSGPT Eq. 1) ---
            loss = (
                settings["lambda_rgb"] * loss_rgb +
                settings["lambda_perc"] * loss_perc +
                LAMBDA_OCC  * loss_occ +
                LAMBDA_LFQ  * loss_lfq
            ) / grad_accum

            loss.backward()
            accum_loss += loss.item() * grad_accum
            accum_rgb  += loss_rgb.item()
            accum_perc += loss_perc.item()
            accum_occ  += loss_occ.item()
            accum_lfq  += loss_lfq.item()

        # --- Optimizer step ---
        lr = get_lr(step)
        for g in optimizer.param_groups:
            g["lr"] = lr
        optimizer.step()

        # --- Logging ---
        if step % args.log_every == 0 or step == total_steps - 1:
            elapsed = time.time() - start_time
            print(f"step {step:6d}/{total_steps} | loss {accum_loss:.4f} | "
                  f"rgb {accum_rgb:.4f} perc {accum_perc:.4f} "
                  f"occ {accum_occ:.4f} lfq {accum_lfq:.4f} | lr {lr:.2e} | {elapsed/60:.1f}m")

        # --- Checkpoint ---
        if args.save_every > 0 and step % args.save_every == 0 and step > 0:
            os.makedirs(args.out_dir, exist_ok=True)
            ckpt = os.path.join(args.out_dir, f"ae_step{step:06d}.pt")
            torch.save({
                **checkpoint_payload(
                    step,
                    model,
                    encoding_heads,
                    optimizer,
                    {
                        "mode": args.mode,
                        "codebook_size": CODEBOOK_SIZE,
                        "voxel_size": VOXEL_SIZE,
                        "latent_voxel_size": LATENT_VOXEL_SIZE,
                        "chunk_voxels": settings["chunk_voxels"],
                        "latent_chunk_size": settings["latent_chunk_size"],
                    },
                )
            }, ckpt)
            print(f"  Saved: {ckpt}")

        step += 1

    print(f"\nDone. Total time: {(time.time() - start_time)/60:.1f}m")


# ==============================================================================
# CLI
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GSGPT Autoencoder Training")

    parser.add_argument("--data-root", type=str, default="",
                        help="Root directory containing per-scene folders")
    parser.add_argument("--mode", type=str, choices=["scene", "object"], default="scene")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run a local CPU-safe serializer/config smoke test and exit")
    parser.add_argument("--export-latents", action="store_true",
                        help="Encode scenes to latent grid tokens and exit")
    parser.add_argument("--checkpoint", type=str, default="",
                        help="Autoencoder checkpoint path for --export-latents")
    parser.add_argument("--device-batch-size", type=int, default=1,
                        help="Samples per device per step")
    parser.add_argument("--total-batch-size", type=int, default=0,
                        help="Effective batch size (default: paper setting per mode)")
    parser.add_argument("--num-iterations", type=int, default=200000,
                        help="Total training steps")
    parser.add_argument("--device-type", type=str, default="",
                        help="cuda|cpu (empty=auto)")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--out-dir", type=str, default="runs/gsgpt_ae")

    args = parser.parse_args()
    if args.smoke_test:
        print(run_smoke_test(args.mode))
    elif args.export_latents:
        if not args.data_root:
            raise ValueError("--data-root is required for --export-latents")
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for --export-latents")
        export_latents(args)
    else:
        if not args.data_root:
            raise ValueError("--data-root is required for training")
        train(args)
