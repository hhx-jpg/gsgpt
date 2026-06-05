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

from nanochat.gaussian_grid import project_gaussians_to_grid, GaussianEncodingHeads, make_minkowski_coords
from nanochat.sparse_autoencoder import Sparse3DAutoencoder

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

# --- Optimizer (GSGPT Sec 4.2) ---
AE_LR             = 1e-4
AE_BETAS          = (0.9, 0.999)      # Adam default betas
AE_EPS            = 1e-8
COSINE_DECAY_TO   = 0.1               # decay to 10% of initial LR

# --- LFQ ---
CODEBOOK_SIZE     = 4096
BASE_CHANNELS     = 32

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
    encoding_heads = GaussianEncodingHeads(mode="scene").to(device)
    in_channels = encoding_heads.out_dim
    print(f"  encoded in_channels: {in_channels}")

    # --- Build model ---
    model = Sparse3DAutoencoder(
        in_channels=in_channels,
        mode="scene",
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
    grad_accum = args.total_batch_size // args.device_batch_size
    print(f"\nTraining: {total_steps} steps, device_batch={args.device_batch_size}, "
          f"grad_accum={grad_accum}, total_batch={args.total_batch_size}")

    start_time = time.time()
    step = 0
    scene_idx = 0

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
            quantized_features, indices, pred_scales, pred_rotations, pred_opacities, pred_shs, occ_logits = \
                model(sparse_in)

            M = pred_scales.shape[0]  # number of predicted voxels

            # --- Convert predicted voxel features back to Gaussians ---
            # Voxel coordinates are the same as input (or decoded coordinates)
            # For reconstruction, predicted Gaussians are at voxel centers + predicted offsets
            pred_voxel_centers = (voxel_coords.float() + 0.5) * VOXEL_SIZE
            pred_positions = pred_voxel_centers + pred_scales[:, :3]  # first 3 of scales as offsets hack

            # Colors from SH: use DC component (first 3 channels if SH format)
            pred_sh_flat = pred_shs
            if pred_shs.shape[-1] >= 3:
                pred_colors = torch.sigmoid(pred_shs[:, :3])  # RGB in [0, 1]
            else:
                pred_colors = torch.sigmoid(pred_shs.expand(-1, 3))

            pred_opacities_sig = torch.sigmoid(pred_opacities)

            # --- Camera sampling (GSGPT Appendix C) ---
            # Score cameras by visible chunk area, sample proportionally
            num_available = min(len(cameras), 48)  # sample from up to 48 cameras
            num_needed = min(NUM_RENDER_IMAGES, num_available)
            # Simple heuristic: pick random cameras (replace with chunk-visibility scoring)
            cam_indices = random.sample(range(num_available), num_needed)

            # --- Render & compute RGB + perceptual losses ---
            loss_rgb = 0.0
            loss_perc = 0.0

            for ci in cam_indices:
                cam_raw = cameras[ci]
                cam_dict = build_camera_dict(cam_raw)

                # Load GT image for this camera
                gt_img = torchvision.io.read_image(
                    scene_data["image_files"][ci]
                ).float().to(device) / 255.0  # (3, H, W)

                # Render predicted Gaussians
                pred_img = render_gaussians(
                    pred_positions, pred_scales, pred_rotations,
                    pred_opacities_sig, pred_colors, cam_dict, RENDER_H, RENDER_W,
                )
                pred_img = pred_img.clamp(0, 1)

                # TODO: mask rendered/GT images to chunk region using depth maps
                # For now: full-image loss
                loss_rgb += F.l1_loss(pred_img, gt_img)
                loss_perc += perceptual_loss_fn(
                    pred_img.unsqueeze(0), gt_img.unsqueeze(0)
                )

            loss_rgb = loss_rgb / num_needed
            loss_perc = loss_perc / num_needed

            # --- Occupancy loss (BCE) ---
            loss_occ = 0.0
            for occ_logit in occ_logits:
                occ_pred = occ_logit.F  # (M_up, 1) logits
                # Target: all voxels present in the decoded grid are "occupied"
                occ_target = torch.ones_like(occ_pred)
                loss_occ += F.binary_cross_entropy_with_logits(occ_pred, occ_target)

            loss_occ = loss_occ / len(occ_logits)

            # --- LFQ entropy loss (GSGPT Eq. 1) ---
            # Encourages uniform codebook usage
            # L_LFQ from the LFQ module: we approximate with entropy of the code usage
            unique_counts = torch.bincount(indices, minlength=CODEBOOK_SIZE).float()
            probs = unique_counts / unique_counts.sum()
            entropy = -(probs * torch.log(probs + 1e-10)).sum()
            max_entropy = math.log(CODEBOOK_SIZE)
            loss_lfq = F.softplus(max_entropy - entropy + 5)  # offset softplus per paper

            # --- Combined loss (GSGPT Eq. 1) ---
            loss = (
                LAMBDA_RGB  * loss_rgb +
                LAMBDA_PERC * loss_perc +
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
                "step": step,
                "model": model.state_dict(),
                "encoding_heads": encoding_heads.state_dict(),
                "optimizer": optimizer.state_dict(),
            }, ckpt)
            print(f"  Saved: {ckpt}")

        step += 1

    print(f"\nDone. Total time: {(time.time() - start_time)/60:.1f}m")


# ==============================================================================
# CLI
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GSGPT Autoencoder Training")

    parser.add_argument("--data-root", type=str, required=True,
                        help="Root directory containing per-scene folders")
    parser.add_argument("--device-batch-size", type=int, default=1,
                        help="Samples per device per step")
    parser.add_argument("--total-batch-size", type=int, default=8,
                        help="Effective batch size (paper: 8 for scenes)")
    parser.add_argument("--num-iterations", type=int, default=200000,
                        help="Total training steps")
    parser.add_argument("--device-type", type=str, default="",
                        help="cuda|cpu (empty=auto)")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--out-dir", type=str, default="runs/gsgpt_ae")

    args = parser.parse_args()
    train(args)
