"""
GSGPT Sparse 3D Convolutional Autoencoder.

Architecture follows L3DG [Roessle et al. 2024] with GSGPT modifications:
  - 3 downsampling stages (scenes: 0.025m → 0.2m voxel, 512× volume compression)
  - Lookup-Free Quantization (LFQ) instead of VQ
  - Occupancy prediction in decoder upsampling layers (BCE loss)
  - Per-attribute decoding heads (scales, rotations, opacities, SH)

Reference:
  L3DG Section 3.4, GSGPT Section 3.1 + Appendix C
"""

import math
import torch
import torch.nn as nn
import MinkowskiEngine as ME
from .autoencoder import LFQ


# ---------------------------------------------------------------------------
# Building blocks (following L3DG Section 3.4)
# ---------------------------------------------------------------------------

class ResBlock(nn.Module):
    """Residual block with optional channel change via 1×1 skip projection."""

    def __init__(self, in_ch, out_ch=None, dimension=3):
        super().__init__()
        out_ch = out_ch or in_ch
        self.conv1 = ME.MinkowskiConvolution(in_ch, out_ch, kernel_size=3, dimension=dimension)
        self.bn1 = ME.MinkowskiBatchNorm(out_ch)
        self.conv2 = ME.MinkowskiConvolution(out_ch, out_ch, kernel_size=3, dimension=dimension)
        self.bn2 = ME.MinkowskiBatchNorm(out_ch)
        self.relu = ME.MinkowskiReLU()
        self.skip = None
        if in_ch != out_ch:
            self.skip = ME.MinkowskiConvolution(in_ch, out_ch, kernel_size=1, dimension=dimension)

    def forward(self, x):
        residual = self.skip(x) if self.skip is not None else x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + residual
        out = self.relu(out)
        return out


class DownBlock(nn.Module):
    """
    L3DG downsampling block:
      "two residual blocks, where the first doubles the number of channels,
       followed by a convolutional block with stride 2"
    """

    def __init__(self, in_ch, out_ch, dimension=3):
        super().__init__()
        self.res1 = ResBlock(in_ch, out_ch, dimension)       # doubles channels
        self.res2 = ResBlock(out_ch, out_ch, dimension)
        self.down = nn.Sequential(
            ME.MinkowskiConvolution(out_ch, out_ch, kernel_size=3, stride=2, dimension=dimension),
            ME.MinkowskiBatchNorm(out_ch),
            ME.MinkowskiReLU(),
        )

    def forward(self, x):
        x = self.res1(x)
        x = self.res2(x)
        x = self.down(x)
        return x


class UpBlock(nn.Module):
    """
    L3DG upsampling block:
      "two residual blocks, where the first halves the number of channels,
       followed by a generative transpose convolution block with stride 2"
    Includes an occupancy prediction head for pruning (BCE loss during training).
    """

    def __init__(self, in_ch, out_ch, dimension=3):
        super().__init__()
        self.res1 = ResBlock(in_ch, out_ch, dimension)       # halves channels
        self.res2 = ResBlock(out_ch, out_ch, dimension)
        # Generative transpose conv: creates new spatial coordinates (L3DG Sec 3.2.2)
        self.up = ME.MinkowskiGenerativeConvolutionTranspose(
            out_ch, out_ch, kernel_size=3, stride=2, dimension=dimension,
        )
        # Occupancy prediction: per-voxel classification (occupied vs free)
        self.occ_head = nn.Sequential(
            ME.MinkowskiConvolution(out_ch, 1, kernel_size=1, dimension=dimension),
        )

    def forward(self, x):
        x = self.res1(x)
        x = self.res2(x)
        occ_logits = self.occ_head(x)
        x = self.up(x)
        return x, occ_logits


# ---------------------------------------------------------------------------
# Sparse 3D Autoencoder (GSGPT version)
# ---------------------------------------------------------------------------

class Sparse3DAutoencoder(nn.Module):
    """
    GSGPT scene autoencoder with 3-stage sparse CNN + LFQ.

    Encoder channel progression (base=32):
      in_ch → 32 → 64 → 128 → 256 → 512 → codebook_dim

    Decoder channel progression:
      codebook_dim → 512 → 256 → 128 → 64 → 32 → in_ch
    """

    def __init__(self, in_channels, base_channels=32, codebook_size=4096):
        super().__init__()
        self.codebook_dim = int(math.log2(codebook_size))  # 12
        self.in_channels = in_channels
        ch = base_channels  # 32

        # ---- Encoder ----
        # Input projection
        self.stem = nn.Sequential(
            ME.MinkowskiConvolution(in_channels, ch, kernel_size=3, dimension=3),
            ME.MinkowskiBatchNorm(ch),
            ME.MinkowskiReLU(),
        )
        # 3 downsampling stages
        self.enc_down1 = DownBlock(ch,     ch * 2)   #  32 →  64, stride 2
        self.enc_down2 = DownBlock(ch * 2, ch * 4)   #  64 → 128, stride 2
        self.enc_down3 = DownBlock(ch * 4, ch * 8)   # 128 → 256, stride 2
        # Bottleneck
        self.bottleneck = ResBlock(ch * 8, ch * 16)   # 256 → 512 (no stride change)
        # Latent projection
        self.to_latent = ME.MinkowskiConvolution(ch * 16, self.codebook_dim, kernel_size=3, dimension=3)

        # ---- Quantization ----
        self.lfq = LFQ(in_channels=self.codebook_dim, codebook_size=codebook_size)

        # ---- Decoder ----
        # Latent expansion
        self.from_latent = nn.Sequential(
            ME.MinkowskiConvolution(self.codebook_dim, ch * 16, kernel_size=3, dimension=3),
            ME.MinkowskiBatchNorm(ch * 16),
            ME.MinkowskiReLU(),
        )
        # 3 upsampling stages (reverse order, each with occupancy head)
        self.dec_up1 = UpBlock(ch * 16, ch * 8)   # 512 → 256, stride 2
        self.dec_up2 = UpBlock(ch * 8,  ch * 4)   # 256 → 128, stride 2
        self.dec_up3 = UpBlock(ch * 4,  ch * 2)   # 128 →  64, stride 2
        # Final refinement
        self.dec_final = nn.Sequential(
            ResBlock(ch * 2, ch * 2),
            ResBlock(ch * 2, ch * 2),
            ME.MinkowskiConvolution(ch * 2, in_channels, kernel_size=3, dimension=3),
        )

        # ---- Per-attribute decoding heads (GSGPT Appendix C) ----
        # Input features are packed as: [scales(3), rotations(4), opacities(1), shs(C)]
        self.head_scales = ME.MinkowskiConvolution(in_channels, 3, kernel_size=1, dimension=3)
        self.head_rotations = ME.MinkowskiConvolution(in_channels, 4, kernel_size=1, dimension=3)
        self.head_opacities = ME.MinkowskiConvolution(in_channels, 1, kernel_size=1, dimension=3)
        sh_dim = in_channels - 8  # 3+4+1 = 8 reserved for scales/rot/opacity
        self.head_shs = ME.MinkowskiConvolution(in_channels, max(sh_dim, 1), kernel_size=1, dimension=3)

    def forward(self, sparse_tensor):
        """
        Args:
            sparse_tensor: ME.SparseTensor with voxelized Gaussian features.

        Returns:
            quantized_features: (M, codebook_dim) LFQ latent per occupied voxel
            indices:            (M,)          LFQ codebook indices (0..codebook_size-1)
            pred_scales:        (M, 3)
            pred_rotations:     (M, 4)
            pred_opacities:     (M, 1)
            pred_shs:           (M, C)
            occ_logits:         list of ME.SparseTensor, occupancy logits per upsampling stage
        """
        # ---- Encode ----
        x = self.stem(sparse_tensor)
        x = self.enc_down1(x)
        x = self.enc_down2(x)
        x = self.enc_down3(x)
        x = self.bottleneck(x)
        z_e = self.to_latent(x)                          # latent features before quantization

        # ---- Quantize (LFQ) ----
        features = z_e.F                                 # (M, codebook_dim)
        quantized_features, indices = self.lfq(features) # (M, codebook_dim), (M,)

        # Rebuild sparse tensor with quantized features at bottleneck coordinates
        quantized_sparse = ME.SparseTensor(
            features=quantized_features,
            coordinate_map_key=z_e.coordinate_map_key,
            coordinate_manager=z_e.coordinate_manager,
        )

        # ---- Decode ----
        x = self.from_latent(quantized_sparse)
        x, occ1 = self.dec_up1(x)
        x, occ2 = self.dec_up2(x)
        x, occ3 = self.dec_up3(x)
        decoded = self.dec_final(x)

        # ---- Multi-head prediction ----
        pred_scales = self.head_scales(decoded).F
        pred_rotations = self.head_rotations(decoded).F
        pred_opacities = self.head_opacities(decoded).F
        pred_shs = self.head_shs(decoded).F

        occ_logits = [occ1, occ2, occ3]
        return quantized_features, indices, pred_scales, pred_rotations, pred_opacities, pred_shs, occ_logits


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== GSGPT Sparse3DAutoencoder ===")
    in_ch = 27  # pos_offset(3) + scale(3) + rot(4) + opacity(1) + sh(16)
    model = Sparse3DAutoencoder(in_channels=in_ch, base_channels=32, codebook_size=4096)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"  in_channels: {in_ch}")
    print(f"  codebook_dim: {model.codebook_dim}")
    print(f"  total params: {num_params/1e6:.2f}M")
    print(f"  LFQ in: {model.codebook_dim}, out: {model.codebook_dim} (binarized)")

    # Print architecture summary
    print(f"\n  Encoder: stem({in_ch}→32) → Down(32→64) → Down(64→128) → "
          f"Down(128→256) → Bottleneck(256→512) → Latent(512→{model.codebook_dim})")
    print(f"  LFQ: sign({model.codebook_dim}) → codebook indices (0..4095)")
    print(f"  Decoder: Latent({model.codebook_dim}→512) → Up(512→256) → "
          f"Up(256→128) → Up(128→64) → Final(64→{in_ch})")
    print(f"  Occupancy heads: 3 (one per upsampling stage)")
    print(f"  Output heads: scales(3), rotations(4), opacities(1), shs({in_ch-8})")
