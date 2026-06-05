import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LFQ(nn.Module):
    """
    Lookup-Free Quantization for GaussianGPT latents.

    The paper specifies a 4-channel latent grid and a 4096-entry LFQ vocabulary,
    but does not publish the exact bit allocation. This implementation keeps the
    paper contract and uses an inferred learnable mapping:

      latent_channels(4) -> num_bits(12) -> token index(0..4095) -> latent_channels(4)

    The sign discretization uses a straight-through estimator so gradients flow
    through the bit logits while the forward pass uses binary bits.
    """

    def __init__(
        self,
        latent_channels: int | None = None,
        codebook_size: int = 4096,
        *,
        in_channels: int | None = None,
    ):
        super().__init__()
        if latent_channels is None:
            latent_channels = in_channels
        if latent_channels is None:
            raise ValueError("latent_channels is required")
        if in_channels is not None and in_channels != latent_channels:
            raise ValueError(f"in_channels={in_channels} must match latent_channels={latent_channels}")

        self.latent_channels = latent_channels
        self.codebook_size = codebook_size
        self.num_bits = int(math.log2(codebook_size))
        if 2 ** self.num_bits != self.codebook_size:
            raise ValueError("codebook_size must be a power of 2")

        self.to_bits = nn.Linear(latent_channels, self.num_bits)
        self.from_bits = nn.Linear(self.num_bits, latent_channels)

    @property
    def codebook_dim(self) -> int:
        """Backward-compatible alias for older call sites."""
        return self.num_bits

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if z.shape[-1] != self.latent_channels:
            raise ValueError(f"expected latent dim {self.latent_channels}, got {z.shape[-1]}")

        bit_logits = self.to_bits(z)
        bits_pm = torch.where(bit_logits >= 0, torch.ones_like(bit_logits), -torch.ones_like(bit_logits))
        bits_ste = bit_logits + (bits_pm - bit_logits).detach()
        indices = self.bits_to_indices(bits_pm > 0)
        z_q = self.from_bits(bits_ste)
        return z_q, indices

    def bits_to_indices(self, bits: torch.Tensor) -> torch.Tensor:
        bits = bits.to(dtype=torch.long)
        if bits.shape[-1] != self.num_bits:
            raise ValueError(f"expected {self.num_bits} bits, got {bits.shape[-1]}")
        powers = 2 ** torch.arange(self.num_bits - 1, -1, -1, device=bits.device, dtype=torch.long)
        return (bits * powers).sum(dim=-1)

    def indices_to_bits(self, indices: torch.Tensor, *, signed: bool = False) -> torch.Tensor:
        if not torch.is_tensor(indices):
            indices = torch.as_tensor(indices)
        if ((indices < 0) | (indices >= self.codebook_size)).any():
            raise ValueError(f"indices must be in [0, {self.codebook_size - 1}]")
        shifts = torch.arange(self.num_bits - 1, -1, -1, device=indices.device)
        bits = ((indices.long().unsqueeze(-1) >> shifts) & 1).float()
        if signed:
            bits = bits * 2.0 - 1.0
        return bits

    def indices_to_latents(self, indices: torch.Tensor) -> torch.Tensor:
        bits_pm = self.indices_to_bits(indices, signed=True)
        return self.from_bits(bits_pm)

    def codebook_usage_loss(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Entropy-style codebook usage loss.

        Lower is better: collapsed usage approaches 1, uniform usage approaches 0.
        The training script can wrap this as softplus(loss + 5) to match Eq. 1.
        """
        counts = torch.bincount(indices.reshape(-1).long(), minlength=self.codebook_size).float()
        probs = counts / counts.sum().clamp_min(1.0)
        entropy = -(probs * torch.log(probs.clamp_min(1e-10))).sum()
        max_entropy = math.log(self.codebook_size)
        return 1.0 - entropy / max_entropy

    def entropy_loss(self, indices: torch.Tensor) -> torch.Tensor:
        return self.codebook_usage_loss(indices)

    def commitment_loss(self, z: torch.Tensor, z_q: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(z, z_q.detach())
