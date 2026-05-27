import torch
import torch.nn as nn
import math

class LFQ(nn.Module):
    """
    Lookup-Free Quantization (LFQ) Layer
    Unlike traditional VQ-VAE that relies on nearest-neighbor search over a parameterized codebook,
    LFQ relies on independent binary latent variables (+1 or -1) generated via sign().
    """
    def __init__(self, in_channels, codebook_size=4096):
        super().__init__()
        self.codebook_size = codebook_size
        self.codebook_dim = int(math.log2(codebook_size))
        assert 2 ** self.codebook_dim == self.codebook_size, "Codebook size must be a power of 2"
        
        # We project input features to codebook_dim dimensions before quantizing
        self.proj = nn.Linear(in_channels, self.codebook_dim)

    def forward(self, x):
        # x expected shape: (B, N, in_channels) or (B, in_channels, x, y, z)
        # For simplicity of projection, usually features are channel-last: (B, ..., C)
        
        # 1. Project to logarithmic dimensions
        z = self.proj(x)
        
        # 2. Binarize using sign (Lookup-Free Quantization)
        # We use a Straight-Through Estimator (STE) to enable gradient flow during backprop
        z_quantized = torch.sign(z)
        # If z = 0, sign is 0, which breaks binary assumption. Replace 0 with 1 or -1.
        z_quantized = z_quantized + (z_quantized == 0).float()

        # Compute STE: forward uses z_quantized, backward uses gradients of z
        z_ste = z + (z_quantized - z).detach()
        
        # 3. Calculate indices based on binary values
        # Map from [-1, 1] to [0, 1]
        binary_indices = (z_quantized > 0).long()
        
        # Create powers of 2 for decoding the binary vectors into integers
        # e.g. for 12 dims: [2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1]
        powers_of_2 = 2 ** torch.arange(self.codebook_dim - 1, -1, -1, device=x.device, dtype=torch.long)
        indices = (binary_indices * powers_of_2).sum(dim=-1)
        
        # Return the quantized latent representation (which acts as token features), and the discrete token index
        return z_ste, indices

    def indices_to_latents(self, indices):
        """
        Since this is lookup-free, decoding an index back to latent features is purely bitwise operations.
        (Optional helper for when GPT generates indices and you need to decode them)
        """
        # Create binary representation back from integers
        shifts = torch.arange(self.codebook_dim - 1, -1, -1, device=indices.device)
        binary = (indices.unsqueeze(-1) >> shifts) & 1
        
        # Map [0, 1] back to [-1, 1]
        latents = binary.float() * 2.0 - 1.0
        return latents

