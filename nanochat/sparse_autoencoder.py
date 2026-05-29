import math
import torch
import torch.nn as nn
import MinkowskiEngine as ME
from .autoencoder import LFQ

class Sparse3DAutoencoder(nn.Module):
    def __init__(self, in_channels, hidden_channels=128, codebook_size=4096):
        super().__init__()
        self.codebook_dim = int(math.log2(codebook_size))  # 12 for codebook_size=4096

        # 1. Sparse 3D CNN Encoder
        self.encoder = nn.Sequential(
            ME.MinkowskiConvolution(in_channels, hidden_channels, kernel_size=3, stride=1, dimension=3),
            ME.MinkowskiBatchNorm(hidden_channels),
            ME.MinkowskiReLU(),
            # Downsample
            ME.MinkowskiConvolution(hidden_channels, hidden_channels * 2, kernel_size=3, stride=2, dimension=3),
            ME.MinkowskiBatchNorm(hidden_channels * 2),
            ME.MinkowskiReLU()
        )

        # 2. Vector Quantization (LFQ) Layer
        # LFQ projects encoder output (hidden_channels*2) → codebook_dim (12) and binarizes via sign()
        self.lfq = LFQ(in_channels=hidden_channels * 2, codebook_size=codebook_size)

        # 3. Sparse 3D CNN Decoder
        # Input: codebook_dim (quantized binary latent from LFQ), NOT hidden_channels*2
        self.decoder = nn.Sequential(
            ME.MinkowskiConvolutionTranspose(self.codebook_dim, hidden_channels, kernel_size=3, stride=2, dimension=3),
            ME.MinkowskiBatchNorm(hidden_channels),
            ME.MinkowskiReLU(),
            ME.MinkowskiConvolution(hidden_channels, in_channels, kernel_size=3, stride=1, dimension=3)
        )
        
        # 4. Multi-head regressors to predict back Gaussian parameters
        # For simplicity, we output a single concatenated tensor of shape (N, 3+4+1+C)
        # But we structure it via separate MLPs (1x1 convs in Minkowski terms)
        
        # We assume input features were packed as [scales(3), rotations(4), opacities(1), shs(C)]
        self.head_scales = ME.MinkowskiConvolution(in_channels, 3, kernel_size=1, dimension=3)
        self.head_rotations = ME.MinkowskiConvolution(in_channels, 4, kernel_size=1, dimension=3)
        self.head_opacities = ME.MinkowskiConvolution(in_channels, 1, kernel_size=1, dimension=3)
        self.head_shs = ME.MinkowskiConvolution(in_channels, in_channels - 8, kernel_size=1, dimension=3)  # C = in_channels - 8

    def forward(self, sparse_tensor):
        """
        sparse_tensor is an instance of ME.SparseTensor 
        containing the voxelized Gaussians (coords and features)
        """
        # 1. Encode
        encoded_sparse = self.encoder(sparse_tensor)
        
        # 2. Quantize using Lookup-Free Quantization (LFQ)
        # We extract just the features, process them via LFQ, and plug them back into a SparseTensor
        features = encoded_sparse.F
        quantized_features, indices = self.lfq(features)
        
        # Create a new sparse tensor with the quantized features, keeping the same coordinates
        quantized_sparse = ME.SparseTensor(
            features=quantized_features,
            coordinate_map_key=encoded_sparse.coordinate_map_key,
            coordinate_manager=encoded_sparse.coordinate_manager
        )
        
        # 3. Decode
        decoded_sparse = self.decoder(quantized_sparse)
        
        # 4. Multi-head prediction
        pred_scales = self.head_scales(decoded_sparse).F
        pred_rotations = self.head_rotations(decoded_sparse).F
        pred_opacities = self.head_opacities(decoded_sparse).F
        pred_shs = self.head_shs(decoded_sparse).F
        
        return quantized_features, indices, pred_scales, pred_rotations, pred_opacities, pred_shs

