"""
GSGPT Section 3.2: 3D Grid Serialization & Vocabulary Design.

Converts a sparse latent grid (after CNN encoder + LFQ) into a 1D token sequence
for autoregressive GPT training, and back.
"""

import torch

# Special token IDs shared across both vocabularies
BOS_ID = 0
EOS_ID = 1
SPECIAL_TOKENS = 2  # BOS + EOS


def xyz_to_rel_position(coords, chunk_size):
    """
    Convert (x, y, z) voxel coordinates to a relative position index within the chunk,
    using xyz traversal with z as the least significant dimension.

    i.e. z varies fastest, then y, then x:
        rel_pos = z + chunk_z * (y + chunk_y * x)
    """
    chunk_z, chunk_y, chunk_x = chunk_size  # (Z, Y, X) to match z-fast ordering
    return coords[:, 2] + chunk_z * (coords[:, 1] + chunk_y * coords[:, 0])


def rel_position_to_xyz(rel_positions, chunk_size):
    """
    Inverse of xyz_to_rel_position: relative index → (x, y, z) integer coordinates.
    """
    chunk_z, chunk_y, chunk_x = chunk_size
    z = rel_positions % chunk_z
    y = (rel_positions // chunk_z) % chunk_y
    x = rel_positions // (chunk_z * chunk_y)
    return torch.stack([x, y, z], dim=-1)


class GridSerializer:
    """
    Serializes a sparse 3D latent grid into an interleaved position/feature token
    sequence, following GSGPT Section 3.2.

    Sequence layout:
        [BOS] [pos_0, feat_0] [pos_1, feat_1] ... [pos_N, feat_N] [EOS]

    Two separate vocabularies:
      - Position vocab: BOS(0), EOS(1), then chunk_size positions  (size = SPECIAL_TOKENS + |chunk|)
      - Feature vocab: BOS(0), EOS(1), then codebook entries       (size = SPECIAL_TOKENS + codebook_size)
    """

    def __init__(self, chunk_size, codebook_size):
        """
        Args:
            chunk_size: (Z, Y, X) max extent of the latent grid chunk in voxel units.
                        e.g. for a 0.2m latent voxel in a 3.2m × 3.2m × 2.4m chunk:
                        chunk_size = (12, 16, 16)  (Z, Y, X)
            codebook_size: number of LFQ codebook entries (e.g. 4096).
        """
        self.chunk_size = chunk_size
        self.chunk_z, self.chunk_y, self.chunk_x = chunk_size
        self.codebook_size = codebook_size
        self.num_positions = self.chunk_z * self.chunk_y * self.chunk_x

        # Vocabulary sizes (used by GPT position/feature heads)
        self.pos_vocab_size = SPECIAL_TOKENS + self.num_positions
        self.feat_vocab_size = SPECIAL_TOKENS + codebook_size

    def encode(self, voxel_coords, feature_indices):
        """
        Convert a sparse latent grid to an interleaved 1D token sequence.

        Args:
            voxel_coords:   (M, 3) long tensor, occupied voxel coordinates within the chunk.
                            Coordinates are in (x, y, z) order, already relative to chunk origin.
            feature_indices:(M,)  long tensor, LFQ codebook indices (0..codebook_size-1).

        Returns:
            pos_tokens:  (2+M,) long tensor, position vocabulary tokens  (BOS, p0, p1, ..., pN, EOS)
            feat_tokens: (2+M,) long tensor, feature vocabulary tokens   (BOS, f0, f1, ..., fN, EOS)
        """
        M = voxel_coords.shape[0]

        # 1. Sort by xyz traversal order (z fastest, then y, then x)
        rel_pos = xyz_to_rel_position(voxel_coords, self.chunk_size)
        sort_idx = torch.argsort(rel_pos)
        sorted_rel_pos = rel_pos[sort_idx]
        sorted_feats = feature_indices[sort_idx]

        # 2. Map relative position to vocabulary ID (offset by SPECIAL_TOKENS)
        pos_ids = sorted_rel_pos + SPECIAL_TOKENS   # (M,), range [2, pos_vocab_size-1]
        feat_ids = sorted_feats + SPECIAL_TOKENS     # (M,), range [2, feat_vocab_size-1]

        # 3. Interleave: BOS, p0, f0, p1, f1, ..., pN, fN, EOS
        pos_tokens = torch.cat([
            torch.tensor([BOS_ID], device=pos_ids.device, dtype=pos_ids.dtype),
            pos_ids,
            torch.tensor([EOS_ID], device=pos_ids.device, dtype=pos_ids.dtype),
        ])
        feat_tokens = torch.cat([
            torch.tensor([BOS_ID], device=feat_ids.device, dtype=feat_ids.dtype),
            feat_ids,
            torch.tensor([EOS_ID], device=feat_ids.device, dtype=feat_ids.dtype),
        ])

        return pos_tokens, feat_tokens, sort_idx

    def decode(self, pos_tokens, feat_tokens):
        """
        Convert a predicted interleaved token sequence back to a sparse latent grid.

        Strips BOS/EOS, extracts position→coordinate and feature→codebook mappings.

        Args:
            pos_tokens:  (2+M,) long tensor, predicted position vocabulary tokens.
            feat_tokens: (2+M,) long tensor, predicted feature vocabulary tokens.

        Returns:
            voxel_coords:   (M, 3) long tensor, voxel coordinates (x, y, z).
            feature_indices:(M,)  long tensor, LFQ codebook indices (0..codebook_size-1).
        """
        assert pos_tokens.shape == feat_tokens.shape
        assert pos_tokens[0].item() == BOS_ID and feat_tokens[0].item() == BOS_ID
        assert pos_tokens[-1].item() == EOS_ID and feat_tokens[-1].item() == EOS_ID

        # Strip BOS and EOS, extract vocabulary offset
        pos_ids = pos_tokens[1:-1] - SPECIAL_TOKENS   # (M,), relative positions
        feat_ids = feat_tokens[1:-1] - SPECIAL_TOKENS  # (M,), codebook indices

        voxel_coords = rel_position_to_xyz(pos_ids, self.chunk_size)
        return voxel_coords, feat_ids

    def make_interleaved_sequence(self, pos_tokens, feat_tokens):
        """
        Interleave pos/feat tokens into a single flat sequence for GPT input.

        Returns:
            seq:  (2*T,) long tensor, interleaved [BOS_pos, BOS_feat, p0, f0, ..., pN, fN, EOS_pos, EOS_feat]
            coords: (2*T, 4) long tensor, for 4D RoPE: (x, y, z, token_type)
            loss_mask: (2*T,) bool, which positions contribute to loss (non-BOS tokens)
        """
        assert pos_tokens.shape == feat_tokens.shape
        T = pos_tokens.shape[0]  # includes BOS and EOS
        device = pos_tokens.device

        # Interleave: BOS_pos, BOS_feat, p0, f0, ..., pN, fN, EOS_pos, EOS_feat
        seq = torch.empty(2 * T, dtype=pos_tokens.dtype, device=device)
        seq[0::2] = pos_tokens   # even indices: position tokens
        seq[1::2] = feat_tokens  # odd indices:  feature tokens

        # Build 4D RoPE coords: (x, y, z, token_type)
        # token_type = 0 for position tokens, 1 for feature tokens
        rel_positions = pos_tokens - SPECIAL_TOKENS  # (T,), relative positions
        xyz = rel_position_to_xyz(rel_positions.clamp(min=0), self.chunk_size)  # (T, 3)

        coords = torch.zeros(2 * T, 4, dtype=torch.long, device=device)
        # Position tokens (even indices → coords[0::2])
        coords[0::2, 0] = xyz[:, 0]
        coords[0::2, 1] = xyz[:, 1]
        coords[0::2, 2] = xyz[:, 2]
        coords[0::2, 3] = 0  # token_type = 0

        # Feature tokens (odd indices → coords[1::2])
        coords[1::2, 0] = xyz[:, 0]
        coords[1::2, 1] = xyz[:, 1]
        coords[1::2, 2] = xyz[:, 2]
        coords[1::2, 3] = 1  # token_type = 1

        # Loss mask: BOS tokens don't contribute to loss
        loss_mask = torch.ones(2 * T, dtype=torch.bool, device=device)
        loss_mask[:2] = False  # mask out BOS_pos and BOS_feat

        return seq, coords, loss_mask

    @property
    def bop_token(self):
        """Begin-of-sequence token id (same for both vocabularies)."""
        return BOS_ID

    @property
    def eos_token(self):
        """End-of-sequence token id (same for both vocabularies)."""
        return EOS_ID


if __name__ == "__main__":
    # Smoke test with a synthetic latent grid
    chunk_size = (12, 16, 16)  # Z=12, Y=16, X=16  (latent voxels at 0.2m → 2.4×3.2×3.2m)
    codebook_size = 4096
    serializer = GridSerializer(chunk_size, codebook_size)

    print(f"Position vocab size: {serializer.pos_vocab_size}")
    print(f"Feature vocab size: {serializer.feat_vocab_size}")

    # Create random occupied voxels (respect per-dim chunk bounds)
    M = 50
    chunk_z, chunk_y, chunk_x = chunk_size
    voxel_coords = torch.stack([
        torch.randint(0, chunk_x, (M,)),  # x
        torch.randint(0, chunk_y, (M,)),  # y
        torch.randint(0, chunk_z, (M,)),  # z
    ], dim=-1)
    feature_indices = torch.randint(0, codebook_size, (M,))

    # Encode to tokens
    pos_tokens, feat_tokens, sort_idx = serializer.encode(voxel_coords, feature_indices)
    print(f"\nEncoded: {M} occupied voxels → pos_tokens={pos_tokens.shape}, feat_tokens={feat_tokens.shape}")
    print(f"  Sequence: BOS, (p_i, f_i) × {M}, EOS")
    print(f"  pos_tokens[:6]: {pos_tokens[:6].tolist()}")
    print(f"  feat_tokens[:6]: {feat_tokens[:6].tolist()}")

    # Verify xyz ordering
    rel_positions = pos_tokens[1:-1] - SPECIAL_TOKENS
    assert torch.all(rel_positions[1:] >= rel_positions[:-1]), "NOT sorted by xyz order!"
    print("  ✓ xyz traversal order verified")

    # Interleave into flat sequence
    seq, coords, loss_mask = serializer.make_interleaved_sequence(pos_tokens, feat_tokens)
    print(f"\nInterleaved sequence: {seq.shape}")
    print(f"  4D RoPE coords: {coords.shape}")
    print(f"  seq[:8]: {seq[:8].tolist()}")         # BOS(0), BOS(0), p0, f0, p1, f1, ...
    print(f"  coords[:4]:\n{coords[:4]}")            # BOS→(0,0,0,0), BOS→(0,0,0,1), p0→(x,y,z,0), f0→(x,y,z,1)
    print(f"  loss_mask[:4]: {loss_mask[:4].tolist()}")  # [False, False, True, True, ...]

    # Round-trip: decode back
    recovered_coords, recovered_feats = serializer.decode(pos_tokens, feat_tokens)
    assert torch.equal(recovered_coords, voxel_coords[sort_idx]), "Round-trip coordinate mismatch!"
    assert torch.equal(recovered_feats, feature_indices[sort_idx]), "Round-trip feature mismatch!"
    print(f"\n✓ Round-trip encode→decode intact ({M} voxels)")
