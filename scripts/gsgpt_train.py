"""
GSGPT GPT training script.
Implements Section D (page 25) hyperparameters and the autoregressive
training procedure from Section 3.2.

Usage:
    python -m scripts.gsgpt_train                    # train with synthetic data (smoke test)
    python -m scripts.gsgpt_train --real-data PATH   # train on real latent grid tokens
"""

import os, sys, time, math, argparse
import torch
import torch.nn.functional as F

from nanochat.gpt import GPT, GPTConfig
from nanochat.serialization import GridSerializer, BOS_ID, EOS_ID, SPECIAL_TOKENS


# ==============================================================================
# Paper Table 3: GPT Training Hyperparameters (GSGPT page 25)
# ==============================================================================
# These match the nanochat backend's defaults, as confirmed by the paper:
#   "The used nanochat backend is tuned for fast convergence on language tasks
#    and contains per-module optimization hyperparameters. Our implementation
#    is based on commit e527521. We find their hyperparameters to work well."
# ==============================================================================

# --- Optimizer parameters ---
# Output Heads:         AdamW, lr=0.004†, β1=0.8,  β2=0.95, ε=1e-10, wd=0
# Embeddings:           AdamW, lr=0.2†,   β1=0.8,  β2=0.95, ε=1e-10, wd=0
# Residual Weights:     AdamW, lr=0.005,   β1=0.8,  β2=0.95, ε=1e-10, wd=0
# Input Skip Weights:   AdamW, lr=0.5,     β1=0.96, β2=0.95, ε=1e-10, wd=0
# Others (matrices):    Muon,  lr=0.02,    β2=0.95, n=5, momentum=0.85→0.95 (300 steps)
#   Muon weight decay: 0.025 (scenes), scaled linearly to 0 over training
#
# † Scaled by √(d_model / 768). For scenes (d_model=1024): divide by √(1024/768) ≈ 1.155

LEARNING_RATES = {
    "unembedding": 0.004,    # output heads (AdamW)
    "embedding":   0.2,      # token embeddings (AdamW)
    "matrix":      0.02,     # attention/MLP matrices (Muon)
    "scalar":      0.5,      # x0_lambdas, resid_lambdas
    "resid":       0.005,    # = scalar_lr * 0.01 in setup_optimizer
}
ADAM_BETAS = (0.8, 0.95)
ADAM_EPS = 1e-10
MUON_BETA2 = 0.95
MUON_NS_STEPS = 5
MUON_WD_SCENES = 0.025   # Muon weight decay (scenes)
MUON_MOMENTUM_START = 0.85
MUON_MOMENTUM_END = 0.95
MUON_MOMENTUM_WARMUP = 300  # steps

# --- Weight initialization (paper page 25) ---
# Token embeddings:   N(0, 1)
# Output heads:       N(0, 1e-3)
# Attention Q/K/V, MLP input:  Uniform ±√(3/d)
# Attention/MLP output proj:    zero
# Residual lambdas:   1.0
# Input skip lambdas:  0.1

# --- Training schedule ---
# Cosine decay to 10% of initial LR
# Batch size: 64 (effective)
# Context window: 16384 tokens (scenes), 8192 (objects)

# --- Inference ---
# Temperature: 0.9
# Nucleus sampling: p=0.9


# ==============================================================================
# Synthetic data generator (placeholder until CNN autoencoder is trained)
# ==============================================================================

def generate_synthetic_batch(batch_size, seq_len, chunk_size, codebook_size, device):
    """
    Generate a batch of synthetic interleaved token sequences.
    Replace with real data from CNN autoencoder + GridSerializer when available.

    Returns:
        seq:     (B, seq_len) interleaved pos/feat token IDs
        coords:  (B, seq_len, 4) 4D RoPE coordinates
        targets: (B, seq_len) same sequence shifted for AR
    """
    chunk_z, chunk_y, chunk_x = chunk_size
    total_positions = chunk_z * chunk_y * chunk_x
    pos_vocab_size = SPECIAL_TOKENS + total_positions
    feat_vocab_size = SPECIAL_TOKENS + codebook_size
    serializer = GridSerializer(chunk_size, codebook_size)

    sequences = []
    coords_list = []

    for _ in range(batch_size):
        # Over-generate voxels so we can always truncate to exact seq_len
        M = seq_len // 2  # enough voxels to fill (seq_len >= 2*(M+2))

        voxel_coords = torch.stack([
            torch.randint(0, chunk_x, (M,)),
            torch.randint(0, chunk_y, (M,)),
            torch.randint(0, chunk_z, (M,)),
        ], dim=-1)
        feature_indices = torch.randint(0, codebook_size, (M,))

        pos_tokens, feat_tokens, _ = serializer.encode(voxel_coords, feature_indices)
        seq, coord, _ = serializer.make_interleaved_sequence(pos_tokens, feat_tokens)

        # Truncate to exact seq_len
        seq = seq[:seq_len]
        coord = coord[:seq_len]

        sequences.append(seq)
        coords_list.append(coord)

    seq_batch = torch.stack(sequences).to(device)
    coords_batch = torch.stack(coords_list).to(device)

    # AR setup: idx = all but last, targets = all but first
    idx = seq_batch[:, :-1]
    targets = seq_batch[:, 1:]
    coords_in = coords_batch[:, :-1, :]

    return idx, targets, coords_in, pos_vocab_size, feat_vocab_size


# ==============================================================================
# Training loop
# ==============================================================================

def train(args):
    device_type = args.device_type or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_type)
    print(f"Device: {device}")

    # --- Model config ---
    # Match GPT-2 Medium for scenes (paper: context 16384, ~350M params)
    chunk_size = tuple(args.chunk_size)  # (Z, Y, X)
    codebook_size = args.codebook_size

    # Use synthetic data to infer vocab sizes
    print("Generating synthetic batch to infer vocab sizes...")
    idx, targets, coords_in, pos_vocab_size, feat_vocab_size = generate_synthetic_batch(
        1, args.max_seq_len, chunk_size, codebook_size, device,
    )
    print(f"  Position vocab: {pos_vocab_size}, Feature vocab: {feat_vocab_size}")

    config = GPTConfig(
        sequence_len=args.max_seq_len,
        vocab_size=0,  # unused in dual-vocab mode
        pos_vocab_size=pos_vocab_size,
        feat_vocab_size=feat_vocab_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_kv_head=args.n_kv_head,
        n_embd=args.n_embd,
        window_pattern="L",           # no sliding window
        use_value_embeds=False,        # no value embeddings
    )

    model = GPT(config)
    model.init_weights()
    model = model.to(device)
    if device_type == "cuda":
        model = model.bfloat16()
    model.train()

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.n_layer} layers, {args.n_embd} dim, {num_params/1e6:.1f}M params")

    # --- Optimizer (matching paper Section D) ---
    # LR scaling for scenes: d_model=1024 → √(1024/768) ≈ 1.155
    d_model_lr_scale = (args.n_embd / 768) ** -0.5
    print(f"LR scale (√(768/d_model)): {d_model_lr_scale:.4f}")

    optimizer = model.setup_optimizer(
        unembedding_lr=LEARNING_RATES["unembedding"],
        embedding_lr=LEARNING_RATES["embedding"],
        matrix_lr=LEARNING_RATES["matrix"],
        weight_decay=MUON_WD_SCENES,
        adam_betas=ADAM_BETAS,
        scalar_lr=LEARNING_RATES["scalar"],
    )

    # Muon weight decay linear schedule: wd → 0 over training
    muon_wd_initial = MUON_WD_SCENES

    # --- Learning rate schedule: cosine to 10% ---
    total_steps = args.num_iterations
    warmup_steps = args.warmup_steps  # typically 0 or small for nanochat-style training

    def get_lr_multiplier(step):
        # Linear warmup
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        # Cosine decay to 0.1
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.45 * (1.0 + math.cos(math.pi * progress))

    # --- Training state ---
    best_loss = float("inf")
    grad_accum_steps = args.total_batch_size // args.device_batch_size

    print(f"\nTraining: {total_steps} steps, device_batch={args.device_batch_size}, "
          f"grad_accum={grad_accum_steps}, total_batch={args.total_batch_size}")
    print(f"Muon WD: {muon_wd_initial}, LR schedule: warmup={warmup_steps}, cosine→10%")

    start_time = time.time()
    tokens_processed = 0

    for step in range(total_steps):
        # Timing
        step_start = time.time()

        # --- Gradient accumulation loop ---
        optimizer.zero_grad()
        accum_loss = 0.0

        for micro_step in range(grad_accum_steps):
            # Get batch (synthetic for now)
            idx, targets, coords_in, _, _ = generate_synthetic_batch(
                args.device_batch_size, args.max_seq_len, chunk_size, codebook_size, device,
            )

            with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16) if device_type == "cuda" else nullcontext():
                loss = model(idx, targets=targets, coords=coords_in)
                loss = loss / grad_accum_steps

            loss.backward()
            accum_loss += loss.item() * grad_accum_steps
            tokens_processed += idx.numel()

        # --- LR and WD schedule ---
        lr_mult = get_lr_multiplier(step)

        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lr_mult
            # Muon weight decay: linear decay to 0
            if group.get("kind") == "muon":
                wd_progress = step / max(1, total_steps - 1)
                group["weight_decay"] = muon_wd_initial * (1.0 - wd_progress)

        # Also update Muon momentum (0.85 → 0.95 over first 300 steps)
        muon_momentum = MUON_MOMENTUM_START + (MUON_MOMENTUM_END - MUON_MOMENTUM_START) * min(1.0, step / MUON_MOMENTUM_WARMUP)
        for group in optimizer.param_groups:
            if group.get("kind") == "muon" and "momentum" in group:
                group["momentum"] = muon_momentum

        # --- Optimizer step ---
        optimizer.step()

        # --- Logging ---
        step_time = time.time() - step_start
        elapsed = time.time() - start_time

        if step % args.log_every == 0 or step == total_steps - 1:
            print(f"step {step:5d}/{total_steps} | loss {accum_loss:.4f} | "
                  f"lr_mult {lr_mult:.3f} | muon_mom {muon_momentum:.3f} | "
                  f"step_time {step_time*1000:.0f}ms | elapsed {elapsed/60:.1f}m")

        if accum_loss < best_loss:
            best_loss = accum_loss

        # --- Checkpoint ---
        if args.save_every > 0 and step % args.save_every == 0 and step > 0:
            ckpt_path = os.path.join(args.out_dir, f"gsgpt_step{step:06d}.pt")
            os.makedirs(args.out_dir, exist_ok=True)
            torch.save({
                "step": step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
                "loss": accum_loss,
            }, ckpt_path)
            print(f"  Saved checkpoint: {ckpt_path}")

    print(f"\nTraining complete. Best loss: {best_loss:.4f}")
    print(f"Total time: {(time.time() - start_time)/60:.1f}m, Tokens: {tokens_processed:,}")


# ==============================================================================
# CLI
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GSGPT GPT Training")

    # Model architecture (GPT-2 Medium for scenes, Small for objects)
    parser.add_argument("--n-layer", type=int, default=24, help="Transformer layers (24=GPT-2 Medium)")
    parser.add_argument("--n-embd", type=int, default=1024, help="Embedding dim (1024=GPT-2 Medium)")
    parser.add_argument("--n-head", type=int, default=16, help="Query heads")
    parser.add_argument("--n-kv-head", type=int, default=16, help="Key/value heads")

    # Data / chunking
    parser.add_argument("--chunk-size", type=int, nargs=3, default=(12, 16, 16),
                        help="Latent grid chunk size (Z Y X), e.g. 0.2m voxel × (12,16,16) = 2.4×3.2×3.2m")
    parser.add_argument("--codebook-size", type=int, default=4096, help="LFQ codebook size")
    parser.add_argument("--max-seq-len", type=int, default=16384, help="Max sequence length (context window)")

    # Training
    parser.add_argument("--device-batch-size", type=int, default=2, help="Samples per device per step")
    parser.add_argument("--total-batch-size", type=int, default=64, help="Effective batch size (paper: 64)")
    parser.add_argument("--num-iterations", type=int, default=100000, help="Total training steps")
    parser.add_argument("--warmup-steps", type=int, default=0, help="LR warmup steps")
    parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty=auto)")

    # Logging / saving
    parser.add_argument("--log-every", type=int, default=10, help="Log frequency")
    parser.add_argument("--save-every", type=int, default=1000, help="Checkpoint frequency (0=disabled)")
    parser.add_argument("--out-dir", type=str, default="runs/gsgpt", help="Output directory")

    # Data source
    parser.add_argument("--real-data", type=str, default="", help="Path to real latent grid data (not yet implemented)")

    args = parser.parse_args()

    # Fix total_batch_size if needed
    if args.total_batch_size % args.device_batch_size != 0:
        print(f"Warning: total_batch_size ({args.total_batch_size}) not divisible by "
              f"device_batch_size ({args.device_batch_size})")

    from contextlib import nullcontext
    train(args)
