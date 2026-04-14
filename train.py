"""
Training loop for the mini GPT.

Key concepts:
  - **Teacher forcing**: during training, we feed the ground-truth tokens as
    input (not the model's own predictions). This is standard for LM training.
  - **Cross-entropy loss**: measures how well the predicted probability
    distribution matches the actual next token.
  - **AdamW optimiser**: Adam with decoupled weight decay — the standard
    choice for training transformers.
  - **Learning rate schedule**: linear warmup, then cosine decay.
  - **Gradient clipping**: prevents exploding gradients.

Usage:
    python train.py                     # train with default (small) config
    python train.py --medium            # train with medium config
    python train.py --max-iters 10000   # override any training parameter
"""

import argparse
import math
import os
import time

import torch

from config import ModelConfig, TrainConfig
from data import TextDataset
from model import GPT


def get_device(preference: str) -> str:
    """Resolve device preference to an actual device string."""
    if preference != "auto":
        return preference
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_lr(it: int, train_config: TrainConfig) -> float:
    """
    Learning rate schedule: linear warmup + cosine decay.

    1. For the first `warmup_iters` steps, linearly increase from 0 to `learning_rate`.
    2. Then cosine-decay down to `min_lr` over the remaining steps.

    This is the standard schedule used in GPT-2/3.
    """
    # Linear warmup
    if it < train_config.warmup_iters:
        return train_config.learning_rate * (it + 1) / train_config.warmup_iters

    # After max_iters, return min_lr
    if it >= train_config.max_iters:
        return train_config.min_lr

    # Cosine decay between warmup_iters and max_iters
    decay_ratio = (it - train_config.warmup_iters) / (
        train_config.max_iters - train_config.warmup_iters
    )
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # goes from 1 to 0
    return train_config.min_lr + coeff * (train_config.learning_rate - train_config.min_lr)


@torch.no_grad()
def estimate_loss(
    model: GPT, dataset: TextDataset, train_config: TrainConfig, device: str
) -> dict[str, float]:
    """Estimate loss on train and val splits by averaging over eval_iters batches."""
    model.eval()
    losses = {}
    for split in ["train", "val"]:
        total = 0.0
        for _ in range(train_config.eval_iters):
            x, y = dataset.get_batch(split, train_config.batch_size, device)
            _, loss = model(x, y)
            total += loss.item()
        losses[split] = total / train_config.eval_iters
    model.train()
    return losses


def train(model_config: ModelConfig, train_config: TrainConfig):
    """Main training function."""

    device = get_device(train_config.device)
    print(f"Using device: {device}")

    # Data
    dataset = TextDataset(model_config)

    # Model
    model = GPT(model_config).to(device)

    # Optimiser — use AdamW with weight decay only on 2D parameters
    # (weights, not biases or layernorm params)
    decay_params = [p for _, p in model.named_parameters() if p.dim() >= 2]
    no_decay_params = [p for _, p in model.named_parameters() if p.dim() < 2]

    optim_groups = [
        {"params": decay_params, "weight_decay": train_config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(
        optim_groups, lr=train_config.learning_rate, betas=(0.9, 0.95)
    )

    # Training loop
    print(f"\nStarting training for {train_config.max_iters} iterations...")
    best_val_loss = float("inf")
    t0 = time.time()

    for it in range(train_config.max_iters):
        # Update learning rate
        lr = get_lr(it, train_config)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # Evaluate periodically
        if it % train_config.eval_interval == 0 or it == train_config.max_iters - 1:
            losses = estimate_loss(model, dataset, train_config, device)
            elapsed = time.time() - t0
            print(
                f"step {it:5d} | "
                f"train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | "
                f"lr {lr:.2e} | "
                f"time {elapsed:.1f}s"
            )

            # Save checkpoint if val loss improved
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                os.makedirs(train_config.checkpoint_dir, exist_ok=True)
                checkpoint = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "model_config": model_config,
                    "train_config": train_config,
                    "iter": it,
                    "best_val_loss": best_val_loss,
                }
                path = os.path.join(train_config.checkpoint_dir, "best.pt")
                torch.save(checkpoint, path)
                print(f"  -> saved checkpoint to {path}")

        # Forward pass
        x, y = dataset.get_batch("train", train_config.batch_size, device)
        _, loss = model(x, y)

        # Backward pass
        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)

        # Update weights
        optimizer.step()

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train mini GPT")
    parser.add_argument("--medium", action="store_true", help="Use medium (~85M) config")
    parser.add_argument("--max-iters", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    model_config = ModelConfig.medium() if args.medium else ModelConfig.small()
    train_config = TrainConfig()

    # CLI overrides
    if args.max_iters is not None:
        train_config.max_iters = args.max_iters
    if args.batch_size is not None:
        train_config.batch_size = args.batch_size
    if args.learning_rate is not None:
        train_config.learning_rate = args.learning_rate
    if args.device is not None:
        train_config.device = args.device

    train(model_config, train_config)


if __name__ == "__main__":
    main()
