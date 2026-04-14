"""
Hyperparameters and configuration for the mini GPT.

Two preset sizes:
  - "small"  (~10M params): fits on a laptop CPU/GPU
  - "medium" (~85M params): needs a decent GPU (8GB+ VRAM)

All values can be overridden when constructing the dataclass.
"""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 4096        # BPE vocabulary size
    block_size: int = 256         # maximum context length (sequence length)
    n_layer: int = 6              # number of transformer blocks
    n_head: int = 8               # number of attention heads
    n_embd: int = 512             # embedding dimension
    dropout: float = 0.1          # dropout rate

    @classmethod
    def small(cls):
        """~10M parameters — trainable on a laptop."""
        return cls()

    @classmethod
    def medium(cls):
        """~85M parameters — needs a GPU with 8GB+ VRAM."""
        return cls(
            n_layer=12,
            n_head=12,
            n_embd=768,
            block_size=512,
        )


@dataclass
class TrainConfig:
    batch_size: int = 64
    learning_rate: float = 3e-4
    max_iters: int = 5000
    eval_interval: int = 500      # how often to evaluate on val set
    eval_iters: int = 200         # how many batches to average for eval loss
    warmup_iters: int = 100       # linear warmup steps
    min_lr: float = 1e-5          # minimum learning rate after decay
    weight_decay: float = 0.1
    grad_clip: float = 1.0        # max gradient norm
    checkpoint_dir: str = "checkpoints"
    device: str = "auto"          # "auto", "cpu", "cuda", "mps"
