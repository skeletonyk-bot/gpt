"""
Data pipeline: download TinyShakespeare, tokenize, and serve batches.

TinyShakespeare is a ~1MB file containing all of Shakespeare's works
concatenated. It's the classic "hello world" dataset for character/token-level
language modelling.

Pipeline:
  1. Download the raw text (cached in data/).
  2. Train a BPE tokenizer on it (or load a saved one).
  3. Encode the full text into token ids.
  4. Split into train (90%) and val (10%).
  5. Serve random (x, y) chunks of length block_size via get_batch().
"""

import os
import urllib.request

import torch

from tokenizer import BPETokenizer
from config import ModelConfig

DATA_DIR = "data"
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_FILE = os.path.join(DATA_DIR, "input.txt")
TOKENIZER_FILE = os.path.join(DATA_DIR, "tokenizer.json")


def download_data() -> str:
    """Download TinyShakespeare if not already cached. Return the text."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(DATA_FILE):
        print(f"Downloading TinyShakespeare to {DATA_FILE}...")
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
    with open(DATA_FILE, "r") as f:
        return f.read()


def get_tokenizer(text: str, vocab_size: int) -> BPETokenizer:
    """Train a BPE tokenizer (or load a cached one)."""
    tok = BPETokenizer()
    if os.path.exists(TOKENIZER_FILE):
        print(f"Loading tokenizer from {TOKENIZER_FILE}")
        tok.load(TOKENIZER_FILE)
    else:
        print(f"Training BPE tokenizer (vocab_size={vocab_size})...")
        tok.train(text, vocab_size=vocab_size, verbose=True)
        tok.save(TOKENIZER_FILE)
        print(f"Tokenizer saved to {TOKENIZER_FILE}")
    return tok


class TextDataset:
    """
    Holds the tokenised train/val splits and serves random batches.

    Each batch is a pair (x, y) where:
      - x has shape (batch_size, block_size) — the input context
      - y has shape (batch_size, block_size) — the targets (x shifted right by 1)

    For example, if block_size=4 and a chunk of tokens is [10, 20, 30, 40, 50]:
      x = [10, 20, 30, 40]
      y = [20, 30, 40, 50]

    The model learns to predict y[i] given x[0..i] at every position.
    """

    def __init__(self, config: ModelConfig):
        text = download_data()
        self.tokenizer = get_tokenizer(text, config.vocab_size)

        # Encode the full text
        tokens = self.tokenizer.encode(text)
        data = torch.tensor(tokens, dtype=torch.long)
        print(f"Dataset: {len(text)} chars -> {len(data)} tokens")

        # 90/10 train/val split
        split = int(0.9 * len(data))
        self.train_data = data[:split]
        self.val_data = data[split:]
        self.block_size = config.block_size

        print(f"Train tokens: {len(self.train_data):,}")
        print(f"Val tokens:   {len(self.val_data):,}")

    def get_batch(
        self, split: str, batch_size: int, device: str = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get a random batch of (input, target) pairs.

        Parameters
        ----------
        split : "train" or "val"
        batch_size : number of sequences in the batch
        device : target device ("cpu", "cuda", "mps")
        """
        data = self.train_data if split == "train" else self.val_data

        # Pick random starting positions
        ix = torch.randint(len(data) - self.block_size, (batch_size,))

        # Stack into batches
        x = torch.stack([data[i : i + self.block_size] for i in ix])
        y = torch.stack([data[i + 1 : i + 1 + self.block_size] for i in ix])

        return x.to(device), y.to(device)


# ----------------------------------------------------------------------
# Quick test
# ----------------------------------------------------------------------

if __name__ == "__main__":
    from config import ModelConfig

    config = ModelConfig.small()
    dataset = TextDataset(config)

    x, y = dataset.get_batch("train", batch_size=4)
    print(f"\nBatch shapes: x={x.shape}, y={y.shape}")
    print(f"First sequence (x): {x[0][:10].tolist()}...")
    print(f"First sequence (y): {y[0][:10].tolist()}...")

    # Decode a sample
    decoded = dataset.tokenizer.decode(x[0].tolist())
    print(f"Decoded: {decoded[:80]!r}...")
