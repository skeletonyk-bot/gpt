"""
Byte-Pair Encoding (BPE) tokenizer built from scratch.

How BPE works:
  1. Start with a vocabulary of individual bytes (0-255).
  2. Count every adjacent pair of tokens in the training data.
  3. Merge the most frequent pair into a new token.
  4. Repeat until the desired vocabulary size is reached.

This gives a data-driven subword vocabulary — common words become single
tokens, rare words are broken into smaller pieces, and nothing is ever
"unknown" because we fall back to raw bytes.
"""

import json
import os
from typing import Optional


class BPETokenizer:
    """
    A minimal byte-pair encoding tokenizer.

    Attributes
    ----------
    merges : dict[tuple[int, int], int]
        Mapping from (token_a, token_b) -> merged_token_id.
        Built during training, used during encoding.
    vocab : dict[int, bytes]
        Mapping from token_id -> byte string.
        The first 256 entries are single bytes; the rest are merged pairs.
    """

    def __init__(self):
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, text: str, vocab_size: int = 4096, verbose: bool = False):
        """
        Train the tokenizer on *text* until we have *vocab_size* tokens.

        Parameters
        ----------
        text : str
            Raw training text (typically the same corpus used to train the model).
        vocab_size : int
            Target vocabulary size.  Must be > 256 (we start with 256 byte tokens).
        verbose : bool
            If True, print progress every 100 merges.
        """
        assert vocab_size > 256, "vocab_size must be > 256 (we start with 256 byte tokens)"
        num_merges = vocab_size - 256

        # Encode the text as raw bytes — our starting "tokens"
        tokens = list(text.encode("utf-8"))

        for i in range(num_merges):
            # Step 1: count every adjacent pair
            pair_counts = self._count_pairs(tokens)
            if not pair_counts:
                if verbose:
                    print(f"  No more pairs to merge at step {i}")
                break

            # Step 2: find the most frequent pair
            best_pair = max(pair_counts, key=pair_counts.get)

            # Step 3: assign it a new token id and record the merge
            new_id = 256 + i
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            # Step 4: replace every occurrence of the pair in the token list
            tokens = self._merge_pair(tokens, best_pair, new_id)

            if verbose and (i + 1) % 100 == 0:
                print(
                    f"  merge {i + 1}/{num_merges}: {best_pair} -> {new_id}  "
                    f"(freq={pair_counts[best_pair]}, tokens remaining={len(tokens)})"
                )

        if verbose:
            ratio = len(text.encode("utf-8")) / len(tokens)
            print(f"Training complete. Compression ratio: {ratio:.2f}x")

    @staticmethod
    def _count_pairs(tokens: list[int]) -> dict[tuple[int, int], int]:
        """Count adjacent pairs in *tokens*."""
        counts: dict[tuple[int, int], int] = {}
        for a, b in zip(tokens, tokens[1:]):
            counts[(a, b)] = counts.get((a, b), 0) + 1
        return counts

    @staticmethod
    def _merge_pair(
        tokens: list[int], pair: tuple[int, int], new_id: int
    ) -> list[int]:
        """Replace every occurrence of *pair* in *tokens* with *new_id*."""
        merged: list[int] = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
                merged.append(new_id)
                i += 2  # skip both tokens in the pair
            else:
                merged.append(tokens[i])
                i += 1
        return merged

    # ------------------------------------------------------------------
    # Encoding (text -> token ids)
    # ------------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """
        Encode *text* into a list of token ids.

        We start with the raw UTF-8 bytes, then iteratively apply merges
        in the same order they were learned during training (lowest id first).
        """
        tokens = list(text.encode("utf-8"))

        # Apply merges in priority order (the order they were learned).
        # A merge with a lower new_id was learned earlier and has higher priority.
        for pair, new_id in sorted(self.merges.items(), key=lambda x: x[1]):
            tokens = self._merge_pair(tokens, pair, new_id)

        return tokens

    def decode(self, tokens: list[int]) -> str:
        """Decode a list of token ids back to a string."""
        raw = b"".join(self.vocab[t] for t in tokens)
        return raw.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save(self, path: str):
        """Save merges and vocab to a JSON file."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            # JSON keys must be strings, so we serialise tuple keys
            "merges": {f"{a},{b}": new_id for (a, b), new_id in self.merges.items()},
        }
        with open(path, "w") as f:
            json.dump(data, f)

    def load(self, path: str):
        """Load merges from a JSON file and rebuild the vocab."""
        with open(path) as f:
            data = json.load(f)

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

        for pair_str, new_id in data["merges"].items():
            a, b = map(int, pair_str.split(","))
            self.merges[(a, b)] = new_id
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]


# ----------------------------------------------------------------------
# Quick self-test
# ----------------------------------------------------------------------

if __name__ == "__main__":
    tok = BPETokenizer()

    sample = "hello world! hello hello world"
    print(f"Training on: {sample!r}")
    tok.train(sample, vocab_size=280, verbose=True)

    encoded = tok.encode("hello world")
    decoded = tok.decode(encoded)
    print(f"Encoded: {encoded}")
    print(f"Decoded: {decoded!r}")
    assert decoded == "hello world", f"Round-trip failed: {decoded!r}"
    print("Round-trip OK ✓")
