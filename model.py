"""
GPT model — a decoder-only transformer built from scratch in PyTorch.

Architecture (from bottom to top):
  1. Token embedding  +  Positional embedding
  2. N x Transformer blocks, each containing:
       a. LayerNorm -> Multi-Head Causal Self-Attention -> Residual
       b. LayerNorm -> Feed-Forward Network (MLP)       -> Residual
  3. Final LayerNorm -> Linear projection to vocab logits

This follows the GPT-2 "pre-norm" layout (LayerNorm before attention/MLP
rather than after), which is more stable to train.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


# ----------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """
    Multi-head causal (masked) self-attention.

    "Causal" means each token can only attend to itself and earlier tokens —
    this is what makes the model autoregressive (it can't peek at the future).

    How it works:
      1. Project input into Q, K, V (query, key, value) for each head.
      2. Compute attention scores: softmax(Q @ K^T / sqrt(d_k))
      3. Mask out future positions (set to -inf before softmax).
      4. Weighted sum of V using the attention scores.
      5. Concatenate heads and project back.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, (
            f"n_embd ({config.n_embd}) must be divisible by n_head ({config.n_head})"
        )

        # Single linear layer that produces Q, K, V for all heads at once
        # (more efficient than three separate layers)
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)

        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        # Causal mask: lower-triangular matrix of ones.
        # Registered as a buffer (not a parameter) so it moves to the right
        # device automatically and isn't updated by the optimiser.
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size))
            .view(1, 1, config.block_size, config.block_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()  # batch, sequence length, embedding dim

        # 1. Compute Q, K, V for all heads in one matmul
        qkv = self.c_attn(x)  # (B, T, 3*C)
        q, k, v = qkv.split(self.n_embd, dim=2)

        # 2. Reshape into (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # 3. Scaled dot-product attention
        #    att = softmax(Q @ K^T / sqrt(d_k))
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))

        # 4. Apply causal mask — set future positions to -inf
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        # 5. Weighted sum of values
        y = att @ v  # (B, n_head, T, head_dim)

        # 6. Concatenate heads and project
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))

        return y


class MLP(nn.Module):
    """
    Feed-forward network (applied independently to each position).

    Two linear layers with a GELU activation in between.
    The inner dimension is 4x the embedding dimension (standard GPT choice).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.c_fc(x))
        x = self.dropout(self.c_proj(x))
        return x


class TransformerBlock(nn.Module):
    """
    One transformer block = attention + MLP, both with residual connections.

    Pre-norm layout (GPT-2 style):
        x = x + Attention(LayerNorm(x))
        x = x + MLP(LayerNorm(x))

    The residual connections let gradients flow directly through the network,
    making deep models trainable.  Pre-norm (LayerNorm *before* the sublayer)
    is more stable than post-norm.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


# ----------------------------------------------------------------------
# Full GPT model
# ----------------------------------------------------------------------

class GPT(nn.Module):
    """
    The full GPT language model.

    Forward pass:
        token ids  ->  token embeddings + position embeddings
                   ->  N transformer blocks
                   ->  layer norm
                   ->  linear projection to vocab logits

    The model predicts the next token at every position simultaneously
    during training (teacher forcing).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            # Token embedding: maps each token id to a vector
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            # Position embedding: maps each position (0..block_size-1) to a vector
            wpe=nn.Embedding(config.block_size, config.n_embd),
            # Dropout after embeddings
            drop=nn.Dropout(config.dropout),
            # The transformer blocks
            h=nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)]),
            # Final layer norm
            ln_f=nn.LayerNorm(config.n_embd),
        ))

        # Language model head: project from embedding space to vocabulary
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: share weights between token embedding and lm_head.
        # This is a widely-used trick that:
        #   - Reduces parameter count
        #   - Improves generalisation (tokens with similar embeddings get similar logits)
        self.transformer.wte.weight = self.lm_head.weight

        # Initialize weights
        self.apply(self._init_weights)

        # Report parameter count
        n_params = sum(p.numel() for p in self.parameters())
        print(f"GPT model initialized: {n_params / 1e6:.2f}M parameters")

    def _init_weights(self, module):
        """
        Initialize weights following GPT-2:
          - Linear/Embedding layers: normal(0, 0.02)
          - Biases: zero
          - LayerNorm: weight=1, bias=0
        """
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self, idx: torch.Tensor, targets=None,
    ):
        """
        Parameters
        ----------
        idx : (B, T) tensor of token ids
        targets : (B, T) tensor of target token ids (optional)

        Returns
        -------
        logits : (B, T, vocab_size)
        loss : scalar tensor (only if targets provided)
        """
        B, T = idx.size()
        assert T <= self.config.block_size, (
            f"Sequence length {T} exceeds block_size {self.config.block_size}"
        )

        # Create position indices: [0, 1, 2, ..., T-1]
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)

        # Forward through the model
        tok_emb = self.transformer.wte(idx)      # (B, T, n_embd)
        pos_emb = self.transformer.wpe(pos)       # (T, n_embd) — broadcast over batch
        x = self.transformer.drop(tok_emb + pos_emb)

        for block in self.transformer.h:
            x = block(x)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # Compute loss if targets are provided
        loss = None
        if targets is not None:
            # Cross-entropy expects (N, C) and (N,) — flatten the batch and seq dims
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k=None,
    ) -> torch.Tensor:
        """
        Autoregressive generation: given a context *idx*, predict the next token
        one at a time, appending each prediction to the context.

        Parameters
        ----------
        idx : (B, T) starting token ids
        max_new_tokens : how many tokens to generate
        temperature : >1 = more random, <1 = more deterministic
        top_k : if set, only sample from the top-k most likely tokens
        """
        for _ in range(max_new_tokens):
            # Crop context to block_size if it's grown too long
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]

            # Forward pass
            logits, _ = self(idx_cond)

            # Take logits at the last position and scale by temperature
            logits = logits[:, -1, :] / temperature

            # Optional top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Sample from the distribution
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

            # Append to the running sequence
            idx = torch.cat([idx, idx_next], dim=1)

        return idx


# ----------------------------------------------------------------------
# Quick sanity check
# ----------------------------------------------------------------------

if __name__ == "__main__":
    config = ModelConfig.small()
    model = GPT(config)

    # Fake input: batch of 2, sequence length 16
    x = torch.randint(0, config.vocab_size, (2, 16))
    logits, loss = model(x, targets=x)
    print(f"Logits shape: {logits.shape}")  # (2, 16, vocab_size)

    # Test generation
    prompt = torch.zeros((1, 1), dtype=torch.long)
    generated = model.generate(prompt, max_new_tokens=20)
    print(f"Generated shape: {generated.shape}")  # (1, 21)
    print("Sanity check passed ✓")
