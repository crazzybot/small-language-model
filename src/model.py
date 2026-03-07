"""
GPT-style decoder-only transformer language model.

Architecture:
  - Learned token + positional embeddings
  - Pre-norm transformer blocks (LayerNorm before each sub-layer)
  - Causal (masked) multi-head self-attention
  - GELU feed-forward network
  - Weight tying between input embedding and output projection
"""

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    vocab_size: int = 8000
    max_seq_len: int = 512
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 1024
    dropout: float = 0.1

    # ---------- named presets ----------

    @classmethod
    def small(cls, vocab_size: int = 8000) -> "ModelConfig":
        """~5 M parameters. Trains quickly on CPU."""
        return cls(
            vocab_size=vocab_size,
            max_seq_len=512,
            d_model=256,
            n_heads=4,
            n_layers=4,
            d_ff=1024,
            dropout=0.1,
        )

    @classmethod
    def medium(cls, vocab_size: int = 8000) -> "ModelConfig":
        """~25 M parameters. Needs a modest GPU or patient CPU training."""
        return cls(
            vocab_size=vocab_size,
            max_seq_len=1024,
            d_model=512,
            n_heads=8,
            n_layers=6,
            d_ff=2048,
            dropout=0.1,
        )

    @classmethod
    def large(cls, vocab_size: int = 8000) -> "ModelConfig":
        """~85 M parameters. Recommended for GPU."""
        return cls(
            vocab_size=vocab_size,
            max_seq_len=1024,
            d_model=768,
            n_heads=12,
            n_layers=8,
            d_ff=3072,
            dropout=0.1,
        )


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal (future-masking) mask."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.d_model % config.n_heads == 0, (
            f"d_model ({config.d_model}) must be divisible by n_heads ({config.n_heads})"
        )
        self.n_heads = config.n_heads
        self.d_head = config.d_model // config.n_heads
        self.d_model = config.d_model

        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.attn_drop = nn.Dropout(config.dropout)
        self.resid_drop = nn.Dropout(config.dropout)

        # Static causal mask (upper triangle is -inf)
        mask = torch.tril(
            torch.ones(config.max_seq_len, config.max_seq_len, dtype=torch.bool)
        )
        self.register_buffer("causal_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        qkv = self.qkv(x)  # (B, T, 3*C)
        q, k, v = qkv.split(self.d_model, dim=-1)

        # Reshape to (B, n_heads, T, d_head)
        def split_heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        # Scaled dot-product attention
        scale = math.sqrt(self.d_head)
        attn = (q @ k.transpose(-2, -1)) / scale  # (B, n_heads, T, T)

        # Apply causal mask
        attn = attn.masked_fill(
            ~self.causal_mask[:T, :T].unsqueeze(0).unsqueeze(0), float("-inf")
        )
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.out_proj(out))


class FeedForward(nn.Module):
    """Position-wise two-layer MLP with GELU activation."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, config.d_ff)
        self.fc2 = nn.Linear(config.d_ff, config.d_model)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: LayerNorm → sub-layer → residual."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.ff = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------


class GPTLanguageModel(nn.Module):
    """
    Compact GPT-style language model.

    Input:  integer token ids  (B, T)
    Output: logits             (B, T, vocab_size)  and optional cross-entropy loss
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.emb_drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.norm_final = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share embedding and output projection weights
        self.lm_head.weight = self.token_emb.weight

        self._init_weights()

    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    # ------------------------------------------------------------------

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            idx:     Token ids (B, T).
            targets: Shifted targets for LM loss (B, T). Positions with -1 are ignored.

        Returns:
            logits: (B, T, vocab_size)
            loss:   Scalar cross-entropy loss if *targets* is given, else None.
        """
        B, T = idx.shape
        if T > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {T} exceeds max_seq_len {self.config.max_seq_len}"
            )

        positions = torch.arange(T, device=idx.device).unsqueeze(0)  # (1, T)
        x = self.emb_drop(self.token_emb(idx) + self.pos_emb(positions))

        for block in self.blocks:
            x = block(x)

        x = self.norm_final(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
                ignore_index=-1,
            )

        return logits, loss

    # ------------------------------------------------------------------

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_summary(self) -> str:
        total = self.num_parameters
        trainable = self.num_trainable_parameters
        return (
            f"Parameters: {total:,} total, {trainable:,} trainable "
            f"({trainable / 1e6:.2f} M)"
        )
