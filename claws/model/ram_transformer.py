"""Block-causal RAM Transformer with per-frame register tokens."""

from typing import Optional

import torch
import torch.nn as nn
from x_transformers import Encoder


class RAMTransformer(nn.Module):
    """
    Causal x-transformers network for next-step Atari RAM prediction.
    Input:  past_k_ram (B, k, ram_size) with values in [0, 255]
            past_k_action (B, k) with discrete action ids when num_actions > 0
    Output: logits (B, ram_size, 256), or (B, k, ram_size, 256) when
            predict_all_positions=True.

    Each frame contains RAM tokens followed by learned register tokens. Both
    kinds of token can attend to their own frame and earlier frames only.
    Registers share their learned initialization across frames, but their
    hidden states evolve separately; only RAM tokens reach the prediction head.

    Defaults use pre-norm RMSNorm (the Pre-LN placement), a final RMSNorm,
    SwiGLU feed-forwards, and QK normalization with learned dimension scales.
    """

    def __init__(
        self,
        k: int,
        ram_size: int = 128,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        dropout: float = 0.0,
        ffn_mult: int = 4,
        num_actions: int = 0,
        predict_all_positions: bool = False,
        norm_first: bool = True,
        *,
        num_register_tokens: int = 4,
        use_rmsnorm: bool = True,
        use_swiglu: bool = True,
        qk_norm: bool = True,
        attn_flash: bool = True,
    ) -> None:
        super().__init__()
        if k <= 0:
            raise ValueError("k must be positive")
        if ram_size <= 0:
            raise ValueError("ram_size must be positive")
        if num_actions < 0:
            raise ValueError("num_actions must be >= 0")
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads:
            raise ValueError("d_model and n_heads must be positive, with d_model divisible by n_heads")
        if n_layers <= 0 or ffn_mult <= 0:
            raise ValueError("n_layers and ffn_mult must be positive")
        if num_register_tokens < 0:
            raise ValueError("num_register_tokens must be >= 0")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if qk_norm and d_model // n_heads <= 2:
            raise ValueError("qk_norm requires an attention head dimension greater than 2")
        self.k = int(k)
        self.ram_size = int(ram_size)
        self.num_actions = int(num_actions)
        self.predict_all_positions = bool(predict_all_positions)
        self.norm_first = bool(norm_first)
        self.num_register_tokens = int(num_register_tokens)
        self.tokens_per_frame = self.ram_size + self.num_register_tokens

        self.value_embed = nn.Embedding(256, d_model)
        self.time_embed = nn.Embedding(self.k, d_model)
        self.index_embed = nn.Embedding(self.ram_size, d_model)
        self.action_embed = nn.Embedding(self.num_actions, d_model) if self.num_actions > 0 else None
        if self.num_register_tokens:
            self.register_tokens = nn.Parameter(torch.empty(self.num_register_tokens, d_model))
            nn.init.normal_(self.register_tokens, std=0.02)
        else:
            self.register_parameter("register_tokens", None)
        self.dropout = nn.Dropout(dropout)

        # Encoder avoids a token-triangular mask: bytes within a frame must
        # attend bidirectionally. Our explicit mask imposes time causality.
        self.encoder = Encoder(
            dim=d_model,
            depth=n_layers,
            heads=n_heads,
            attn_dim_head=d_model // n_heads,
            pre_norm=self.norm_first,
            pre_norm_has_final_norm=True,
            use_rmsnorm=use_rmsnorm,
            ff_mult=ffn_mult,
            ff_glu=use_swiglu,
            ff_swish=use_swiglu,
            ff_dropout=dropout,
            attn_dropout=dropout,
            attn_qk_norm=qk_norm,
            attn_qk_norm_dim_scale=qk_norm,
            attn_flash=attn_flash,
            verbose=False,
        )
        self.out_proj = nn.Linear(d_model, 256)

        for embedding in (self.value_embed, self.time_embed, self.index_embed, self.action_embed):
            if embedding is not None:
                nn.init.normal_(embedding.weight, std=0.02)

        self.register_buffer("time_ids", torch.arange(self.k), persistent=False)
        self.register_buffer("index_ids", torch.arange(self.ram_size), persistent=False)
        self.register_buffer(
            "causal_mask",
            self._build_block_causal_mask(self.k, self.ram_size, self.num_register_tokens),
            persistent=False,
        )

    @staticmethod
    def _build_block_causal_mask(
        k: int, ram_size: int, num_register_tokens: int = 0
    ) -> torch.Tensor:
        """x-transformers boolean mask: True means the query may read the key."""
        time_ids = torch.arange(k).repeat_interleave(ram_size + num_register_tokens)
        return time_ids.unsqueeze(0) <= time_ids.unsqueeze(1)

    def forward_features(
        self,
        past_k_ram: torch.Tensor,
        past_k_action: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return normalized RAM features (B, k, ram_size, d_model)."""
        if past_k_ram.dim() != 3:
            raise ValueError("past_k_ram must have shape (B, k, ram_size)")
        if past_k_ram.size(1) != self.k:
            raise ValueError(f"past_k_ram k dim mismatch: expected {self.k}, got {past_k_ram.size(1)}")
        if past_k_ram.size(2) != self.ram_size:
            raise ValueError(f"past_k_ram ram_size mismatch: expected {self.ram_size}, got {past_k_ram.size(2)}")

        B = past_k_ram.size(0)
        x = self.value_embed(past_k_ram.long())
        x = x + self.index_embed(self.index_ids)[None, None]
        if self.register_tokens is not None:
            registers = self.register_tokens[None, None].expand(B, self.k, -1, -1)
            x = torch.cat((x, registers), dim=2)

        # Time and action condition RAM and registers in the same frame.
        x = x + self.time_embed(self.time_ids)[None, :, None]
        if self.action_embed is not None:
            if past_k_action is None:
                raise ValueError("past_k_action is required when num_actions > 0")
            if past_k_action.dim() != 2:
                raise ValueError("past_k_action must have shape (B, k)")
            if past_k_action.size(0) != B or past_k_action.size(1) != self.k:
                raise ValueError(
                    f"past_k_action shape mismatch: expected ({B}, {self.k}), got {tuple(past_k_action.shape)}"
                )
            action_ids = past_k_action.long()
            if action_ids.is_cuda and action_ids.numel():
                torch._assert_async(((action_ids >= 0) & (action_ids < self.num_actions)).all(),
                                    'action IDs out of range')
            elif action_ids.numel() and (action_ids.min().item() < 0 or action_ids.max().item() >= self.num_actions):
                raise ValueError(
                    f"past_k_action values must be in [0, {self.num_actions - 1}] "
                    f"but got min={int(action_ids.min().item())}, max={int(action_ids.max().item())}"
                )
            x = x + self.action_embed(action_ids).unsqueeze(2)
        x = self.dropout(x.flatten(1, 2))
        x = self.encoder(x, attn_mask=self.causal_mask)
        x = x.reshape(B, self.k, self.tokens_per_frame, self.value_embed.embedding_dim)
        return x[:, :, :self.ram_size]

    def forward(self, past_k_ram: torch.Tensor, past_k_action: Optional[torch.Tensor] = None) -> torch.Tensor:
        features = self.forward_features(past_k_ram, past_k_action)
        if not self.predict_all_positions:
            features = features[:, -1]
        return self.out_proj(features)
