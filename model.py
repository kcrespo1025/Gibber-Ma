"""Gibber Ma model: a modern decoder-only transformer for the alien glyphs.

Compared with a plain nanoGPT-style model this uses:
  * RMSNorm instead of LayerNorm
  * rotary position embeddings (RoPE)
  * SwiGLU feed-forward blocks
  * grouped-query attention (GQA)
  * PyTorch scaled_dot_product_attention when available
  * a real KV cache for linear-time generation

No pretrained weights, tokenizers or model APIs are involved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    block_size: int = 512
    vocab_size: int = 1024
    n_layer: int = 6
    n_head: int = 4
    n_kv_head: int = 2
    n_embd: int = 256
    dropout: float = 0.0
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    def __post_init__(self):
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")
        if (self.n_embd // self.n_head) % 2 != 0:
            raise ValueError("RoPE requires an even attention head size")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def _rope_cache(block_size: int, head_dim: int, theta: float, device, dtype):
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    positions = torch.arange(block_size, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    # Always keep the cache in fp32; _apply_rope casts x to fp32 for the
    # rotation and back, so the dtype argument is ignored here.
    return freqs.cos(), freqs.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, offset: int) -> torch.Tensor:
    """x: (B, H, T, D).  cos/sin: (block, D/2) in fp32."""
    t = x.size(-2)
    c = cos[offset:offset + t].unsqueeze(0).unsqueeze(0)
    s = sin[offset:offset + t].unsqueeze(0).unsqueeze(0)
    orig_dtype = x.dtype
    x = x.float()          # rotation math in fp32 regardless of training dtype
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    return torch.stack((y1, y2), dim=-1).flatten(-2).to(orig_dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.kv_dim = self.head_dim * config.n_kv_head
        self.dropout = config.dropout
        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.k_proj = nn.Linear(config.n_embd, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(config.n_embd, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, cos, sin, past_kv=None, use_cache=False):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        # Rotate the new tokens at their true absolute positions.  Cached
        # keys were already rotated when they were produced, so they are
        # never touched again.
        offset = 0 if past_kv is None else past_kv[0].size(-2)
        q = _apply_rope(q, cos, sin, offset)
        k = _apply_rope(k, cos, sin, offset)

        # Full cache (compact kv heads) to hand to the next call.
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=-2)
            v = torch.cat((past_v, v), dim=-2)
        present = (k, v)

        # Grouped-query attention: repeat K/V heads to match Q heads.
        if self.n_kv_head != self.n_head:
            repeat = self.n_head // self.n_kv_head
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)

        is_causal = past_kv is None and T > 1
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, self.n_embd)
        return self.resid_dropout(self.o_proj(y)), present


class SwiGLU(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        hidden = int(8 * config.n_embd / 3)
        hidden = 64 * ((hidden + 63) // 64)
        self.w1 = nn.Linear(config.n_embd, hidden, bias=False)
        self.w3 = nn.Linear(config.n_embd, hidden, bias=False)
        self.w2 = nn.Linear(hidden, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.norm1 = RMSNorm(config.n_embd, config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.n_embd, config.norm_eps)
        self.mlp = SwiGLU(config)

    def forward(self, x, cos, sin, past_kv=None, use_cache=False):
        attn_out, present = self.attn(self.norm1(x), cos, sin, past_kv, use_cache)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, present


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.norm_f = RMSNorm(config.n_embd, config.norm_eps)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight
        self.register_buffer(
            "rope_cos", torch.empty(config.block_size, config.n_embd // config.n_head // 2),
            persistent=False,
        )
        self.register_buffer(
            "rope_sin", torch.empty(config.block_size, config.n_embd // config.n_head // 2),
            persistent=False,
        )
        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("w2.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))
        self._refresh_rope(self.rope_cos.device, self.rope_cos.dtype)

    def _refresh_rope(self, device, dtype):
        cos, sin = _rope_cache(self.config.block_size, self.config.n_embd // self.config.n_head,
                               self.config.rope_theta, device, torch.float32)
        self.rope_cos = cos
        self.rope_sin = sin

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, idx, targets=None, past=None, use_cache=False):
        B, T = idx.shape
        offset = 0 if past is None else past[0][0].size(-2)
        if offset + T > self.config.block_size:
            raise ValueError(f"sequence length {offset + T} exceeds block size {self.config.block_size}")
        x = self.drop(self.wte(idx))
        presents = [] if use_cache else None
        for layer, block in enumerate(self.blocks):
            layer_past = None if past is None else past[layer]
            x, present = block(x, self.rope_cos, self.rope_sin, layer_past, use_cache)
            if use_cache:
                presents.append(present)
        logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss, presents

    @torch.no_grad()
    def iter_generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 40,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        stop_ids: Iterable[int] | None = None,
        use_cache: bool = True,
    ):
        """Yield generated token ids one at a time (used by the web UI)."""
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        if idx.size(0) != 1:
            raise ValueError("generate currently supports batch size 1")
        stop = set(stop_ids or [])
        if idx.size(1) >= self.config.block_size:
            idx = idx[:, -(self.config.block_size - 1):]

        past = None
        if use_cache:
            logits, _, past = self(idx, past=None, use_cache=True)
        else:
            logits, _, _ = self(idx, past=None, use_cache=False)
        logits = logits[:, -1, :]

        for _ in range(max_new_tokens):
            if idx.size(1) >= self.config.block_size:
                break
            step_logits = logits[0].float() / temperature
            if repetition_penalty and repetition_penalty != 1.0:
                seen = torch.unique(idx[0])
                values = step_logits[seen]
                step_logits[seen] = torch.where(
                    values > 0, values / repetition_penalty, values * repetition_penalty
                )
            if no_repeat_ngram_size and no_repeat_ngram_size > 0:
                n = no_repeat_ngram_size
                seq = idx[0].tolist()
                if len(seq) >= n:
                    prefix = tuple(seq[-(n - 1):]) if n > 1 else ()
                    for i in range(len(seq) - n + 1):
                        gram = tuple(seq[i:i + n])
                        if gram[:n - 1] == prefix:
                            step_logits[gram[-1]] = float("-inf")
            if top_k is not None and top_k > 0:
                cutoff = torch.topk(step_logits, min(top_k, step_logits.numel())).values[-1]
                step_logits = step_logits.masked_fill(step_logits < cutoff, float("-inf"))
            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(step_logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                cumulative = torch.cumsum(probs, dim=-1)
                keep = cumulative - probs < top_p
                keep[0] = True
                filtered = torch.full_like(step_logits, float("-inf"))
                filtered[sorted_idx[keep]] = step_logits[sorted_idx[keep]]
                step_logits = filtered
            probs = F.softmax(step_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id.view(1, 1)), dim=1)
            token = int(next_id.item())
            yield token
            if token in stop:
                break
            if use_cache:
                logits, _, past = self(next_id.view(1, 1), past=past, use_cache=True)
                logits = logits[:, -1, :]
            else:
                logits, _, _ = self(idx, past=None, use_cache=False)
                logits = logits[:, -1, :]

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 40,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        stop_ids: Iterable[int] | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        if idx.size(1) >= self.config.block_size:
            idx = idx[:, -(self.config.block_size - 1):]
        new_tokens = list(
            self.iter_generate(
                idx,
                max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                stop_ids=stop_ids,
                use_cache=use_cache,
            )
        )
        if not new_tokens:
            return idx
        tail = torch.tensor(new_tokens, dtype=idx.dtype, device=idx.device).view(1, -1)
        return torch.cat((idx, tail), dim=1)


def configure_optimizer(model: GPT, learning_rate: float, weight_decay: float,
                        betas=(0.9, 0.95), fused: bool = False):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay.append(param)
        else:
            no_decay.append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    kwargs = dict(lr=learning_rate, betas=betas)
    if fused:
        kwargs["fused"] = True
    return torch.optim.AdamW(groups, **kwargs)
