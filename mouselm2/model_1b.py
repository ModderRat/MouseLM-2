"""MouseLM-2 1.1B parameter architecture."""

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class Model1BConfig:
    vocab_size: int = 8192
    hidden_size: int = 2048
    num_layers: int = 24
    num_heads: int = 16
    num_kv_heads: int = 4
    intermediate_size: int = 5632
    max_seq_len: int = 1024
    dropout: float = 0.0
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    gradient_checkpointing: bool = True


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = x * torch.rsqrt(variance + self.eps).to(x.dtype)
        return normalized * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, theta):
        super().__init__()
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, q, k):
        seq_len = q.shape[-2]
        positions = torch.arange(
            seq_len, device=q.device, dtype=self.inv_freq.dtype
        )
        frequencies = torch.outer(positions, self.inv_freq)
        angles = torch.cat((frequencies, frequencies), dim=-1)
        cos = angles.cos().to(q.dtype)[None, None, :, :]
        sin = angles.sin().to(q.dtype)[None, None, :, :]

        def rotate_half(x):
            first, second = x.chunk(2, dim=-1)
            return torch.cat((-second, first), dim=-1)

        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        return q, k


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.hidden_size
        self.head_dim = dim // config.num_heads
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.groups = self.num_heads // self.num_kv_heads
        kv_dim = self.num_kv_heads * self.head_dim

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

        self.rope = RotaryEmbedding(self.head_dim, config.rope_theta)
        self.dropout = config.dropout

    def forward(self, x):
        batch, seq_len, _ = x.shape

        q = self.q_proj(x).view(
            batch, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)

        k = self.k_proj(x).view(
            batch, seq_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        v = self.v_proj(x).view(
            batch, seq_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        q, k = self.rope(q, k)

        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)

        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )

        output = output.transpose(1, 2).contiguous().view(
            batch, seq_len, self.num_heads * self.head_dim
        )
        return self.o_proj(output)


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.hidden_size
        hidden = config.intermediate_size

        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down_proj(
            F.silu(self.gate_proj(x)) * self.up_proj(x)
        )


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.attention = Attention(config)
        self.mlp_norm = RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.mlp = SwiGLU(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = x + self.dropout(self.attention(self.attention_norm(x)))
        x = x + self.dropout(self.mlp(self.mlp_norm(x)))
        return x


class MouseLM1B(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or Model1BConfig()

        if self.config.hidden_size % self.config.num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        if self.config.num_heads % self.config.num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if (self.config.hidden_size // self.config.num_heads) % 2:
            raise ValueError("attention head dimension must be even")

        self.token_embedding = nn.Embedding(
            self.config.vocab_size, self.config.hidden_size
        )
        self.blocks = nn.ModuleList([
            TransformerBlock(self.config)
            for _ in range(self.config.num_layers)
        ])
        self.final_norm = RMSNorm(
            self.config.hidden_size, self.config.rms_norm_eps
        )

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, labels=None):
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("Input exceeds configured context length")

        x = self.token_embedding(input_ids)

        for block in self.blocks:
            if (
                self.training
                and self.config.gradient_checkpointing
                and x.requires_grad
            ):
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        x = self.final_norm(x)

        # Tied output projection: no separate 16.8M-parameter LM head.
        logits = F.linear(x, self.token_embedding.weight)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
            )

        return {"logits": logits, "loss": loss}

    def save_config(self, path):
        import json
        from pathlib import Path

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps(asdict(self.config), indent=2) + "\n"
        )


def count_parameters(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
