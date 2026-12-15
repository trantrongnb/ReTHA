"""TAMT's source VideoMAE encoder, without TAA or its temporal/moment head.

Parameter names and operations follow TAMT/network/VideoMAE.py. The source
attention/MLP/LayerNorm and mean-pool readout are preserved; new LoRA branches
are explicit in fused QKV computation. No timm model factory or network fetch.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .lora_qkv import LoRAQKV


@dataclass
class EncoderConfig:
    image_size: int = 112
    frames: int = 16
    patch_size: int = 16
    tubelet_size: int = 2
    dim: int = 384
    depth: int = 12
    heads: int = 6
    drop_path: float = 0.1
    lora_rank: int = 16
    lora_alpha: float = 8.0
    lora_dropout: float = 0.25
    use_lora: bool = True
    grad_checkpointing: bool = False


def sinusoid(positions, dim):
    # Identical float64 construction then float32 conversion to source TAMT.
    table = np.array([[p / np.power(10000, 2 * (j // 2) / dim)
                       for j in range(dim)] for p in range(positions)])
    table[:, 0::2] = np.sin(table[:, 0::2])
    table[:, 1::2] = np.cos(table[:, 1::2])
    return torch.tensor(table, dtype=torch.float32).unsqueeze(0)


class DropPath(nn.Module):
    def __init__(self, probability):
        super().__init__()
        self.probability = probability

    def forward(self, x):
        if not self.training or not self.probability:
            return x
        keep = 1 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = (keep + torch.rand(shape, dtype=x.dtype, device=x.device)).floor_()
        return x / keep * mask


class PatchEmbed(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.proj = nn.Conv3d(3, cfg.dim,
                             (cfg.tubelet_size, cfg.patch_size, cfg.patch_size),
                             stride=(cfg.tubelet_size, cfg.patch_size, cfg.patch_size))

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_heads = cfg.heads
        self.scale = (cfg.dim // cfg.heads) ** -0.5
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(cfg.dim))
        self.v_bias = nn.Parameter(torch.zeros(cfg.dim))
        self.proj = nn.Linear(cfg.dim, cfg.dim)
        self.lora = (LoRAQKV(cfg.dim, cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout)
                     if cfg.use_lora else None)

    def forward(self, x):
        b, n, d = x.shape
        bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
        qkv = F.linear(x, self.qkv.weight, bias)
        if self.lora is not None:
            qkv = qkv + self.lora(x)
        q, k, v = qkv.reshape(b, n, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        # Preserve source attention algebra, including its precision behavior.
        attn = ((q * self.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(b, n, d))


class Mlp(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, cfg, probability):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.dim, eps=1e-6)
        self.attn = Attention(cfg)
        self.norm2 = nn.LayerNorm(cfg.dim, eps=1e-6)
        self.mlp = Mlp(cfg.dim)
        self.drop_path = DropPath(probability)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class VideoMAE(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or EncoderConfig()
        cfg = self.cfg
        if any(getattr(cfg, key) < 1 for key in (
                "dim", "heads", "frames", "tubelet_size", "image_size", "patch_size", "depth")):
            raise ValueError("Encoder dimensions must be positive")
        if not 0 <= cfg.drop_path < 1 or not 0 <= cfg.lora_dropout < 1:
            raise ValueError("Drop probabilities must be in [0,1)")
        if (cfg.dim % cfg.heads or cfg.frames % cfg.tubelet_size
                or cfg.image_size % cfg.patch_size):
            raise ValueError("Invalid head dimension or token grid")
        self.grid = (cfg.frames // cfg.tubelet_size,
                     cfg.image_size // cfg.patch_size, cfg.image_size // cfg.patch_size)
        self.patch_embed = PatchEmbed(cfg)
        self.register_buffer("pos_embed", sinusoid(int(np.prod(self.grid)), cfg.dim),
                             persistent=False)
        probabilities = torch.linspace(0, cfg.drop_path, cfg.depth).tolist()
        self.blocks = nn.ModuleList([Block(cfg, p) for p in probabilities])
        self.fc_norm = nn.LayerNorm(cfg.dim, eps=1e-6)
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(".lora." in name)

    def forward_tokens(self, video, hook=None):
        expected = (3, self.cfg.frames, self.cfg.image_size, self.cfg.image_size)
        if tuple(video.shape[1:]) != expected:
            raise ValueError(f"Expected [B,{expected}], got {tuple(video.shape)}")
        x = self.patch_embed(video)
        x = x + self.pos_embed.to(dtype=x.dtype)
        for index, block in enumerate(self.blocks):
            if hook is not None:
                x = hook(index, x, self.grid)
            # Hook/bank mutation is outside recomputation.
            if self.cfg.grad_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return x

    def forward(self, video, hook=None):
        return self.fc_norm(self.forward_tokens(video, hook).mean(1))
