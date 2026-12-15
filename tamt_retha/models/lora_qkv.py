"""Separate Q/K/V low-rank residuals; never merge into pretrained weights."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class LoRABranch(nn.Module):
    def __init__(self, dim, rank=16, alpha=8.0, dropout=0.25):
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        self.lora_A = nn.Parameter(torch.empty(rank, dim))
        self.lora_B = nn.Parameter(torch.zeros(dim, rank))
        nn.init.uniform_(self.lora_A, -1 / math.sqrt(dim), 1 / math.sqrt(dim))
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling


class LoRAQKV(nn.Module):
    def __init__(self, dim, rank=16, alpha=8.0, dropout=0.25):
        super().__init__()
        self.branches = nn.ModuleList(
            [LoRABranch(dim, rank, alpha, dropout) for _ in range(3)]
        )

    def forward(self, x):
        return torch.cat([branch(x) for branch in self.branches], dim=-1)
