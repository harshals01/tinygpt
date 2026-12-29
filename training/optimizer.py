"""Optimizer builders and learning-rate schedules for TinyGPT."""

import math
from typing import Tuple

import torch
import torch.nn as nn


def build_optimizer(
    model: nn.Module,
    optimizer_name: str = "adamw",
    learning_rate: float = 3e-4,
    weight_decay: float = 0.1,
    betas: Tuple[float, float] = (0.9, 0.95),
) -> torch.optim.Optimizer:
    """Create an optimizer with standard weight-decay parameter grouping."""
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    name = optimizer_name.lower()
    if name == "adamw":
        fused = torch.cuda.is_available()
        try:
            return torch.optim.AdamW(param_groups, lr=learning_rate, betas=betas, fused=fused)
        except TypeError:
            return torch.optim.AdamW(param_groups, lr=learning_rate, betas=betas)

    raise ValueError(
        f"Optimizer '{optimizer_name}' is not enabled yet. "
        "Phase 2 supports 'adamw'; 'muon' will be added in Phase 3."
    )


def get_lr(
    step: int,
    max_steps: int,
    warmup_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Linear warmup followed by cosine decay to min_lr."""
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)
