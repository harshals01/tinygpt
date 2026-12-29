"""Optimizer builders and learning-rate schedules for TinyGPT."""

import math
from typing import Tuple

import torch
import torch.nn as nn


def _zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate orthogonalization of a 2D gradient via Newton-Schulz iterations."""
    assert g.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = g.bfloat16() if g.is_cuda else g.float()
    if x.size(0) > x.size(1):
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if g.size(0) > g.size(1):
        x = x.T
    return x.to(g.dtype)


class MuonWithAdamW(torch.optim.Optimizer):
    """Hybrid Muon optimizer: Newton-Schulz Muon for 2D hidden weights, AdamW for the rest."""

    def __init__(
        self,
        muon_params,
        adamw_decay_params,
        adamw_nodecay_params,
        lr: float = 2e-2,
        momentum: float = 0.95,
        weight_decay: float = 0.1,
        adamw_lr: float = 3e-4,
        betas: Tuple[float, float] = (0.9, 0.95),
    ) -> None:
        self.muon_opt = torch.optim.SGD(muon_params, lr=lr, momentum=momentum, nesterov=True) if muon_params else None
        self.muon_weight_decay = weight_decay
        adam_groups = [
            {"params": adamw_decay_params, "weight_decay": weight_decay},
            {"params": adamw_nodecay_params, "weight_decay": 0.0},
        ]
        self.adamw_opt = torch.optim.AdamW(adam_groups, lr=adamw_lr, betas=betas)
        self.muon_lr_ratio = adamw_lr / max(1e-12, lr)
        self.param_groups = (self.muon_opt.param_groups if self.muon_opt else []) + self.adamw_opt.param_groups
        self.defaults = {"lr": lr}
        self.state = {}

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        if self.muon_opt is not None:
            for group in self.muon_opt.param_groups:
                lr = group["lr"]
                mu = group["momentum"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.muon_opt.state[p]
                    buf = st.setdefault("momentum_buffer", torch.zeros_like(g))
                    buf.mul_(mu).add_(g)
                    update = g.add(buf, alpha=mu) if group.get("nesterov", True) else buf
                    update = _zeropower_via_newtonschulz5(update)
                    scale = max(1.0, update.size(0) / update.size(1)) ** 0.5
                    # Decoupled weight decay to match AdamW on 2D matrix weights
                    if self.muon_weight_decay > 0:
                        p.mul_(1.0 - lr * self.muon_weight_decay)
                    p.add_(update, alpha=-lr * scale)

        # Keep AdamW learning rate scaled relative to Muon LR
        if self.muon_opt is not None and self.muon_opt.param_groups:
            muon_lr = self.muon_opt.param_groups[0]["lr"]
            for pg in self.adamw_opt.param_groups:
                pg["lr"] = muon_lr * self.muon_lr_ratio
        self.adamw_opt.step()
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon_opt is not None:
            self.muon_opt.zero_grad(set_to_none=set_to_none)
        self.adamw_opt.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {
            "muon": self.muon_opt.state_dict() if self.muon_opt else None,
            "adamw": self.adamw_opt.state_dict(),
        }

    def load_state_dict(self, state_dict):
        if self.muon_opt is not None and state_dict.get("muon") is not None:
            self.muon_opt.load_state_dict(state_dict["muon"])
        self.adamw_opt.load_state_dict(state_dict["adamw"])


def build_optimizer(
    model: nn.Module,
    optimizer_name: str = "adamw",
    learning_rate: float = 3e-4,
    weight_decay: float = 0.1,
    betas: Tuple[float, float] = (0.9, 0.95),
) -> torch.optim.Optimizer:
    """Create AdamW or MuonWithAdamW optimizer with proper parameter grouping."""
    name = optimizer_name.lower()
    if name == "adamw":
        decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
        nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
        param_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        fused = torch.cuda.is_available()
        try:
            return torch.optim.AdamW(param_groups, lr=learning_rate, betas=betas, fused=fused)
        except TypeError:
            return torch.optim.AdamW(param_groups, lr=learning_rate, betas=betas)

    if name == "muon":
        muon_params = []
        adamw_decay_params = []
        adamw_nodecay_params = []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.dim() == 2 and "token_emb" not in n and "pos_emb" not in n and "lm_head" not in n:
                muon_params.append(p)
            elif p.dim() >= 2:
                adamw_decay_params.append(p)
            else:
                adamw_nodecay_params.append(p)
        return MuonWithAdamW(
            muon_params=muon_params,
            adamw_decay_params=adamw_decay_params,
            adamw_nodecay_params=adamw_nodecay_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=betas,
        )

    raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Choose 'adamw' or 'muon'.")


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
