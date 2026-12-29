"""Quantitative evaluation metrics for TinyGPT."""

import math

import numpy as np
import torch

from model.model import TinyGPT


def compute_perplexity(loss: float) -> float:
    """Compute perplexity PPL = exp(L) with overflow protection."""
    return math.exp(min(20.0, loss))


@torch.no_grad()
def evaluate_model(
    model: TinyGPT,
    data: np.memmap,
    batch_size: int = 64,
    eval_iters: int = 100,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Evaluate average cross-entropy loss and perplexity on a token array."""
    model.eval()
    device = torch.device(device)
    context_length = model.config.context_length
    max_start = len(data) - context_length - 1
    losses = []

    for _ in range(eval_iters):
        ix = torch.randint(0, max_start, (batch_size,))
        x = torch.stack([torch.from_numpy(data[i : i + context_length].astype(np.int64)) for i in ix]).to(device)
        y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + context_length].astype(np.int64)) for i in ix]).to(device)
        _, loss = model(x, y)
        losses.append(loss.item())

    avg_loss = float(np.mean(losses))
    return {"val_loss": avg_loss, "perplexity": compute_perplexity(avg_loss)}
