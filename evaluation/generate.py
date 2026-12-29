"""Autoregressive text generation for TinyGPT."""

import torch
import torch.nn.functional as F

from model.model import TinyGPT
from model.tokenizer import BPETokenizer


@torch.no_grad()
def generate_text(
    model: TinyGPT,
    tokenizer: BPETokenizer,
    prompt: str,
    max_new_tokens: int = 150,
    temperature: float = 0.8,
    top_k: int = 40,
    device: str | torch.device = "cpu",
) -> str:
    """Generate text autoregressively from a prompt."""
    model.eval()
    device = torch.device(device)
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [tokenizer.eos_id or 0]

    idx = torch.tensor([ids], dtype=torch.long, device=device)
    context_length = model.config.context_length

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_length:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(1e-5, temperature)

        if top_k is not None and top_k > 0:
            values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < values[:, [-1]]] = -float("inf")

        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_token), dim=1)

        if tokenizer.eos_id is not None and next_token.item() == tokenizer.eos_id:
            break

    return tokenizer.decode(idx[0].tolist(), skip_special_tokens=True)
