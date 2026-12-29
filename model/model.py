"""TinyGPT: From-scratch decoder-only Transformer language model."""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import TransformerBlock


@dataclass
class TinyGPTConfig:
    vocab_size: int = 8000
    context_length: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_model: int = 256
    d_ff: int = 1024
    dropout: float = 0.1
    pos_encoding: str = "learned"  # "learned" or "rope"
    tie_weights: bool = True


class TinyGPT(nn.Module):
    """Decoder-only GPT-style autoregressive language model."""

    def __init__(self, config: TinyGPTConfig) -> None:
        super().__init__()
        if config.pos_encoding not in ("learned", "rope"):
            raise ValueError(f"Unsupported pos_encoding: {config.pos_encoding}")

        self.config = config
        self.use_rope = config.pos_encoding == "rope"

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = (
            nn.Embedding(config.context_length, config.d_model)
            if not self.use_rope
            else None
        )
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    context_length=config.context_length,
                    dropout=config.dropout,
                    use_rope=self.use_rope,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len = idx.size()
        if seq_len > self.config.context_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context_length {self.config.context_length}"
            )

        x = self.token_emb(idx)
        if self.pos_emb is not None:
            positions = torch.arange(seq_len, device=idx.device)
            x = x + self.pos_emb(positions)

        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


if __name__ == "__main__":
    cfg = TinyGPTConfig()
    model = TinyGPT(cfg)
    print(f"TinyGPT ({cfg.pos_encoding}) parameters: {model.count_parameters():,}")
    dummy = torch.randint(0, cfg.vocab_size, (2, cfg.context_length))
    logits, loss = model(dummy, dummy)
    loss.backward()
    print(f"Sanity check passed | logits: {tuple(logits.shape)} | loss: {loss.item():.4f}")
