"""Evaluate a saved TinyGPT checkpoint and generate sample stories."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.generate import generate_text
from evaluation.metrics import evaluate_model
from model.model import TinyGPT, TinyGPTConfig
from model.tokenizer import BPETokenizer
from training.checkpoint import load_checkpoint


DEFAULT_PROMPTS = [
    "Once upon a time, there was a little cat",
    "One sunny morning, Lily found a shiny key",
    "The tiny robot wanted to learn how to",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a TinyGPT checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--eval_iters", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_new_tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_cfg = TinyGPTConfig(**ckpt["model_config"])
    model = TinyGPT(model_cfg).to(device)
    load_checkpoint(args.checkpoint, model, device=device)

    data_dir = Path(args.data_dir)
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    tokenizer = BPETokenizer.load(data_dir / "tokenizer.json")

    metrics = evaluate_model(model, val_data, batch_size=args.batch_size, eval_iters=args.eval_iters, device=device)
    print(f"Checkpoint: {args.checkpoint} (step {ckpt['step']})")
    print(f"Parameters: {model.count_parameters():,}")
    print(f"Validation Loss: {metrics['val_loss']:.4f} | Perplexity: {metrics['perplexity']:.2f}\n")

    print("=== Sample Generations ===")
    for i, prompt in enumerate(DEFAULT_PROMPTS, 1):
        out = generate_text(
            model, tokenizer, prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            device=device,
        )
        print(f"\n[{i}] {out}\n" + "-" * 50)


if __name__ == "__main__":
    main()
