"""Download TinyStories, train an 8k BPE tokenizer, and write tokenized .bin arrays."""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from datasets import load_dataset
from tqdm import tqdm

# Allow running directly from repo root or data/
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.tokenizer import BPETokenizer


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def tokenize_and_save(
    texts: list[str],
    tokenizer: BPETokenizer,
    output_path: Path,
) -> int:
    """Encode stories with EOS boundaries and save as uint16 numpy binary."""
    token_ids: list[int] = []
    for text in tqdm(texts, desc=f"Tokenizing -> {output_path.name}"):
        text = text.strip()
        if not text:
            continue
        token_ids.extend(tokenizer.encode(text, add_eos=True))

    arr = np.asarray(token_ids, dtype=np.uint16)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(output_path)
    return len(arr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare TinyStories dataset for TinyGPT.")
    parser.add_argument("--config", type=str, default="config/baseline.yaml")
    parser.add_argument(
        "--subset",
        type=int,
        default=None,
        help="Optional cap on number of training stories (overrides config).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    output_dir = Path(data_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset: {data_cfg['dataset_name']} ...")
    ds = load_dataset(data_cfg["dataset_name"])

    train_texts = [t for t in ds["train"]["text"] if t and t.strip()]
    subset = args.subset if args.subset is not None else data_cfg.get("train_subset_size")
    if subset is not None:
        train_texts = train_texts[:subset]
        print(f"Using training subset: {len(train_texts):,} stories")
    else:
        print(f"Using full training split: {len(train_texts):,} stories")

    if "validation" in ds:
        val_texts = [t for t in ds["validation"]["text"] if t and t.strip()]
    else:
        val_size = max(1, int(len(train_texts) * data_cfg["val_split_ratio"]))
        val_texts = train_texts[-val_size:]
        train_texts = train_texts[:-val_size]

    tokenizer_path = output_dir / "tokenizer.json"
    print(f"Training BPE tokenizer (vocab_size={data_cfg['vocab_size']}) ...")
    tokenizer = BPETokenizer.train(
        texts=train_texts,
        vocab_size=data_cfg["vocab_size"],
        special_tokens=data_cfg.get("special_tokens"),
    )
    tokenizer.save(tokenizer_path)
    print(f"Saved tokenizer to {tokenizer_path} (actual vocab={tokenizer.vocab_size})")

    n_train_tokens = tokenize_and_save(train_texts, tokenizer, output_dir / "train.bin")
    n_val_tokens = tokenize_and_save(val_texts, tokenizer, output_dir / "val.bin")

    print(
        f"Done! Train tokens: {n_train_tokens:,} | Val tokens: {n_val_tokens:,} | "
        f"Output dir: {output_dir}"
    )


if __name__ == "__main__":
    main()
