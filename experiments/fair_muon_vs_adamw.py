"""Fair Muon vs. AdamW LR sweep (3 LRs each, matched weight decay) and 3-seed comparison."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np


def run_job(experiment: str, lr: float, weight_decay: float, seed: int, max_steps: int, tag: str) -> Path:
    log_dir = Path("results/logs/fair_comparison") / tag
    ckpt_dir = Path("checkpoints/fair_comparison") / tag
    cmd = [
        sys.executable, "training/train.py",
        "--config", "config/baseline.yaml",
        "--experiment", experiment,
        "--lr", str(lr),
        "--weight_decay", str(weight_decay),
        "--seed", str(seed),
        "--max_steps", str(max_steps),
        "--log_dir", str(log_dir),
        "--checkpoint_dir", str(ckpt_dir),
    ]
    print(f"\n=== Running {tag} ===\n" + " ".join(cmd))
    subprocess.run(cmd, check=True)
    return log_dir / "metrics.csv"


def best_val_from_csv(csv_path: Path) -> tuple[float, float]:
    best_loss, best_ppl = float("inf"), float("inf")
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            loss = float(row["val_loss"])
            if loss < best_loss:
                best_loss = loss
                best_ppl = float(row["val_ppl"])
    return best_loss, best_ppl


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair Muon vs. AdamW sweep + 3-seed comparison.")
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2025])
    args = parser.parse_args()

    adamw_lrs = [3e-4, 1e-3, 3e-3]
    muon_lrs = [1e-2, 2e-2, 4e-2]

    out_csv = Path("results/comparison_tables/fair_muon_vs_adamw.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    # 1. LR sweep on seed 42
    sweep_best = {}
    for exp_name, lrs in [("exp2_adamw", adamw_lrs), ("exp2_muon", muon_lrs)]:
        best_lr, best_loss = None, float("inf")
        for lr in lrs:
            tag = f"sweep_{exp_name}_lr{lr:.0e}_s42"
            metrics_path = run_job(exp_name, lr, args.weight_decay, 42, args.max_steps, tag)
            loss, ppl = best_val_from_csv(metrics_path)
            rows.append(["sweep", exp_name, lr, args.weight_decay, 42, f"{loss:.4f}", f"{ppl:.2f}"])
            if loss < best_loss:
                best_loss, best_lr = loss, lr
        sweep_best[exp_name] = best_lr
        print(f"Best LR for {exp_name}: {best_lr:.0e} (val_loss={best_loss:.4f})")

    # 2. 3-seed run at each optimizer's best LR
    print("\n=== Multi-seed summary ===")
    for exp_name in ("exp2_adamw", "exp2_muon"):
        lr = sweep_best[exp_name]
        losses = []
        for seed in args.seeds:
            tag = f"seed_{exp_name}_lr{lr:.0e}_s{seed}"
            metrics_path = run_job(exp_name, lr, args.weight_decay, seed, args.max_steps, tag)
            loss, ppl = best_val_from_csv(metrics_path)
            losses.append(loss)
            rows.append(["multiseed", exp_name, lr, args.weight_decay, seed, f"{loss:.4f}", f"{ppl:.2f}"])
        print(f"{exp_name} (lr={lr:.0e}): val_loss = {np.mean(losses):.4f} ± {np.std(losses):.4f} (n={len(losses)})")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stage", "optimizer", "lr", "weight_decay", "seed", "best_val_loss", "best_val_ppl"])
        w.writerows(rows)
    print(f"\nSaved fair comparison table to {out_csv}")


if __name__ == "__main__":
    main()
