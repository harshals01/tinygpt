"""Generate comparison loss curves and summary tables from experiment metrics.csv logs."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt


GROUPS = {
    "rope_vs_learned": ["exp1_learned", "exp1_rope"],
    "adamw_vs_muon": ["exp2_adamw", "exp2_muon"],
    "model_scaling": ["exp3_small", "exp3_base", "exp3_medium"],
}


def read_metrics(csv_path: Path):
    steps, train_loss, val_loss, val_ppl, elapsed = [], [], [], [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            steps.append(int(row["step"]))
            train_loss.append(float(row["train_loss"]))
            val_loss.append(float(row["val_loss"]))
            val_ppl.append(float(row["val_ppl"]))
            elapsed.append(float(row["elapsed_sec"]))
    return steps, train_loss, val_loss, val_ppl, elapsed


def main() -> None:
    logs_root = Path("results/logs")
    curves_dir = Path("results/loss_curves")
    tables_dir = Path("results/comparison_tables")
    curves_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for group_name, exp_names in GROUPS.items():
        found = [(name, logs_root / name / "metrics.csv") for name in exp_names if (logs_root / name / "metrics.csv").exists()]
        if not found:
            continue

        plt.figure(figsize=(8, 5))
        for name, csv_path in found:
            steps, tr, va, ppl, el = read_metrics(csv_path)
            plt.plot(steps, va, marker="o", label=f"{name} (val)")
            plt.plot(steps, tr, linestyle="--", alpha=0.6, label=f"{name} (train)")
            best_idx = min(range(len(va)), key=lambda i: va[i])
            summary_rows.append([group_name, name, steps[-1], f"{tr[best_idx]:.4f}", f"{va[best_idx]:.4f}", f"{ppl[best_idx]:.2f}", f"{el[-1]:.1f}"])

        plt.title(f"TinyGPT — {group_name.replace('_', ' ').title()}")
        plt.xlabel("Training Step")
        plt.ylabel("Cross-Entropy Loss")
        plt.legend()
        plt.grid(alpha=0.3)
        out_png = curves_dir / f"{group_name}.png"
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
        plt.close()
        print(f"Saved plot: {out_png}")

    if summary_rows:
        out_csv = tables_dir / "summary.csv"
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["group", "experiment", "final_step", "best_train_loss", "best_val_loss", "best_val_ppl", "elapsed_sec"])
            writer.writerows(summary_rows)
        print(f"Saved table: {out_csv}")
    else:
        print("No experiment metrics.csv files found under results/logs/ yet.")


if __name__ == "__main__":
    main()
