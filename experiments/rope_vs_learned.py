"""Experiment 1: Learned Positional Embeddings vs. RoPE."""

import argparse
import subprocess
import sys


def run(experiment: str, max_steps: int | None = None) -> None:
    cmd = [sys.executable, "training/train.py", "--config", "config/baseline.yaml", "--experiment", experiment]
    if max_steps is not None:
        cmd.extend(["--max_steps", str(max_steps)])
    print(f"\n=== Running {experiment} ===\n" + " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 1: Learned vs. RoPE.")
    parser.add_argument("--max_steps", type=int, default=None)
    args = parser.parse_args()

    run("exp1_learned", args.max_steps)
    run("exp1_rope", args.max_steps)


if __name__ == "__main__":
    main()
