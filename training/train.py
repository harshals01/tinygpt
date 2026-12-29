"""Independent custom training loop for TinyGPT."""

import argparse
import copy
import csv
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.model import TinyGPT, TinyGPTConfig
from training.checkpoint import save_checkpoint
from training.optimizer import build_optimizer, get_lr


def deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(config_path: str, experiments_path: str | None = None, experiment: str | None = None) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if experiment:
        exp_file = experiments_path or "config/experiments.yaml"
        with open(exp_file, "r", encoding="utf-8") as f:
            exps = yaml.safe_load(f)["experiments"]
        if experiment not in exps:
            raise ValueError(f"Unknown experiment '{experiment}'. Available: {list(exps.keys())}")
        cfg = deep_update(cfg, exps[experiment])
    return cfg


def get_batch(data: np.memmap, batch_size: int, context_length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - context_length - 1
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + context_length].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + context_length].astype(np.int64)) for i in ix])
    if device.type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: TinyGPT,
    train_data: np.memmap,
    val_data: np.memmap,
    batch_size: int,
    context_length: int,
    eval_iters: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> Dict[str, float]:
    model.eval()
    results = {}
    for split, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, batch_size, context_length, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                _, loss = model(x, y)
            losses[k] = loss.item()
        results[split] = losses.mean().item()
    model.train()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TinyGPT from scratch.")
    parser.add_argument("--config", type=str, default="config/baseline.yaml")
    parser.add_argument("--experiments", type=str, default="config/experiments.yaml")
    parser.add_argument("--experiment", type=str, default=None)
    parser.add_argument("--max_steps", type=int, default=None, help="Override max_steps from config.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning_rate (sets min_lr = lr/10).")
    parser.add_argument("--weight_decay", type=float, default=None, help="Override weight_decay.")
    parser.add_argument("--log_dir", type=str, default=None, help="Override log_dir.")
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="Override checkpoint_dir.")
    args = parser.parse_args()

    cfg = load_config(args.config, args.experiments, args.experiment)
    t_cfg = cfg["training"]
    m_cfg = cfg["model"]
    d_cfg = cfg["data"]
    if args.max_steps is not None:
        t_cfg["max_steps"] = args.max_steps
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.lr is not None:
        t_cfg["learning_rate"] = args.lr
        t_cfg["min_lr"] = args.lr * 0.1
    if args.weight_decay is not None:
        t_cfg["weight_decay"] = args.weight_decay
    if args.log_dir is not None:
        t_cfg["log_dir"] = args.log_dir
    if args.checkpoint_dir is not None:
        t_cfg["checkpoint_dir"] = args.checkpoint_dir

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    mp = t_cfg.get("mixed_precision", "no").lower()
    if device.type == "cuda" and mp == "fp16":
        amp_dtype = torch.float16
    elif device.type == "cuda" and mp == "bf16":
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = None

    data_dir = Path(d_cfg["output_dir"])
    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    print(f"Loaded train tokens: {len(train_data):,} | val tokens: {len(val_data):,}")

    model_config = TinyGPTConfig(**m_cfg)
    model = TinyGPT(model_config).to(device)
    print(f"Model parameters: {model.count_parameters():,} | pos_encoding={model_config.pos_encoding}")

    optimizer = build_optimizer(
        model,
        optimizer_name=t_cfg["optimizer"],
        learning_rate=t_cfg["learning_rate"],
        weight_decay=t_cfg["weight_decay"],
        betas=tuple(t_cfg.get("betas", [0.9, 0.95])),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    log_dir = Path(t_cfg["log_dir"])
    ckpt_dir = Path(t_cfg["checkpoint_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))
    csv_path = log_dir / "metrics.csv"
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["step", "lr", "train_loss", "val_loss", "val_ppl", "tokens_per_sec", "elapsed_sec"])

    batch_size = t_cfg["batch_size"]
    grad_accum = t_cfg.get("grad_accum_steps", 1)
    max_steps = t_cfg["max_steps"]
    warmup_steps = t_cfg["warmup_steps"]
    max_lr = t_cfg["learning_rate"]
    min_lr = t_cfg["min_lr"]
    grad_clip = t_cfg["grad_clip"]
    context_length = model_config.context_length
    tokens_per_step = batch_size * grad_accum * context_length

    best_val_loss = float("inf")
    t_start = time.time()
    t_log = t_start
    steps_since_log = 0

    model.train()
    for step in range(1, max_steps + 1):
        lr = get_lr(step - 1, max_steps, warmup_steps, max_lr, min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            x, y = get_batch(train_data, batch_size, context_length, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                _, loss = model(x, y)
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            step_loss += loss.item()

        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        scaler.step(optimizer)
        scaler.update()
        steps_since_log += 1

        if step % t_cfg["log_interval"] == 0 or step == 1:
            now = time.time()
            dt = max(1e-6, now - t_log)
            tok_per_s = (steps_since_log * tokens_per_step) / dt
            elapsed = now - t_start
            print(
                f"step {step:5d}/{max_steps} | lr {lr:.2e} | loss {step_loss:.4f} | "
                f"tok/s {tok_per_s:,.0f} | elapsed {elapsed:.1f}s"
            )
            writer.add_scalar("train/loss", step_loss, step)
            writer.add_scalar("train/lr", lr, step)
            writer.add_scalar("perf/tokens_per_sec", tok_per_s, step)
            t_log = now
            steps_since_log = 0

        if step % t_cfg["eval_interval"] == 0 or step == max_steps:
            metrics = estimate_loss(
                model, train_data, val_data, batch_size, context_length,
                t_cfg["eval_iters"], device, amp_dtype,
            )
            val_ppl = math.exp(min(20.0, metrics["val"]))
            elapsed = time.time() - t_start
            print(
                f"  [eval step {step}] train_loss={metrics['train']:.4f} | "
                f"val_loss={metrics['val']:.4f} | val_ppl={val_ppl:.2f}"
            )
            writer.add_scalar("eval/train_loss", metrics["train"], step)
            writer.add_scalar("eval/val_loss", metrics["val"], step)
            writer.add_scalar("eval/val_ppl", val_ppl, step)
            csv_writer.writerow([step, f"{lr:.6e}", f"{metrics['train']:.4f}", f"{metrics['val']:.4f}", f"{val_ppl:.2f}", "", f"{elapsed:.1f}"])
            csv_file.flush()

            if metrics["val"] < best_val_loss:
                best_val_loss = metrics["val"]
                save_checkpoint(ckpt_dir / "best.pt", model, optimizer, step, cfg, best_val_loss)
                print(f"  -> Saved new best checkpoint ({best_val_loss:.4f}) to {ckpt_dir / 'best.pt'}")

        if step % t_cfg["save_interval"] == 0 or step == max_steps:
            save_checkpoint(ckpt_dir / f"step_{step}.pt", model, optimizer, step, cfg, best_val_loss)

    csv_file.close()
    writer.close()
    print(f"Training complete! Best val_loss={best_val_loss:.4f} | Logs saved to {log_dir}")


if __name__ == "__main__":
    main()
