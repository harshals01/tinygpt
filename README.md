# TinyGPT

From-scratch training and empirical optimization of small-scale (5–20M parameter) decoder-only Transformer language models on **TinyStories** using **PyTorch**.

## Quickstart (Kaggle T4 / CUDA)

```bash
pip install -r requirements.txt

# 1. Verify model forward/backward pass and parameter count
python -m model.model

# 2. Download TinyStories, train 8k BPE tokenizer, and write train.bin / val.bin
python data/prepare_dataset.py --config config/baseline.yaml --subset 50000

# 3. Train baseline model
python training/train.py --config config/baseline.yaml

# 4. Evaluate checkpoint and generate sample stories
python evaluation/evaluate.py --checkpoint checkpoints/baseline/best.pt
```

## Controlled Experiments

```bash
# Experiment 1: Learned Positional Embeddings vs. RoPE
python experiments/rope_vs_learned.py

# Experiment 2: AdamW vs. Muon
python experiments/adamw_vs_muon.py

# Experiment 3: Model Scaling (Small / Base / Medium)
python experiments/model_size.py

# Plot loss curves & write summary CSV
python experiments/plot_results.py
```

Outputs are saved to `checkpoints/`, `results/logs/`, `results/loss_curves/`, and `results/comparison_tables/`.

## Results Snapshot (TinyStories 50k Subset, `seed=42`)

All runs below used `--subset 50000` (`10,920,074` train tokens, `4,692,843` val tokens); `config/baseline.yaml` defaults to `train_subset_size: null` (full split). Note that `exp1_learned`, `exp2_adamw`, and `exp3_base` share one identical configuration (reported once).

| Experiment | Params | Steps | Best Val Loss | Best Val PPL |
|---|---:|---:|---:|---:|
| Shared baseline (`exp1_learned` / `exp2_adamw` / `exp3_base`) | 6.85M | 2,000 | 2.6964 | 14.83 |
| `exp1_rope` | 6.78M | 2,000 | 2.5649 | 13.00 |
| `exp2_muon` *(initial un-tuned)* | 6.85M | 2,000 | 2.3396 | 10.38 |
| `exp3_small` | 3.36M | 2,000 | 2.9512 | 19.13 |
| `exp3_medium` | 17.35M | 2,000 | 2.4324 | 11.39 |
| `baseline` | 6.85M | 5,000 | 2.2002 | 9.03 |
| **`best_model` (RoPE + Muon + M)** | **17.26M** | **5,000** | **1.8975** | **6.67** |

![AdamW vs Muon loss curves](results/loss_curves/adamw_vs_muon.png)

For a fair LR-swept, matched-weight-decay, 3-seed comparison of Muon vs. AdamW:

```bash
python experiments/fair_muon_vs_adamw.py --max_steps 2000
```

See [gpt.md](gpt.md) for the full project specification and [research_report.md](research_report.md) for experiment reporting.
