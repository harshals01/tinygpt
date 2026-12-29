# TinyGPT

From-scratch training and empirical optimization of small-scale (3–17M parameter) decoder-only Transformer language models on **TinyStories** using **PyTorch**.

## Repository Structure

```text
tinygpt/
├── config/
│   ├── baseline.yaml
│   └── experiments.yaml
├── data/
│   └── prepare_dataset.py
├── model/
│   ├── __init__.py
│   ├── tokenizer.py
│   ├── attention.py
│   ├── transformer.py
│   └── model.py
├── training/
│   ├── __init__.py
│   ├── train.py
│   ├── optimizer.py
│   └── checkpoint.py
├── evaluation/
│   ├── __init__.py
│   ├── evaluate.py
│   ├── generate.py
│   └── metrics.py
├── experiments/
│   ├── rope_vs_learned.py
│   ├── adamw_vs_muon.py
│   ├── model_size.py
│   ├── fair_muon_vs_adamw.py
│   └── plot_results.py
├── results/
│   ├── comparison_tables/
│   │   ├── summary.csv
│   │   └── fair_muon_vs_adamw.csv
│   └── loss_curves/
│       ├── adamw_vs_muon.png
│       ├── model_scaling.png
│       └── rope_vs_learned.png
├── requirements.txt
├── research_report.md
└── README.md
```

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

# Experiment 2: AdamW vs. Muon (initial single-LR)
python experiments/adamw_vs_muon.py

# Experiment 2 (Fair): 3-LR sweep, matched weight decay, 3 seeds
python experiments/fair_muon_vs_adamw.py --max_steps 2000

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

### Fair Muon vs. AdamW (3-LR Sweep, Matched `weight_decay=0.1`, 3 Seeds, 2,000 Steps)

The initial single-LR comparison (`AdamW=3e-4` vs. `Muon=2e-2`) favored Muon only because AdamW's LR was too low. After matching weight decay and tuning 3 LRs per optimizer, **AdamW wins on both loss and speed**:

| Optimizer | Best LR | Seed 42 | Seed 1337 | Seed 2025 | Mean ± Std |
|---|---:|---:|---:|---:|---:|
| **AdamW** | `3e-3` | 2.0887 | 2.0842 | 2.0790 | **2.0840 ± 0.0040** |
| Muon | `1e-2` | 2.2547 | 2.2594 | 2.2414 | 2.2518 ± 0.0076 |

See [research_report.md](research_report.md) for the full experimental write-up, observations, and sample generations.
