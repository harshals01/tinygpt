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

See [gpt.md](gpt.md) for the full project specification and [research_report.md](research_report.md) for experiment reporting.
