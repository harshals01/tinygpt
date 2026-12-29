# TinyGPT Research Report

> Empirical study of positional encodings, optimization algorithms, and parameter scaling in small-scale decoder-only Transformers trained from scratch on TinyStories.

## 1. Setup & Hardware
- **Platform:** Kaggle (NVIDIA T4, 16 GB VRAM)
- **Precision:** `fp16` mixed precision
- **Dataset:** `roneneldan/TinyStories` (8,000-vocab BPE tokenizer, 256 context length)
- **Seed:** `42`

## 2. Results Summary

*Populate from `results/comparison_tables/summary.csv` after running `python experiments/plot_results.py`.*

| Group | Experiment | Final Step | Best Train Loss | Best Val Loss | Best Val PPL | Elapsed (s) |
|---|---|---:|---:|---:|---:|---:|
| rope_vs_learned | exp1_learned | — | — | — | — | — |
| rope_vs_learned | exp1_rope | — | — | — | — | — |
| adamw_vs_muon | exp2_adamw | — | — | — | — | — |
| adamw_vs_muon | exp2_muon | — | — | — | — | — |
| model_scaling | exp3_small | — | — | — | — | — |
| model_scaling | exp3_base | — | — | — | — | — |
| model_scaling | exp3_medium | — | — | — | — | — |

## 3. Observations
- **Experiment 1 (Learned vs. RoPE):** *TBD*
- **Experiment 2 (AdamW vs. Muon):** *TBD*
- **Experiment 3 (Model Scaling):** *TBD*

## 4. Qualitative Sample Generations
*Paste outputs from `python evaluation/evaluate.py --checkpoint <path>` here.*

## 5. Limitations & Future Work
- Single-seed runs initially; multi-seed sweeps recommended for final significance.
- Future extensions: GQA, RMSNorm vs. LayerNorm, SwiGLU, context-length scaling.
