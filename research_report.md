# TinyGPT Research Report

> Empirical study of positional encodings, optimization algorithms, and parameter scaling in small-scale decoder-only Transformers trained from scratch on TinyStories.

## 1. Setup & Hardware
- **Platform:** Kaggle (NVIDIA T4, 16 GB VRAM)
- **Precision:** `fp16` mixed precision
- **Dataset:** `roneneldan/TinyStories` (8,000-vocab BPE tokenizer, 256 context length)
- **Seed:** `42`

## 2. Results Summary

All controlled experiments ran for `2,000` steps (`~32.8M` tokens seen, batch size `64`, context length `256`) on the TinyStories `50k` subset (`10,920,074` train tokens, `4,692,843` val tokens).

| Group | Experiment | Params | Final Step | Best Train Loss | Best Val Loss | Best Val PPL | Elapsed (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline (5k) | baseline | 6,846,464 | 5000 | 2.1531 | 2.2002 | 9.03 | 553.2 |
| rope_vs_learned | exp1_learned | 6,846,464 | 2000 | 2.6734 | 2.6964 | 14.83 | 213.4 |
| rope_vs_learned | exp1_rope | 6,780,928 | 2000 | 2.5204 | 2.5649 | 13.00 | 254.9 |
| adamw_vs_muon | exp2_adamw | 6,846,464 | 2000 | 2.6734 | 2.6964 | 14.83 | 222.1 |
| adamw_vs_muon | exp2_muon | 6,846,464 | 2000 | 2.3029 | 2.3396 | 10.38 | 266.7 |
| model_scaling | exp3_small | 3,361,920 | 2000 | 2.9207 | 2.9512 | 19.13 | 138.7 |
| model_scaling | exp3_base | 6,846,464 | 2000 | 2.6734 | 2.6964 | 14.83 | 223.0 |
| model_scaling | exp3_medium | 17,354,496 | 2000 | 2.3668 | 2.4324 | 11.39 | 417.0 |

## 3. Observations

- **Experiment 1 (Learned vs. RoPE):**
  - `exp1_rope` achieved **2.5649 val loss (13.00 PPL)** vs. `exp1_learned` **2.6964 (14.83 PPL)** — a **-0.1315 loss (-1.83 PPL)** improvement while using **65,536 fewer parameters** (no learned position embedding table).
  - Throughput trade-off: RoPE was ~19% slower (`254.9s` vs. `213.4s`, ~147k vs. ~162k–190k tok/s) due to the rotary transform overhead, but converged faster at every evaluation step.

- **Experiment 2 (AdamW vs. Muon):**
  - **Biggest single win:** `exp2_muon` reached **2.3396 val loss (10.38 PPL)** at step 1,750 vs. `exp2_adamw` **2.6964 (14.83 PPL)** at step 2,000 — a **-0.3568 loss (-4.45 PPL)** improvement on the exact same 6.85M model!
  - Muon took ~20% longer wall-clock time (`266.7s` vs. `222.1s`, ~135k vs. ~165k tok/s) because of Newton-Schulz orthogonalization, yet **beat AdamW's final loss by step 1,000** (`2.5614` in `131.5s`), making it strongly superior on both **equal-token** and **equal-compute** budgets.

- **Experiment 3 (Model Scaling):**
  - Consistent scaling gains from **3.36M → 6.85M → 17.35M** parameters at equal token budget (`2,000` steps):
    - `TinyGPT-S` (3.36M): **2.9512 loss / 19.13 PPL** in `138.7s`
    - `TinyGPT-B` (6.85M): **2.6964 loss / 14.83 PPL** in `223.0s` (-0.2548 loss)
    - `TinyGPT-M` (17.35M): **2.4324 loss / 11.39 PPL** in `417.0s` (-0.2640 loss)
  - Notably, **6.85M + Muon (`2.3396` loss in `266.7s`) outperformed 17.35M + AdamW (`2.4324` loss in `417.0s`)** — demonstrating that optimizer choice can rival a 2.5x parameter increase at small scale.

## 4. Qualitative Sample Generations
*Paste additional Phase 3 outputs from `python evaluation/evaluate.py --checkpoint <path>` here if desired. Baseline (5k steps) samples confirmed coherent grammar, dialogue formatting, and TinyStories narrative style, with minor entity drift and repetition.*

## 5. Limitations & Future Work
- Single-seed runs initially; multi-seed sweeps recommended for final significance.
- Future extensions: GQA, RMSNorm vs. LayerNorm, SwiGLU, context-length scaling.
