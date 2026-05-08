# SHARD: SAE-Based HumanEval Analysis & Identification

**SHARD** = **S**parse **H**umanEval **A**nalysis with **R**educed **D**imensions

This directory implements a complete pipeline for:
1. Profiling sparse autoencoder (SAE) feature activations on Python vs text corpora
2. Building "identified" masks that keep Python-relevant features
3. Evaluating the effect of masking on HumanEval code-generation performance

---

## Pipeline Overview

```
Phase 0: Profile SAE feature rates
    ↓
Phase 1: Build identified & random masks
    ↓
Phase 2: Evaluate on HumanEval (Proof of Concept)
    ↓
Optional: Sweep tuning parameters
```

---

## File Structure & Documentation

### Directory Layout

```
SHARD/
├── pipeline/           # Entry-point scripts (Phase 0, 1, 2)
│   ├── run_phase0.py
│   ├── run_identification.py
│   └── run_poc.py
├── masks/              # Mask builders
│   ├── make_id_mask.py
│   ├── make_random_mask.py
│   ├── make_diff_mask.py
│   └── compare_masks.py
├── eval/               # Evaluation scripts
│   ├── masked_eval.py
│   └── humaneval_eval.py
├── sweeps/             # Sweep / tuning
│   └── sweep_id_tuning.py
├── utils/              # Low-level utilities
│   ├── sae_utils.py
│   ├── device_utils.py
│   ├── directml_patch.py
│   ├── corpus_builder.py
│   └── profile_sae_rates.py
├── data/               # Corpus data
├── out/                 # All outputs
└── README.md
```

### Entry Points (Pipeline Scripts)

| File | Purpose | When to Use | Why |
|------|---------|--------------|-----|
| `pipeline/run_phase0.py` | Phase 0 entry point. Builds corpus, profiles Python vs text feature rates, produces `rates_python.pt` / `rates_text.pt` | First step | Need baseline activation rates before building masks |
| `pipeline/run_identification.py` | Phase 1. Uses rates to build *identified* and *random* masks (`mask_identified.pt`, `mask_random.pt`) | After Phase 0 | Creates the masks that will be tested in Phase 2 |
| `pipeline/run_poc.py` | Phase 2. End-to-end proof-of-concept: loads model + SAEs, applies masks, runs NLL eval + HumanEval, produces X/Y/Z comparison | After Phase 1 | Final evaluation: "Full model (X) vs Identified (Y) vs Random (Z)" |

---

### Mask Builders (in `masks/`)

| File | Purpose | When to Use | How it Works |
|------|---------|--------------|-------------|
| `masks/make_id_mask.py` | Builds the *identified* mask: keeps features whose Python-rate ≫ text-rate (above a percentile threshold) | Called by `run_identification.py` | `keep = rate_python > threshold` where threshold = percentile of (rate_python - rate_text) |
| `masks/make_random_mask.py` | Builds the *random* mask: keeps the same *number* of features per layer as identified mask, but chosen at random | Called by `run_identification.py` | Same count per layer as identified, but random indices |
| `masks/make_diff_mask.py` | Utility to compare two masks (e.g., 20-sample vs 500-sample) and compute overlap/Jaccard similarity | Standalone utility | Loads two mask files, prints per-layer statistics |
| `masks/compare_masks.py` | Compare two mask files and compute overlap/Jaccard similarity | Standalone utility | Loads two mask files, prints per-layer statistics and overall conclusion |

---

### Evaluation Scripts (in `eval/`)

| File | Purpose | When to Use | Why |
|------|---------|--------------|-----|
| `eval/masked_eval.py` | Next-token NLL evaluation under masking. Loads model + SAE hooks, computes average NLL and non-finite rates | Phase 2, before HumanEval | NLL is a proxy for "how much capability is preserved" |
| `eval/humaneval_eval.py` | HumanEval pass@1 evaluation. Generates completions, cleans them to indented function body, scores with Windows-safe subprocess scorer (no `setitimer`), outputs pass@1 | Phase 2, main result | This is the actual task: "Can identified features preserve coding ability?" |

---

### Sweeps & Tuning (in `sweeps/`)

| File | Purpose | When to Use | How |
|------|---------|--------------|------|
| `sweeps/sweep_id_tuning.py` | Sweeps `keep_fraction` (0.30–0.95) over a fixed Python-rate percentile. Builds masks, runs NLL evals, writes `summary.json` | After Phase 1, to find optimal keep_fraction | Sweeps multiple (fraction, percentile) combos, tracks NLL |

---

### Utilities

| File | Purpose | When to Use | Why |
|------|---------|--------------|-----|
| `sae_utils.py` | Loads a single SAE checkpoint: returns an `SAE` dataclass with `w_enc`, `b_enc`, `w_dec`, `b_dec` | Used by all scripts that load SAEs | Centralizes SAE loading logic |
| `device_utils.py` | Resolves device strings: `cpu`, `cuda`, `dml`/`gpu` → DirectML (`privateuseone:0/1`). Safely falls back to CPU | All scripts with `--device` argument | Handles AMD GPU (RX 9070) via DirectML without BSOD |
| `directml_patch.py` | Patches Qwen3.5’s `torch_chunk_gated_delta_rule` to run on CPU when using DirectML (AMD GPU), avoiding BSOD-causing ops | Imported before loading Qwen3.5 model on GPU | Qwen3.5 uses attention ops incompatible with DirectML on AMD; this patch fixes it |
| `corpus_builder.py` | Builds the profiling corpus from CodeSearchNet + Wikitext using `datasets`, samples text, tokenizes, and writes `data/text.jsonl` | Called by `run_phase0.py` | Need diverse text to compute *text* feature rates |
| `profile_sae_rates.py` | Profiles each SAE layer: computes Python vs text feature activation rates and saves `rates_python.pt` / `rates_text.pt` | Called by `run_phase0.py` | Core profiling logic: "Which features fire for Python vs text?" |
| `compare_masks.py` | (Small utility) Loads two mask files and prints per-layer overlap statistics | Standalone comparison | Verify mask stability across different profiling sample sizes |

---

### Data & Output Folders

| Path | Purpose |
|------|---------|
| `data/` | Raw corpus files (`text.jsonl`, etc.) |
| `data-2B/` | (Likely) 2B-token corpus variant |
| `out/` | All outputs: masks, NLL JSONs, HumanEval samples/results, sweep summaries |
| `out-2B/` | Output variant for the 2B corpus |
| `utils/` | Low-level utilities (sae_utils, device_utils, directml_patch, corpus_builder, profile_sae_rates) |
| `masks/` | Mask builders (make_id_mask, make_random_mask, make_diff_mask, compare_masks) |
| `eval/` | Evaluation scripts (masked_eval, humaneval_eval) |
| `pipeline/` | Entry-point scripts (run_phase0, run_identification, run_poc) |
| `sweeps/` | Sweep / tuning scripts (sweep_id_tuning) |

---

## Quick Start (Typical Flow)

```bash
# Phase 0: Profile SAE rates (CPU or GPU)
python SHARD/pipeline/run_phase0.py --skip-build --percentiles 25,20 --train-size 400 --eval-size 100 --layers 1-23 --device gpu

# Phase 1: Build masks
python SHARD/pipeline/run_identification.py --rates-python SHARD/out/rates_python.pt --rates-text SHARD/out/rates_text.pt --percentile 20 --layers 1-23

# Phase 2: Run HumanEval POC (GPU)
python SHARD/pipeline/run_poc.py --model Qwen/Qwen3.5-2B --device gpu --layers 1-23 --max-tasks 20 --allow-exec

# Optional: Sweep tuning
python SHARD/sweeps/sweep_id_tuning.py --rates-python SHARD/out/rates_python.pt --rates-text SHARD/out/rates_text.pt --layers 1-23
```

---

## Key Design Decisions

1. **Why DirectML for AMD?** CUDA doesn't work on AMD GPUs on Windows. DirectML (`torch-directml`) is the supported path. The `device_utils.py` + `directml_patch.py` handle this transparently.

2. **Why layer-by-layer profiling?** Loading all 23 SAE encoders simultaneously on GPU causes OOM (BSOD). The patched `run_phase0.py` profiles one layer at a time.

3. **Why Windows-safe scoring?** `human-eval` uses `signal.setitimer` which doesn't exist on Windows. `humaneval_eval.py` implements a subprocess scorer with `Process.join(timeout)` + `kill` instead.

4. **Why clean completions to "indented function body"?** LMs often emit extra top-level prints/tests that cause syntax errors. Keeping only indented lines gives clean function bodies for evaluation.
