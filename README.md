# BPSO-CNPM: Combinatorial Negative Pair Mining in Contrastive Representation Learning

AAU SITE | Selected Topics in AI (`ST-AI-2026`) | Assignment 2, Part 2 (Group 03).

## Repository Layout

- `cnpm/engine/` — From-scratch batched PyTorch BPSO-CNPM optimizer (`bpso_cnpm.py`, `operators.py`, `fitness.py`)
- `cnpm/baselines/` — Level A discrete optimizer baselines and exact CP-SAT reference (`optimizers.py`, `exact_ref.py`)
- `cnpm/ssl/` — Level B ResNet-18 SimCLR model, losses, training loop, linear probe, and kNN evaluator (`simclr.py`, `losses.py`, `train.py`, `linear_probe.py`)
- `cnpm/data/` — CIFAR-100 and STL-10 data loaders and SimCLR augmentations (`loaders.py`)
- `experiments/` — Experiment CLI entrypoints (`level_a.py`, `level_b.py`, `ablation.py`, `scaling.py`)
- `analysis/` — Statistical analysis and vector figure generation (`stats.py`, `plots.py`)
- `configs/` — YAML experiment configurations
- `tests/` — Unit and integration tests

## Setup & Verification

Install dependencies and run the unit test suite:

```bash
pip install -r requirements.txt
pytest -q
```

## Level B Training & Evaluation

All Level B runs use a ResNet-18 (CIFAR stem) backbone with a 2-layer $\ell_2$-normalized projection head ($d = 128$), $\tau = 0.2$, SGD ($\text{lr} = 0.06 \cdot B/256$, momentum $0.9$, weight decay $5 \times 10^{-4}$), 10-epoch linear warmup with cosine decay (5 epochs on STL-10), and mixed precision.

Supported `--method` values: `simclr`, `random_k`, `topk`, `dcl`, `hcl`, `bpso_cnpm`.

```bash
# Baseline SimCLR (exports frozen two-view snapshots for Level A at epochs 10, 50, 100 / 10, 50)
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method simclr --seed 0 --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method simclr --seed 0 --auto-resume

# General Level B invocation
python -m experiments.level_b --config configs/level_b_cifar100.yaml --method <METHOD> --seed <SEED> --auto-resume
python -m experiments.level_b --config configs/level_b_stl10.yaml --method <METHOD> --seed <SEED> --auto-resume
```

### Outputs & Reproducibility
- **Logs:** Per-run JSON Lines saved to `logs/level_b/<dataset>_<method>_seed<seed>.jsonl` with git commit hash, hardware metadata, training loss, selected false-negative rate, mean hardness, epoch runtime, peak VRAM, linear probe Top-1/Top-5, and kNN ($k=200$) accuracy.
- **Snapshots:** Frozen labeled two-view embeddings saved to `snapshots/` for Level A benchmarking.
- **Checkpoints:** Saved to `checkpoints/<dataset>_<method>_seed<seed>/` with full RNG state restoration via `--auto-resume`.

For distributed Kaggle execution across all four team accounts, see [KAGGLE_RUNBOOK.md](KAGGLE_RUNBOOK.md).
