# BPSO-CNPM: Combinatorial Negative Pair Mining in Contrastive Representation Learning

AAU SITE | Selected Topics in AI (`ST-AI-2026`) | Assignment 2, Part 2 (Group 03).

## Repository Layout

- `cnpm/engine/`: From-scratch batched PyTorch BPSO-CNPM optimizer (`bpso_cnpm.py`, `operators.py`, `fitness.py`)
- `cnpm/baselines/`: Level A discrete optimizer baselines and exact CP-SAT reference (`optimizers.py`, `exact_ref.py`)
- `cnpm/ssl/`: Level B ResNet-18 SimCLR model, losses, training loop, linear probe, and kNN evaluator (`simclr.py`, `losses.py`, `train.py`, `linear_probe.py`)
- `cnpm/data/`: CIFAR-10, CIFAR-100 and STL-10 data loaders and SimCLR augmentations (`loaders.py`)
- `experiments/`: Experiment CLI entrypoints (`level_a.py`, `level_b.py`, `ablation.py`, `scaling.py`)
- `analysis/`: Statistical analysis, vector figure generation, and the scripts that generate the paper's numbers and tables (`stats.py`, `plots.py`, `paper_numbers.py`, `paper_tables.py`)
- `configs/`: YAML experiment configurations
- `tests/`: Unit and integration tests

## Setup & Verification

Install dependencies and run the unit test suite:

```bash
pip install -r requirements.txt
pytest -q
```

### Local CPU development

For a computer without a GPU, create an isolated environment and install the
CPU builds before the other dependencies (these commands use `uv`):

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q -rs
```

The thread limits keep CPU tests from oversubscribing a laptop. Small synthetic
tests require neither datasets nor Kaggle quota. `tests/test_engine_contract.py`
exercises the real BPSO selector, including best-solution retention, final-step
mutation, checkpoint RNG replay, and loss backpropagation. It no longer skips
when the engine is missing.

The selector reuses `fitness.py` and `operators.py`, searches detached float32
embeddings, and consumes the default PyTorch RNG already saved in training
checkpoints. If the collision mask leaves fewer than K candidates, the existing
mask helper relaxes it; `mask_relaxed_anchor_fraction` records how often this
happens. CPU test results do not establish CUDA performance or replace Level A
experiments.

### Debiased log-det objective

Setting `objective: debiased_dpp` in a Level B config replaces the default
windowed fitness with a score to maximize over subsets of exactly K negatives:

    F(S) = mean_j exp(s_j / tau) * 1[s_j <= cos_fn] + lambda_div * logdet(E E^T + dpp_eps * I)

The shared-neighbor hard mask still applies before the search. The objective
needs exact-K repair, so `bpso_cnpm_no_repair` rejects it. Setting
`pool_mode: distinct` draws one random view of P different images per anchor
instead of the default strided pool. Both options default to the original
behavior. The full Level A studies use the windowed fitness; a separate Level A
run (below) covers the log-det objective.

Setting `abc_cycles` above 0 adds Artificial Bee Colony 1-swap refinement of the
personal bests after the swarm: each cycle has an employed and an onlooker phase
and costs 2M evaluations. `swarm_iters: 7` with `abc_cycles: 4` matches the
default 15 iterations before stagnation mutations, which add more evaluations
to the longer swarm. Budgeted searches (Level A) reject this option.

### Level A development pilot

The six baseline optimizers and BPSO-CNPM share fixed candidate pools, masks,
and the same objective. Labels are used only after selection to measure FNR.
The BPSO search is shared with the online engine; its budgeted mode counts
initialization and mutation evaluations and stops at exactly 1,000 evaluations
per anchor. Thus 20 particles × 50 evaluation batches is a budget, not a promise
of 50 updates plus uncounted initialization/mutations. Random-K is budgeted
random search; the two deterministic greedy methods evaluate once. Vanilla
BPSO uses inertia 0.7 and a cardinality penalty; GA uses two-way tournaments,
uniform crossover and bit mutation probability 1/P followed by repair; SA uses
swap moves and geometric temperature 1.0 to 0.001.

```bash
source .venv/bin/activate
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m experiments.level_a \
  --config configs/level_a_pilot.yaml \
  --output logs/level_a/pilot.jsonl
```

This pilot uses the epoch-10 SimCLR seed-0 snapshots for both datasets, three
anchors, two optimizer seeds, all seven methods and P=24/K=4. It produces 84
per-anchor rows, plus a `.manifest.json` with inputs, source hashes, configuration
and completion status. Existing outputs are never overwritten. `--seed` and
`--method` can restrict a run. Only a manifest marked `complete` indicates a
finished run; pilot logs are development evidence, not final 30-seed results.

Enumeration gives the exact optimum over the shared allowed candidate set for
small problems. A zero optimum produces a null relative gap, because division
by zero is undefined.
Snapshot provenance comes from its metadata and SHA-256; method identification
uses the SimCLR filename because the exported payload has no method field.
Uncommitted implementation files are identified by `source_dirty` and source
hashes, rather than being attributed to an unchanged Git commit alone.

### Full Level A benchmark, ablation, sensitivity and scaling

Install `requirements.txt`, including OR-Tools, and provide the five SimCLR
seed-0 snapshots listed in `configs/level_a_full.yaml`. Run all studies with:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -m experiments.run_all_studies \
  --config configs/level_a_full.yaml --output logs/level_a/full_20261204
```

This runs 30 optimizer seeds on 50 fixed sampled anchors from each snapshot.
All feasible Cartesian combinations of P={24,128,512} and K={4,16,32} are
included (K<P): 40 benchmark cases and 420,000 per-anchor result rows.
Initialization and mutation consume the shared 1,000-evaluation budget.
Deterministic greedy methods use one evaluation and are labeled accordingly.

References use exhaustive enumeration at P=24, five-second single-worker
CP-SAT solves per anchor at P=128, and the best value across every method and
seed at P=512. CP-SAT uses an integer scale of 100,000,000 and records the
solver status, incumbent, lower bound and coefficient-rounding error bound.
An `OPTIMAL` solver status proves the scaled objective only. `optimality_gap`
is populated only for exhaustive references; `reference_gap` is separately
reported for time-limited and best-observed references. Neither a timeout nor
the best observed value is presented as a proven optimum.

Ablation uses P=128/K=16 with the full method and each O1 to O7 removed separately
(40 cases, 60,000 rows). Exact interventions are recorded in the manifest and
`cnpm/baselines/ablations.py`. O7 is a bundled intervention: random pools,
dense pairwise redundancy and serial anchor searches; its effect cannot be
attributed to any one of those changes. Sensitivity varies K, lambda_div and
lambda_fn one factor at a time and compares a percentile curriculum window
(50 cases, 75,000 rows). All search variants also report fitness under the
same default objective weights for comparison when the search objective changes.
These are experiments, not hyperparameter selection on test labels.

Scaling measures the actual online selector (15 updates) at B={64,128,256,512}
and feasible P={24,128,512}, using both final snapshots and 30 repetitions.
Each case runs in a fresh, isolated process after one warmup. The supplied
configuration uses CPU: `peak_gpu_memory_mb` is null. CPU RSS includes the
interpreter, imports, snapshot preparation and earlier repetitions of the
same case, so it is not an incremental allocation measurement. To obtain GPU
scaling measurements, copy the config, set `scaling.device: cuda`, and run
`python -m experiments.scaling --config CONFIG --output NEW_OUTPUT` on a GPU.
No performance at B>=4096 is measured by this configuration.

Each study stores atomic per-seed shards, per-case compressed JSONL results
and a `study_manifest.json`. Repeating the command resumes completed searches;
source, configuration or snapshot changes require a new output directory.
Only `status: complete` in all manifests plus `verification.json` establishes
completion. The final step validates seed/anchor coverage, budgets and hashes,
then exports `benchmark_summary.csv`, `ablation_summary.csv`,
`sensitivity_summary.csv`, and `scaling_summary.csv` in the output directory.
Mean/std uncertainty uses seed means over the fixed anchors. Raw convergence
traces remain available for the team's statistical analysis and plots.

Individual commands (same config and output conventions):

```bash
python -m experiments.studies --study benchmark --config configs/level_a_full.yaml --output OUTPUT/benchmark
python -m experiments.ablation --config configs/level_a_full.yaml --output OUTPUT/ablation
python -m experiments.sensitivity --config configs/level_a_full.yaml --output OUTPUT/sensitivity
python -m experiments.scaling --config configs/level_a_full.yaml --output OUTPUT/scaling
python -m experiments.summarize_studies --output OUTPUT
```

### Level A with the log-det objective

These configs compare the same optimizers on the final objective and distinct
pools: the training setting (P=128, K=32), and P=24, K=4 with exhaustive optima.

```bash
python -m experiments.level_a --stage benchmark \
  --config configs/level_a_debiased_dpp_p128_k32.yaml --output OUTPUT/p128_k32.jsonl
python -m experiments.level_a --stage benchmark \
  --config configs/level_a_debiased_dpp_p24_k4.yaml --output OUTPUT/p24_k4.jsonl
python -m analysis.level_a_debiased_dpp OUTPUT/*.jsonl --output OUTPUT/summary.csv
```

`--snapshot PATH` runs one snapshot, so the five can run in parallel. The
summary adds `swarm_off`, the best of the first swarm (greedy start included).

### Results of the final method

`python -m analysis.final_results` reads `logs/final`, `logs/level_b`, `logs/pilot` and
`logs/level_a/debiased_dpp` and writes the tables and quoted numbers
(`results/paper/08_final_results.tex`) and Figures 4 and 5 of the paper. It stops if any
of the 48 final runs is missing, incomplete or has unexpected settings.
`logs/pilot` holds the validation runs used to choose the settings.

## Level B Training & Evaluation

All Level B runs use a ResNet-18 (CIFAR stem) backbone with a 2-layer $\ell_2$-normalized projection head ($d = 128$), $\tau = 0.2$, SGD ($\text{lr} = 0.06 \cdot B/256$, momentum $0.9$, weight decay $5 \times 10^{-4}$), 10-epoch linear warmup with cosine decay (5 epochs on STL-10), and mixed precision.

Supported `--method` values: `simclr`, `random_k`, `topk`, `dcl`, `hcl`, `bpso_cnpm`, and the ablation variants `bpso_cnpm_no_fn` and `bpso_cnpm_no_repair`. Configs: `level_b_cifar10.yaml`, `level_b_cifar100.yaml`, `level_b_stl10.yaml`.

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

### Reproducing Paper Tables and Vector Figures

Generate all statistical summary tables (`results/*.csv`), vector figures (`figures/*.svg`, `.pdf`), and formatted Markdown/LaTeX paper tables from the committed Level A, GPU scaling, and Level B logs:

```bash
python -m analysis.stats --level-a-dir logs/level_a/full_20261204 --gpu-scaling-dir logs/level_a/gpu_scaling --level-b-dir logs/level_b --out-dir results
python -m analysis.plots --level-a-dir logs/level_a/full_20261204 --gpu-scaling-dir logs/level_a/gpu_scaling --level-b-dir logs/level_b --out-dir figures
python -m analysis.paper_numbers
python -m analysis.paper_tables
python -m analysis.figure_walkthrough
```

* **`analysis.stats` outputs:** `results/level_a_benchmark.csv` (Table 2, RQ1), `results/level_b_summary.csv` (Table 3, RQ2), `results/level_a_ablation.csv` (Table 4, RQ3), `results/level_a_gpu_scaling.csv`, `results/level_a_cpu_scaling.csv`, and `results/level_a_sensitivity.csv` (Table 5, RQ4).
* **`analysis.plots` outputs:** `figures/f2_convergence.svg` (Figure F2), `figures/f3_fitness_boxplots.svg` (Figure F3), `figures/f4_level_b_curves.svg` (Figure F4), and `figures/f5_gpu_scaling.svg` (Figure F5), plus matching `.pdf` files.
* **`analysis.figure_walkthrough` output:** `figures/vector_walkthrough.pdf`. The LaTeX sources of the PRISMA and pipeline diagrams are `figures/f_prisma_flowchart.tex` and `figures/f_bpso_pipeline.tex`.
* **`analysis.paper_numbers` output:** `results/paper/00_numbers.tex`, the LaTeX macros for every result number quoted in the paper (means over finished seeds, differences of the printed values, Level A win counts and gaps, GPU cost, sensitivity values).
* **`analysis.paper_tables` output:** `results/paper/08_results_tables.tex`, the paper's result tables generated directly from `results/*.csv` and the Level B logs.
* `results/paper_tables_readable.md` and `results/paper_tables_latex.tex` are earlier draft tables kept for reference; the paper uses the files in `results/paper/`.

Both paper scripts use only the Python standard library and accept an optional output path, for example `python -m analysis.paper_numbers path/to/00_numbers.tex`.
