# GPU scaling results for RQ4

Verified Tesla T4 measurements: **16 cases, 30 repetitions per case, 480 raw records**. These are online negative-selector costs on frozen embeddings, not full training epoch times. All CSV means, sample standard deviations and maximum GPU-memory values were independently recomputed from the raw records before import.

## Files for the results and plots

- [scaling_summary.csv](scaling_summary.csv): one row per dataset/batch/pool case; use for runtime and memory figures.
- [cases/](cases/): `seed000.json` through `seed029.json` plus `complete.json` for every case. Use for distributions and uncertainty calculations.
- [study_manifest.json](study_manifest.json): complete case grid, configuration and source hashes.
- [verification.json](verification.json): original Kaggle completion check.
- [download_verification.json](download_verification.json): independent local validation and SHA-256 of every imported file and the downloaded archive.
- [configuration](../../../configs/level_a_gpu_scaling.yaml): exact saved GPU scaling configuration.
- [provenance/gpu_scaling_provenance.json](provenance/gpu_scaling_provenance.json) and [tested source](provenance/tested_source.tar.gz): preserve with the results. The recorded base commit plus tested overlay identifies the implementation; the base commit alone does not.


## Measurement protocol and units

Final seed-0 SimCLR snapshots: CIFAR-100 epoch 100 and STL-10 epoch 50. Batch size `B` is the number of original images; the selector processes **2B augmented-view anchors**. The tested batches are 64, 128, 256 and 512. Candidate pools are 24, 128 and 512 where `P <= 2B - 2`. `K=4` at `P=24`, and `K=32` otherwise. Pool-size comparisons involving P=24 therefore also change K.

Each case uses a fresh isolated process, one CPU thread, one unmeasured warmup, and seeds 0–29. GPU cases run sequentially. Each timed call includes selector preparation and 15 swarm updates, with CUDA synchronization around timing. Hardware is Tesla T4; PyTorch is `2.11.0+cu130`.

| CSV column | Meaning |
| --- | --- |
| `runtime_seconds_mean` | Mean seconds per complete selector call over 30 repetitions; multiply by 1,000 for milliseconds. |
| `runtime_seconds_std` | Sample standard deviation across the 30 repetitions; this is not a confidence interval. |
| `peak_gpu_memory_mb` | Maximum across repetitions of PyTorch peak allocated CUDA bytes divided by 2^20: label the figure **MiB**. This is total allocated memory at peak, not incremental allocation, reserved memory or total device usage. |
| `repetitions` | 30 per case. |

Raw `process_peak_rss_mb` is cumulative CPU-process peak RSS including imports, snapshot loading, warmup and earlier repetitions. It must not be plotted as GPU memory.

At B=256/P=128/K=32, mean selector time is 63.48 ms (CIFAR-100) and 64.04 ms (STL-10), with maximum allocated GPU memory 192.23 MiB. At B=512/P=512/K=32, the means are 466.15 ms and 478.07 ms, with maximum 4,165.97 MiB. Measurements cover B up to 512; they do not establish behavior at B=4096.

## Inputs for Samrawit's analysis

- RQ1: [benchmark summary](../full_20261204/benchmark_summary.csv) and [benchmark records](../full_20261204/benchmark/).
- Ablation: [summary](../full_20261204/ablation_summary.csv) and [raw records](../full_20261204/ablation/).
- Sensitivity: [summary](../full_20261204/sensitivity_summary.csv) and [raw records](../full_20261204/sensitivity/).
- CPU scaling: [separate CPU summary](../full_20261204/scaling_summary.csv). Keep the CPU and GPU hardware labels distinct.
- Phase 2: [CIFAR-100 BPSO-CNPM seed 2](../../level_b/cifar100_bpso_cnpm_seed2.jsonl), [STL-10 BPSO-CNPM seed 1](../../level_b/stl10_bpso_cnpm_seed1.jsonl), and [run provenance](../../level_b/provenance/).

For RQ1, compare matched snapshot/configuration/seed results, averaging the same 50 anchors per seed. Do not treat all anchor rows as independent training runs. BPSO-CNPM has the lowest mean fitness in 16/40 cases and simulated annealing in 24/40; these are descriptive counts, not significance tests. Enumeration at P=24 is exact; the time-limited CP-SAT incumbents at P=128 and best-observed values at P=512 are not certified optima.

The older `full_20261204/verification.json` describes the earlier CPU-only collection and correctly retains `gpu_scaling_completed: false`. This separate GPU directory supplies the later GPU evidence without altering that historical audit. Final statistical tests, paper plots and team report integration remain the results owner's work.
