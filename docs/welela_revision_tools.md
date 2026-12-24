**Welela's C6, C8 and C9 tools**

These additions leave the existing engine, losses, training commands, analysis scripts
and configuration defaults unchanged. No Kaggle run is started by any command below.
Use the existing environment after installing `requirements.txt`.

**C9 — check the combined code before any Kaggle run**

All 48 local final-run logs identify `917f6b7`. The reference fixture was generated
from Git commit `917f6b78cb6e98ee558f35a499a3b08e922ef674`. The matching historical
loss and engine sources are bundled in `tests/fixtures/c9_reference_sources.json`.
Tests verify every file against the original fixture's source hashes, then run that
historical code in an isolated temporary directory using the current Python/PyTorch
installation and one CPU thread. They compare it with the current implementation
under the same conditions. Expected values never come from the current implementation.
No Git history or network is required for normal tests.

This same-platform reference avoids treating Linux-specific RNG hashes and stochastic
search trajectories as universal Windows/macOS expectations. It retains strict
selection/RNG equality and the existing numerical tolerances; it does not skip tests
on another OS. The original Linux numerical fixture remains unchanged as provenance.

The compact regression cases exercise SimCLR, Random-K, Top-K, DCL, HCL, the
windowed BPSO variants, final log-det BPSO, greedy start, ABC, and mask relaxation.
They check loss values, embedding gradients, actual BPSO selections, diagnostics,
random-state consumption and existing defaults. Separate checks test the full-negative
InfoNCE limit. The full repository suite also covers checkpoint replay, optimizer
updates and the actual selector contract. Scalar/gradient tolerances are explicit in
`tests/test_c9_regression.py`; selected indices and RNG state must agree exactly.

For a quick check during development:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m pytest -q tests/test_c9_regression.py
```

After committing all combined code, run the release check:

```bash
.venv/bin/python -m experiments.c9_gate --output /tmp/c9-release.json --threads 2
```

The gate runs **all pytest tests** and records the tested commit, relevant source
hashes, environment, counts and time. Dirty relevant source or a source change while
tests run blocks release even if pytest passes. Use a new output filename on a rerun;
the report is never overwritten. Keep the report with the run handoff. The report is
valid only for the checked source state: rerun after teammate changes are integrated.
It cannot certify code that has not yet been merged, GPU performance, or a full
training trajectory on other hardware. CPU success is followed by the team's agreed
GPU smoke checks, not an immediate scientific performance claim.

The historical fixture can be regenerated only explicitly into a **new** file:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m experiments.c9_regression \
  --freeze-reference /tmp/c9-reference-review.json
```

Do not replace the frozen fixtures merely to make a failure pass. Investigate changes
in methods, RNG use, dependency versions or numerical behavior first. Normal tests
do not require historical Git objects or network access; regeneration does.

**C6 — whole-batch CPU screen**

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m experiments.swarm_screen \
  --config configs/c6_whole_batch_screen.yaml \
  --output logs/revision/c6_whole_batch.jsonl
```

The configuration uses the five existing SimCLR seed-0 snapshots, a fixed sampled
batch of 256 image pairs, 50 first-view anchors, K=32/64, 30 optimizer seeds and the
final log-det score. Every anchor sees all 510 negative **views** from that batch.
This is not the distinct-image training pool, which has at most 255 other images.
Labels are used only for reporting false-negative rates, never selection.

The runner caches geometry for two anchors at a time and streams paired records.
Each search has one anchor and its own deterministic seed, so memory does not scale
with all 50 anchors, and changing chunk size does not change selected subsets.
Geometry setup, greedy time, swarm time and actual objective evaluation counts are
reported separately. Increasing K still increases the per-particle Cholesky cost.
The configuration disables index storage to keep scientific logs compact. A failure
leaves a `failed` manifest; only `complete` is suitable for analysis. Existing outputs
are never overwritten. No automatic follow-up training is triggered.

Fitness is minimized. Raw improvement is `f_greedy - f_swarm`. The optional practical
screen uses `mean(improvement) / max(mean(abs(f_greedy)), 1.0)` per snapshot/K,
with a 0.10 threshold. The floor avoids unstable percentages near zero and is stated
explicitly because log-det scores can change sign. Agree on this normalization before
the full study. It is a screening convention, not a significance test or evidence of
an accuracy gain. Optimizer seeds on frozen snapshots are not independent training
replicates. A small real-snapshot smoke check is enough to validate the runner;
the full configured study is a separate experiment, not part of pytest.

**C8 — paired statistical analysis**

```bash
.venv/bin/python -m analysis.paired_revision \
  --manifest configs/c8_paired_revision.yaml \
  --output results/c8_paired_revision.json
```

The YAML is a template for future release logs. Set its datasets, complete seed list,
reference method, planned baselines, source-commit allowlist and protocol expectations
before the experiment. DCL/HCL and new baselines can be added as explicit patterns.
The supplied example is not a final decision about the team's comparison family.
Paths are resolved relative to the manifest. Either provide `run_patterns`, with
`{dataset}` and `{seed}` placeholders, or an explicit `runs` list. No directory glob
silently adds experiments. Logical method names distinguish BPSO from greedy logs
that both identify their implemented method as `bpso_cnpm`.

Logs are read one line at a time. The loader rejects incomplete/duplicate epochs,
identity or configuration changes, duplicate/missing pairs, nonfinite metrics,
unexpected configured fields and disallowed commits. Protocol invariants default to
equal epoch counts, batch size and validation/test mode within each dataset; add other
required equal fields in `matched_config_fields`. This validation does not establish
that unlogged augmentations or code changes are equivalent; C9 and provenance review
remain necessary.

Output includes every paired difference, mean improvement, paired percentile-bootstrap
95% interval, matched-pairs rank-biserial effect size, exact two-sided signed-rank
p-value and Holm-adjusted p-value. Positive effects favor the reference, including
when `higher_is_better` is false. Accuracy differences use percentage points when
the input logs use percentages.

The exact calculation uses a dynamic program over doubled average ranks, including
ties, rather than enumerating 2^n sign patterns. Zeros after rounding to 12 decimal
places are dropped; symmetry and independence assumptions still apply. Bootstrap
index arrays are generated in chunks. Five nonzero pairs have minimum p=0.0625;
the output explicitly warns that they cannot reach p<0.05 even before Holm adjustment.
Do not increase seeds or change tests in response to significance. Declare the
analysis and sample size before new outcomes exist.

Holm families here are **per dataset, for one declared metric, over all manifest
baselines**. If the paper makes a joint family of claims across datasets or metrics,
agree on a broader family before analysis rather than interpreting these corrections
as global. Few seeds also make bootstrap intervals imprecise; a zero-width interval
from identical observed differences is not proof of zero uncertainty in future runs.

The overall estimate equally weights the fixed datasets. `within_dataset` resamples
paired seed differences inside each dataset, assuming independent dataset strata.
`aligned_seeds` resamples shared seed blocks together when dependence across datasets
needs preserving. No overall pooled Wilcoxon p-value is produced, and neither mode
establishes generalization to a population of unseen datasets. Multiple source commits
produce a provenance warning unless excluded by the explicit allowlist.
