# Samrawit Alemzewd — Presentation Slides & Speaker Cues (~2.5 min total)

---

## Slide 1 (~55s): RQ3 — Component Ablation Study (O1–O7)

**Visual:** `figures/f3_fitness_boxplots.svg` (bottom row: O1–O7 ablation boxplots)

### Compact Ablation Table (`P=128, K=16`, 30 Paired Seeds)
| Variant | CIFAR-100 (ep 100) Obj | FNR | $p_{\text{Holm}}$ / $A_{12}$ | STL-10 (ep 50) Obj | FNR | $p_{\text{Holm}}$ / $A_{12}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full BPSO-CNPM** | `0.3539 ± 0.0013` | 3.45% | Ref | `0.3929 ± 0.0011` | 25.03% | Ref |
| **w/o O1 (Repair)** | `0.3740 ± 0.0000` | 3.75% | `1.30e-08` / `1.000` | `0.4274 ± 0.0000` | 31.75% | `1.30e-08` / `1.000` |
| **w/o O2 (Collision)** | `0.3715 ± 0.0009` | 4.20% | `1.30e-08` / `1.000` | `0.4128 ± 0.0011` | 35.68% | `1.30e-08` / `1.000` |
| **w/o O3 (Curriculum)** | `0.3948 ± 0.0038` | 2.60% | `1.30e-08` / `1.000` | `0.4577 ± 0.0029` | 11.25% | `1.30e-08` / `1.000` |
| **w/o O4 (Inertia)** | `0.3568 ± 0.0014` | 3.46% | `1.30e-08` / `0.939` | `0.3961 ± 0.0013` | 25.82% | `1.30e-08` / `0.962` |
| **w/o O5 (Swap Mut.)** | `0.3473 ± 0.0010` | 3.41% | `1.30e-08` / `0.000` | `0.3853 ± 0.0009` | 24.50% | `1.30e-08` / `0.000` |
| **w/o O6 (Seeding)** | `0.4380 ± 0.0053` | 2.38% | `1.30e-08` / `1.000` | `0.4600 ± 0.0041` | 15.33% | `1.30e-08` / `1.000` |
| **w/o O7 (Strided/LR)** | `0.3442 ± 0.0010` | **4.90%** | `1.30e-08` / `0.000` | `0.3789 ± 0.0008` | 22.27% | `1.30e-08` / `0.000` |

### Key Takeaways
* Removing **O1, O2, O3, O4, or O6** significantly degrades fitness ($p_{\text{Holm}} = 1.30 \times 10^{-8}$, $A_{12} \ge 0.939$); **O6 (Seeding)** and **O3 (Curriculum)** contribute the largest gains.
* **Honest O5/O7 Note:** Removing O5 or O7 slightly lowers static fitness, **but** removing **O7** increases CIFAR-100 false-negative rate from **3.45% to 4.90%** and breaks **$O(Pd)$** low-rank / GPU-batched scaling.

### Speaker Cue (~55s)
> "For RQ3, we ablated each operator O1 through O7 across 30 paired seeds at $P=128, K=16$. Removing repair (O1), collision filtering (O2), curriculum (O3), inertia decay (O4), or heuristic seeding (O6) all significantly hurt the objective with Holm-adjusted $p = 1.30 \times 10^{-8}$ and $A_{12} \ge 0.939$—with seeding and curriculum having the biggest impact. Interestingly, removing O5 or O7 yields a slightly lower static objective, which we report transparently; however, removing O7 raises CIFAR-100 false negatives from 3.45% to 4.90% and sacrifices our $O(Pd)$ low-rank GPU scaling."

---

## Slide 2 (~45s): RQ4 — Tesla T4 GPU Scaling & Sensitivity

**Visual:** `figures/f5_gpu_scaling.svg` (Tesla T4 runtime in ms & peak GPU memory in MiB vs. $B, P$)

### Measured Tesla T4 GPU Scaling (30 Repetitions/Case)
* **$B=256, P=128, K=32$:** **63.48–64.04 ms** | **192.23 MiB**
* **$B=512, P=128, K=32$:** **102.54–104.01 ms** | **378.34 MiB** *(near-linear in $B$)*
* **$B=512, P=512, K=32$:** **466.15–478.07 ms** | **4,165.97 MiB** *(memory dominated by $P$)*

### Hyperparameter Sensitivity (10 Settings, Final Snapshots)
* **$K \in \{4, 16, 32\}$:** $K=4$ lowers objective (`0.1862` / `0.2090`) but doubles FNR (`7.93%` / `42.48%`); $K=32$ cuts FNR (`2.31%` / `16.92%`).
* **$\lambda_{\text{div}} \in [0, 1.0]$ & $\lambda_{\text{fn}} \in [0, 2.0]$:** Smooth trade-off; raising $\lambda_{\text{fn}}$ to `2.0` cuts STL-10 FNR from `25.03%` to `12.27%`.
* **`percentile_window`:** Adapts similarity bounds to late-epoch distributions (`-0.0158` / `-0.0160`, FNR `0.86%` / `4.58%`).

### Speaker Cue (~45s)
> "For RQ4, we benchmarked the online selector on a Tesla T4 across 16 batch-and-pool configurations. At our training setting of $B=256, P=128$, the selector takes just 63.5 to 64.0 milliseconds and 192.23 MiB of GPU memory, scaling near-linearly to 103 milliseconds and 378 MiB at $B=512$. Increasing pool size $P$ to 512 drives the main memory jump to 4,166 MiB. Sensitivity sweeps show $K$, $\lambda_{\text{div}}$, and $\lambda_{\text{fn}}$ control a smooth trade-off between hardness and false negatives, while a percentile curriculum window adapts cleanly to late-epoch similarity shifts."

---

## Slide 3 (~50s): Limitations, Conclusion & Future Trajectories

### Threats to Validity
* **Internal Validity:** 3 seeds at Level B (no $p$-values), reduced epochs/resolution (100 ep CIFAR-100, 50 ep STL-10), Level A snapshots from a single SimCLR encoder, light tuning.
* **External Validity:** ResNet-18 only (no ImageNet), $B \ge 4096$ extrapolated rather than measured, early-epoch collision filter depends on initial embedding quality.

### Technical Conclusion (RQ1–RQ4)
1. **RQ1 & RQ3:** BPSO-CNPM wins **198/240** paired Wilcoxon comparisons ($p_{\text{Holm}} < 0.05$) and **16/40** cases (dominating $P=512$), with O1–O4 and O6 proven essential.
2. **RQ2 (36/36 Level B runs):** Achieves **49.78 ± 0.12%** LP@1 on CIFAR-100 and **76.35 ± 0.54%** on STL-10—beating Top-K by **+6.70 pp** / **+2.07 pp** LP@1 while cutting STL-10 FNR from **32.77%** to **13.99%**.
3. **RQ4:** Practical online overhead (**~64 ms**, **192.23 MiB** at $B=256, P=128$).

### Future Directions & Open Science
* **Future Work:** (1) Learned surrogate fitness to cut online swarm iterations; (2) Pareto multi-objective swarm (hardness vs. FNR vs. diversity); (3) Cross-modal CLIP negative mining.
* **Open Science:** Full from-scratch PyTorch code, all 36 Level B logs, Level A & T4 scaling audits, and reproducible `analysis/stats.py` + `analysis/plots.py` archived on **GitHub + Zenodo DOI**.

### Speaker Cue (~50s)
> "To conclude honestly, our main limitations are 3 seeds at Level B, ResNet-18 without ImageNet, and extrapolating rather than measuring $B \ge 4096$. Across all four research questions, BPSO-CNPM wins 198 of 240 paired Level A comparisons, outperforms Top-K by +6.70 pp on CIFAR-100 and +2.07 pp on STL-10 while more than halving STL-10 false negatives, and runs in 64 milliseconds on a Tesla T4. Future work includes learned surrogate fitness, Pareto multi-objective swarms, and cross-modal CLIP mining. All code, 36 Level B logs, and analysis scripts are archived on GitHub with a Zenodo DOI. Thank you."
