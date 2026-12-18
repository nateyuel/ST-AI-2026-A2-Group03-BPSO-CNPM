#!/usr/bin/env python3
"""Fig. 3: vector diagram of the Section 3 walkthrough (values from tab:walkthrough)."""
from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Wedge
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "figures" / "vector_walkthrough.pdf"

theta = np.radians([0, 30, 60, 90, 120])
cand = np.stack([np.cos(theta), np.sin(theta)], axis=1)
anchor = np.array([1.0, 0.0])
S = cand @ anchor
masked = [True, False, False, False, False]
sig = {1: [0.500, 0.460, 0.829, 0.254, 0.416], 2: [0.520, 0.560, 0.480, 0.840, 0.160]}
K, LOW, HIGH = 2, 0.2, 0.5


def top_k(values):
    allowed = [j for j in range(5) if not masked[j]]
    return sorted(sorted(allowed, key=lambda j: -values[j])[:K])


sel = {m: top_k(sig[m]) for m in (1, 2)}
assert sel[1] == [1, 2] and sel[2] == [1, 3]

RED, BLUE, AMBER = "#c0392b", "#1f4e9c", "#f0c75e"
GREEN1, GREEN2, GREY = "#1b7f3b", "#7cc47f", "#bdbdbd"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8.5, "font.family": "DejaVu Sans", "axes.titlesize": 9})

fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.45))
for ax in axes:
    ax.set_box_aspect(1)

# (a)
ax = axes[0]
arc = np.linspace(-0.05, math.radians(130), 200)
ax.plot(np.cos(arc), np.sin(arc), color="#d0d0d0", lw=0.8, zorder=0)
ax.add_patch(Wedge((0, 0), 1.0, math.degrees(math.acos(HIGH)), math.degrees(math.acos(LOW)),
                   color=AMBER, alpha=0.55, lw=0, zorder=0))
ax.annotate("", xy=anchor, xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.4, mutation_scale=13))
ax.text(0.5, -0.09, r"anchor $z_i$", color=BLUE, ha="center", va="top")
for j in range(5):
    x, y = cand[j]
    color = RED if masked[j] else GREEN1 if j in sel[1] else "#7f7f7f"
    style = (0, (3, 2)) if masked[j] else "-"
    dy = 0.06 if j == 0 else 0.0
    ax.annotate("", xy=(x, y + dy), xytext=(0, dy),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, ls=style, mutation_scale=11))
    lx, ly = (1.07, 0.10) if j == 0 else (1.16 * x, 1.16 * y)
    ha = "left" if j == 0 else "center"
    ax.text(lx, ly, f"{j + 1}: {S[j]:.2f}".replace("-", "−"), color=color, ha=ha, va="center", fontsize=8.5)
ax.set_xlim(-0.80, 1.45)
ax.set_ylim(-0.62, 1.63)
ax.axis("off")
ax.set_title(r"(a) Candidates $j$ and $S_{ij}=z_i^\top z_j$")

# (b)
ax = axes[1]
Q = np.vstack([anchor, cand])
G = Q @ Q.T
edges = np.arange(-0.5, 6)
ax.pcolormesh(edges, edges, G, cmap="RdBu_r", vmin=-1, vmax=1, edgecolors="face", linewidth=0.2)
ax.invert_yaxis()
names = [r"$i$", "1", "2", "3", "4", "5"]
ax.set_xticks(range(6), names)
ax.set_yticks(range(6), names)
ax.tick_params(length=0)
for r in range(6):
    for c in range(6):
        ax.text(c, r, f"{G[r, c]:.2f}".replace("-", "−"), ha="center", va="center", fontsize=7,
                color="white" if abs(G[r, c]) > 0.6 else "black")
ax.add_patch(plt.Rectangle((0.5, -0.5), 5, 1, fill=False, ec=BLUE, lw=1.8))
ax.set_title(r"(b) Local Gram matrix, size $(P{+}1)\times(P{+}1)$")

# (c)
ax = axes[2]
x = np.arange(5)
w = 0.36
for m, dx, green in ((1, -w / 2, GREEN1), (2, w / 2, GREEN2)):
    for j in range(5):
        if masked[j]:
            kw = dict(color="white", edgecolor=RED, hatch="////")
        elif j in sel[m]:
            kw = dict(color=green, edgecolor="black")
        else:
            kw = dict(color=GREY, edgecolor="#707070")
        ax.bar(x[j] + dx, sig[m][j], width=w, lw=0.7, **kw)
ax.set_xticks(x, [str(j + 1) for j in range(5)])
ax.set_xlabel("candidate $j$ (left: particle 1, right: particle 2)")
ax.set_ylabel(r"$\sigma(v'_{mj})$")
ax.set_ylim(0, 1)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title(f"(c) Repair keeps the top $K={K}$ unmasked")

handles = [
    Patch(facecolor="white", edgecolor=RED, hatch="////", label=r"masked ($S>\delta_S$ or $c>\delta$)"),
    Patch(color=GREEN1, label=r"particle 1 selects $\{2,3\}$"),
    Patch(color=GREEN2, label=r"particle 2 selects $\{2,4\}$"),
    Patch(color=GREY, label="not selected"),
    Patch(color=AMBER, alpha=0.55, label=r"window $\mathcal{W}(1)=[0.2,0.5]$"),
]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8,
           handlelength=1.6, columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(left=0.02, right=0.99, top=0.90, bottom=0.20, wspace=0.28)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=300, bbox_inches="tight", pad_inches=0.04)
print("wrote", OUT)
