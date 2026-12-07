#!/usr/bin/env python3
"""AP-IG 电路可视化（A–E）。

数据：product/results/_analysis/circuit/circuit_base_firstdiff.json
图输出：references/think/figs/fig_circuit_*.{png,svg}
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

DATA = Path("../product/results/_analysis/circuit/circuit_base_firstdiff.json")
OUT = Path("../references/think/figs")
FRAC = 0.10
GRPS = ("D", "Q", "G")
GCOL = {"D": "#d62728", "Q": "#1f77b4", "G": "#2ca02c"}

S = json.load(open(DATA))["scores"]


def arr(mod, kind, grp, L):
    return np.array(S[f"{mod}|{kind}|{L}|{grp}"])


def grid(mod, kind, grp):
    return np.stack([arr(mod, kind, grp, L) for L in range(32)])


def top_set(mod, kind, grp, frac=FRAC):
    M = grid(mod, kind, grp)
    flat = M.ravel(); n = max(1, int(round(frac * flat.size)))
    idx = np.argsort(flat)[-n:]
    return {(int(i // M.shape[1]), int(i % M.shape[1])) for i in idx}


def iou(a, b):
    u = len(a | b)
    return len(a & b) / u if u else 0.0


# ---------------- A: 归因质量热力图（层 × D/Q/G，log10）
def fig_A():
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for r, mod in enumerate(("mm", "um")):
        for c, kind in enumerate(("head", "neuron")):
            ax = axes[r, c]
            M = np.stack([np.array([grid(mod, kind, g)[L].sum() for g in GRPS]) for L in range(32)])
            im = ax.imshow(np.log10(M + 1), aspect="auto", origin="lower",
                           cmap="viridis", extent=(-0.5, 2.5, -0.5, 31.5))
            ax.set_xticks(range(3)); ax.set_xticklabels(list(GRPS))
            ax.set_yticks([0, 8, 16, 24, 31])
            ax.set_title(f"{'IT' if mod=='mm' else 'PT'} / {kind}", fontsize=9)
            if c == 0:
                ax.set_ylabel("layer")
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            cbar.set_label(r"$\log_{10}$ total $|E|$", size=7)
            for t in ax.get_xticklabels():
                t.set_color(GCOL[t.get_text()]); t.set_fontweight("bold")
    fig.suptitle("A: attribution mass by layer x position-group (AP-IG, p=10% circuit source)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "fig_circuit_attrib_heatmap.png", dpi=150)
    fig.savefig(OUT / "fig_circuit_attrib_heatmap.svg")
    plt.close(fig)


# ---------------- B: 逐层电路构成（top-p 组件数）
def fig_B():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, mod in zip(axes, ("mm", "um")):
        for g in GRPS:
            cnt = []
            for L in range(32):
                n = max(1, int(round(FRAC * grid(mod, "neuron", g)[L].size)))
                cnt.append(n)
            setl = [len([i for (LL, i) in top_set(mod, "neuron", g) if LL == L]) for L in range(32)]
            ax.plot(range(32), setl, "-o", ms=2.6, color=GCOL[g], label=g)
        ax.set_title("IT" if mod == "mm" else "PT", fontsize=9)
        ax.set_xlabel("layer"); ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"#neuron in top-{int(FRAC*100)}% circuit")
    axes[0].legend(frameon=False, ncol=3, fontsize=8)
    fig.suptitle("B: circuit composition across layers (neurons, per position group)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "fig_circuit_layer_profile.png", dpi=150)
    fig.savefig(OUT / "fig_circuit_layer_profile.svg")
    plt.close(fig)


# ---------------- C: 逐层 IT-vs-PT IoU
def fig_C():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, kind in zip(axes, ("head", "neuron")):
        for g in GRPS:
            y = [iou(top_set("mm", kind, g) & {(L, i) for (LL, i) in top_set("mm", kind, g) if LL == L},
                     top_set("um", kind, g) & {(L, i) for (LL, i) in top_set("um", kind, g) if LL == L})
                 for L in range(32)]
            ax.plot(range(32), y, "-o", ms=2.4, color=GCOL[g], label=g)
        # 随机基线（同尺寸随机集合）
        ax.axhline(0.0, ls=":", color="gray", lw=1.1, label="random (~0)")
        ax.set_title(kind, fontsize=9); ax.set_xlabel("layer"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("per-layer IT vs PT IoU")
    axes[0].legend(frameon=False, fontsize=8, ncol=4)
    fig.suptitle("C: per-layer circuit overlap between modalities (per position group)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "fig_circuit_layer_iou.png", dpi=150)
    fig.savefig(OUT / "fig_circuit_layer_iou.svg")
    plt.close(fig)


# ---------------- D: head 组件地图（32×32，top-p 描边）
def fig_D():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, mod in zip(axes, ("mm", "um")):
        M = grid(mod, "head", "D")                    # (32层, 32heads)
        im = ax.imshow(np.log10(M + 1), aspect="auto", origin="lower", cmap="Blues")
        top = top_set(mod, "head", "D")
        for (L, h) in top:
            ax.add_patch(Rectangle((h - 0.5, L - 0.5), 1, 1, fill=False,
                                   edgecolor="#d62728", lw=0.9))
        ax.set_title("IT (D group)" if mod == "mm" else "PT (D group)", fontsize=9)
        ax.set_xlabel("head index"); ax.set_ylabel("layer")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).set_label(r"$\log_{10}|E|$", size=7)
    fig.suptitle("D: head-level circuit map (cell = head@layer, red box = in top-10% D circuit)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "fig_circuit_map_head.png", dpi=150)
    fig.savefig(OUT / "fig_circuit_map_head.svg")
    plt.close(fig)


# ---------------- D2: neuron 集中度（累计能量 vs top-N）
def fig_D2():
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    N = 200
    styles = (("mm", "IT", 4, "-"), ("mm", "IT", 28, "--"),
              ("um", "PT", 4, "-"), ("um", "PT", 28, "--"))
    for mod, name, L, ls in styles:
        v = np.sort(grid(mod, "neuron", "D")[L])[::-1]
        c = np.cumsum(v) / v.sum()
        ax.plot(np.arange(1, N + 1), c[:N], ls, color="#1f77b4" if mod == "mm" else "#ff7f0e",
                lw=1.5, label=f"{name} L{L}")
    ax.axhline(0.9, ls=":", color="gray", lw=1)
    ax.set_xlabel("top-N neurons (ranked by |E|)")
    ax.set_ylabel("cumulative fraction of D-group |E|")
    ax.set_title("D2: neuron concentration (how few neurons carry 90% of the mass)", fontsize=10)
    ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_circuit_neuron_conc.png", dpi=150)
    fig.savefig(OUT / "fig_circuit_neuron_conc.svg")
    plt.close(fig)


# ---------------- E: 状态对比（clean-LD + 电路重组）
def fig_E():
    states = ["base", "joint", "maw", "maw_alt"]
    labels = ["Original", "Joint (γ=.5)", "MAW", "MAW+alt"]
    pt = [10.08, 4.37, 4.99, 6.37]      # 来自 §13.1（transfer_1cb 日志）
    it = [8.75, 8.19, 7.71, 7.48]
    iou_pt = [0.0, 0.671, 0.707, 0.735]  # base 无（参照），来自 §13.2
    iou_it = [0.0, 0.893, 0.890, 0.728]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(states)); w = 0.36
    axes[0].bar(x - w / 2, pt, w, color="#1f77b4", label="PT")
    axes[0].bar(x + w / 2, it, w, color="#ff7f0e", label="IT")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("clean-LD (answer margin)"); axes[0].legend(frameon=False)
    axes[0].set_title("fixed-circuit clean-LD"); axes[0].grid(alpha=0.3, axis="y")
    xs = x[1:]
    axes[1].bar(xs - w / 2, iou_pt[1:], w, color="#1f77b4", label="PT IoU")
    axes[1].bar(xs + w / 2, iou_it[1:], w, color="#ff7f0e", label="IT IoU")
    axes[1].set_xticks(xs); axes[1].set_xticklabels(labels[1:], fontsize=8)
    axes[1].set_ylabel("re-discovered vs base circuit IoU"); axes[1].set_ylim(0.5, 1.0)
    axes[1].legend(frameon=False); axes[1].set_title("circuit reorganization (lower = more)")
    axes[1].grid(alpha=0.3, axis="y")
    fig.suptitle("E: cross-modal impact and circuit reorganization across states", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "fig_circuit_states.png", dpi=150)
    fig.savefig(OUT / "fig_circuit_states.svg")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_A(); fig_B(); fig_C(); fig_D(); fig_D2(); fig_E()
    print("saved fig_circuit_{attrib_heatmap,layer_profile,layer_iou,map_head,neuron_conc,states}")
