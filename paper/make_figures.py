#!/usr/bin/env python3
"""Build every figure of the note from COMMITTED result JSON files (CPU only, no model is loaded).

Inputs (paths relative to lines/LOCAL-FT, all tracked in git):
  results/d1/score.json            D1 envelope, q5 at cap 256 (ledger E311)
  results/d3/verdict.json          D3: Arm A / Arm B (self-distillation) on q5 (E325)
  results/d3b/verdict.json         D3b: A re-evaluated, K05, K10 on q5b (E327)
  results/d3c/verdict.json         D3c: seed-2 A2 / K2 on q5d (E331)
  r1_step0/out/step0_results.json  R1 Step 0, EXPLORATORY (E329)
Outputs: figs/*.pdf (git-ignored; regenerate with `python3 make_figures.py`).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LINE = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)


PREVIEW = os.environ.get("PREVIEW_DIR")  # optional PNG previews for a visual check


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    if PREVIEW:
        fig.savefig(os.path.join(PREVIEW, name + ".png"), dpi=130)
    plt.close(fig)


def load(rel):
    with open(os.path.join(LINE, rel)) as f:
        return json.load(f)


# Palette: reference categorical slots (blue, orange, aqua) + neutral gray for the base;
# the two KL doses are one blue hue stepped light (lambda 0.5) -> dark (lambda 1.0).
GRAY = "#8a8984"
ORANGE = "#eb6834"   # unanchored recipe (A, A2, D1)
AQUA = "#1baf7a"     # self-distillation mix (B)
BLUE_L = "#8db4ea"   # K05
BLUE = "#2a78d6"     # K10 / K2
INK = "#0b0b0b"
INK2 = "#52514e"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})

d1 = load("results/d1/score.json")
d3 = load("results/d3/verdict.json")
d3b = load("results/d3b/verdict.json")
d3c = load("results/d3c/verdict.json")
s0 = load("r1_step0/out/step0_results.json")


# ---------------------------------------------------------------- Fig. 1: D1 (E311)
def fig_d1():
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.3))
    ax = axs[0]
    for arm, col, lab in (("lr0.0001", ORANGE, "LR 1e-4"), ("lr0.0004", GRAY, "LR 4e-4")):
        pa = d1["per_arm"][arm]
        ks = sorted(pa, key=float)
        x = [float(k) for k in ks]
        y = [pa[k]["gain"] for k in ks]
        lo = [pa[k]["gain"] - pa[k]["ci"][0] for k in ks]
        hi = [pa[k]["ci"][1] - pa[k]["gain"] for k in ks]
        ax.errorbar(x, y, yerr=[lo, hi], color=col, marker="o", ms=4, lw=1.6, capsize=2, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.25, 0.5, 1, 2, 4])
    ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
    ax.set_xlabel("training tokens (M)")
    ax.set_ylabel("q1 gain (nats/char vs base)")
    ax.set_title("(a) held-out NLL keeps improving")
    ax.legend(frameon=False, loc="lower right")

    ax = axs[1]
    labels, vals, cols = ["base"], [d1["base_gates"]["q5_loop"]], [GRAY]
    for arm, col, tag in (("lr0.0001", ORANGE, "1e-4"), ("lr0.0004", "#b9b8b2", "4e-4")):
        for k in ("0.5", "1", "4"):
            g = d1["per_arm"][arm][k]["gates"]
            labels.append(f"{tag}\n{k}M")
            vals.append(g["q5_loop"])
            cols.append(col)
    xs = range(len(vals))
    ax.bar(xs, [100 * v for v in vals], color=cols, width=0.7, edgecolor="white", linewidth=1)
    for x, v in zip(xs, vals):
        ax.text(x, 100 * v + 1.5, f"{100*v:.0f}" if v >= 0.01 else f"{100*v:.1f}", ha="center", va="bottom",
                fontsize=6.5, color=INK)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, fontsize=6.3)
    ax.set_ylabel("greedy loop rate (%)")
    ax.set_ylim(0, 85)
    ax.set_title("(b) greedy loop rate, cap 256")
    fig.tight_layout()
    save(fig, "fig1_d1")


# ---------------------------------------------------------------- Fig. 2: loop counts (E325, E327, E331)
def counts(v, cell, dec):
    if cell == "base":
        return v["base_rp" if dec == "rp" else "base_greedy"]["loop"]
    c = v["cells"][cell]
    return c["q5_gate"]["arm"]["loop"] if dec == "rp" else c["greedy"]["loop"]


GROUPS = [
    ("D3 (q5)", d3, [("base", "base", GRAY), ("A_4M", "A", ORANGE), ("B_4M", "B (SD)", AQUA)]),
    ("D3b (q5b)", d3b, [("base", "base", GRAY), ("A_4M", "A", ORANGE), ("K05_4M", "K05", BLUE_L),
                        ("K10_4M", "K10", BLUE)]),
    ("D3c, seed 2 (q5d)", d3c, [("base", "base", GRAY), ("A2_4M", "A2", ORANGE), ("K2_4M", "K2", BLUE)]),
]


def fig_loops():
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for ax, dec, title, top in ((axs[0], "rp", "(a) repetition penalty 1.1 (gated decoding)", 18),
                                (axs[1], "greedy", "(b) greedy (reported, no gate)", 160)):
        x = 0
        ticks, tlabels, centers = [], [], []
        for gname, v, cells in GROUPS:
            start = x
            for cell, lab, col in cells:
                n = counts(v, cell, dec)
                ax.bar(x, n, color=col, width=0.8, edgecolor="white", linewidth=1)
                ax.text(x, n + top * 0.015, str(n), ha="center", va="bottom", fontsize=6.3, color=INK)
                ticks.append(x)
                tlabels.append(lab)
                x += 1
            centers.append(((start + x - 1) / 2, gname))
            x += 0.8
        ax.set_xticks(ticks)
        ax.set_xticklabels(tlabels, fontsize=6.3, rotation=0)
        ax.set_ylim(0, top)
        if dec == "rp":
            ax.set_yticks(range(0, top + 1, 3))
        ax.set_ylabel("looping generations / 200")
        ax.set_title(title)
        for cx, gname in centers:
            ax.text(cx, -top * 0.17, gname, ha="center", va="top", fontsize=6.5, color=INK2)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.24)
    save(fig, "fig2_loops")


# ---------------------------------------------------------------- Fig. 3: fit vs loop excess
def fig_tradeoff():
    pts = [
        (d3, "A_1M", "A 1M", ORANGE, "s"), (d3, "A_4M", "A 4M", ORANGE, "o"),
        (d3, "B_1M", "B 1M", AQUA, "s"), (d3, "B_4M", "B 4M", AQUA, "o"),
        (d3b, "A_4M", "A 4M (q5b)", ORANGE, "D"), (d3b, "K05_4M", "K05", BLUE_L, "o"),
        (d3b, "K10_4M", "K10", BLUE, "o"),
        (d3c, "A2_4M", "A2", ORANGE, "^"), (d3c, "K2_4M", "K2", BLUE, "^"),
    ]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.axhspan(-3, 5, color="#eef4fb", zorder=0)
    ax.axhline(5, color=INK2, lw=0.8, ls="--")
    ax.text(0.0505, 5.6, "gate: loop excess <= +5", fontsize=6.3, color=INK2)
    offs = {"A 1M": (5, 2), "A 4M": (7, -12), "B 1M": (5, -1), "B 4M": (5, -1), "A 4M (q5b)": (7, 2),
            "K05": (-24, -3), "K10": (-20, 1), "A2": (7, -3), "K2": (5, -8)}
    for v, cell, lab, col, mk in pts:
        c = v["cells"][cell]
        lp = c["q5_gate"]["loop"]
        ax.errorbar(c["gain"], lp["point"], yerr=[[lp["point"] - lp["lo"]], [lp["hi"] - lp["point"]]],
                    color=col, marker=mk, ms=5, lw=1.1, capsize=2, mec="white", mew=0.8)
        ax.annotate(lab, (c["gain"], lp["point"]), xytext=offs.get(lab, (4, 2)), textcoords="offset points",
                    fontsize=6.3, color=INK)
    ax.set_xlabel("q1 gain (nats/char vs base)")
    ax.set_ylabel("rp loop excess over base / 200")
    ax.set_xlim(0.05, 0.088)
    ax.set_ylim(-3, 33)
    fig.tight_layout()
    save(fig, "fig3_tradeoff")


# ---------------------------------------------------------------- Fig. 4: Step 0 (EXPLORATORY, E329)
def fig_step0():
    m1, m3, m4 = s0["M1"], s0["M3"], s0["M4"]
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.2))
    ax = axs[0]
    ls = sorted(m1["per_layer"], key=int)
    ax.plot([int(l) for l in ls], [m1["per_layer"][l]["auc_test"] for l in ls], marker="o", color=BLUE, lw=1.6,
            ms=4)
    ax.axhline(0.75, color=INK2, lw=0.8, ls="--")
    ax.text(6, 0.76, "kill line 0.75", fontsize=6.3, color=INK2)
    ax.set_ylim(0.7, 1.0)
    ax.set_xlabel("layer")
    ax.set_ylabel("test AUC, loop vs productive")
    ax.set_title("(a) one loop direction")

    ax = axs[1]
    act = m3["activation_shift_on_base_rp_texts"]
    dirs = [("uSFT_l*", "u_SFT\nlayer 9"), ("uTHINK15", "u_THINK\nlayer 15"), ("uTHINK19", "u_THINK\nlayer 19")]
    arms = [("A", ORANGE), ("K05", BLUE_L), ("K10", BLUE)]
    w = 0.26
    for j, (arm, col) in enumerate(arms):
        ys = []
        for key, _ in dirs:
            a = act[key]
            ys.append(100 * a[f"shift_{arm}_vs_base"] / a["loop_minus_prod_separation_DEV"])
        ax.bar([i + (j - 1) * w for i in range(3)], ys, width=w, color=col, edgecolor="white", linewidth=0.8,
               label=arm)
    ax.set_xticks(range(3))
    ax.set_xticklabels([lab for _, lab in dirs], fontsize=6.3)
    ax.set_ylabel("drift toward loop side\n(% of loop-productive gap)")
    ax.set_title("(b) adapters drift productive states")
    ax.legend(frameon=False, fontsize=6.3, loc="upper left")

    ax = axs[2]
    ent = m4["entry_hazard_per_1k"]["greedy"]
    ex = m4["tf"]["exit_hazard_per_cycle"]
    names = ["base", "A", "K05", "K10"]
    cols = [GRAY, ORANGE, BLUE_L, BLUE]
    for n, col in zip(names, cols):
        ax.scatter(ent[n], ex[n], s=34, color=col, edgecolor="white", linewidth=0.8, zorder=3)
        ax.annotate(n, (ent[n], ex[n]), xytext=(4, 3), textcoords="offset points", fontsize=6.5)
    ax.set_xlabel("entry hazard / 1k tokens (greedy)")
    ax.set_ylabel("TF exit hazard / cycle")
    ax.set_xlim(-0.2, 4.4)
    ax.set_ylim(0.29, 0.38)
    ax.set_title("(c) entry vs teacher-forced exit")
    fig.tight_layout()
    save(fig, "fig4_step0")


if __name__ == "__main__":
    fig_d1()
    fig_loops()
    fig_tradeoff()
    fig_step0()
    print("wrote", sorted(os.listdir(OUT)))
