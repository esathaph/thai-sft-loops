"""LOCAL-FT D3c: seed-2 replication of D3b (Arm A vs K10 = lambda 1.0 KL-to-base), new data order (seed 2) and LoRA init (seed 1),
evaluated on a fresh q5d draw. Shared logic only: the q5d draw, the pooled seed-1 + seed-2 factor, the outcome label. Frozen D3/D3b/D1
code is IMPORTED, never modified: d3_lib (q5 gate, gates, factor zone, paired bootstrap), d3b_lib (draw rule, factor zone KL,
KL cost, retained fraction), ft_lib. Constants come from ../prereg_d3c.json; the D3 gates come from the frozen ../prereg_d3.json."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import d3_lib as D3
import d3b_lib as B

LINE = D3.LINE
P3C = json.load(open(os.environ.get("D3C_PREREG", os.path.join(LINE, "prereg_d3c.json"))))
DEFAULT_OUT = os.path.join(LINE, "results", "d3c")
D3B_OUT = B.DEFAULT_OUT                      # frozen D3b results: read-only (seed-1 q5b files, q5b/q5c lists)
ARMS = dict(P3C["arms"]["lambdas"])          # {"A2": 0.0, "K2": 1.0}
G3 = D3.G3


def make_q5d(tr_instr, te_instr, te_input, d1sp, previous_q5, sd_user_texts, n, seed):
    """Fresh q5d: the D3b q5 rule (d3b_lib.make_q5_d3b) with every previous q5 set (D3 q5, q5b, q5c) excluded by index and text."""
    return B.make_q5_d3b(tr_instr, te_instr, te_input, d1sp, list(previous_q5), sd_user_texts, n, seed)


def plan_sha(plan):
    import hashlib
    return hashlib.sha256(json.dumps(plan).encode()).hexdigest()


def pooled_factor(a1, k1, a2, k2, B_=None, seed=None):
    """Seed-1 + seed-2 factor: F = [loop(A1) - loop(K10)] on q5b + [loop(A2) - loop(K2)] on q5d. The two prompt sets differ, so each
    bootstrap draw resamples the q5b prompts and the q5d prompts independently (paired within each set) and sums. 0/1 flag lists."""
    bc = D3.P3["bootstrap"]["q5_counts"]
    B_ = bc["B"] if B_ is None else B_; seed = bc["seed"] if seed is None else seed
    d1 = np.asarray(a1, np.int64) - np.asarray(k1, np.int64); d2 = np.asarray(a2, np.int64) - np.asarray(k2, np.int64)
    rng = np.random.default_rng(seed)
    i1 = rng.integers(0, len(d1), size=(B_, len(d1))); i2 = rng.integers(0, len(d2), size=(B_, len(d2)))
    boot = d1[i1].sum(1) + d2[i2].sum(1)
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return dict(point=int(d1.sum() + d2.sum()), lo=lo, hi=hi, seed1_point=int(d1.sum()), seed2_point=int(d2.sum()), n=len(d1) + len(d2),
                zone="KL-BETTER" if lo > 0 else ("A-BETTER" if hi < 0 else "INCONCLUSIVE"))


def outcome_label(base_rp_loop, complete, status_k2, f2, pooled):
    """First match wins (prereg_d3c outcome_labels). f2 = d3b_lib.factor_zone_kl(A2, K2) on q5d; pooled = pooled_factor(...)."""
    if base_rp_loop is not None and base_rp_loop > G3["base_invalid_rp_loops"]:
        return "INVALID-BASE"
    if not complete:
        return "INCOMPLETE"
    if status_k2 == "PASS" and f2["zone"] == "KL-BETTER":
        return "REPLICATED"
    if f2["point"] <= 0:
        return "NOT-REPLICATED"
    if pooled["lo"] > 0:
        return "WEAKER"
    return "INCONCLUSIVE"


def counts_as_replication(label):
    """Only REPLICATED turns E327's KL-FIXES-1SEED into KL-FIXES-2SEED. WEAKER is reported as weaker support; INCONCLUSIVE never passes."""
    return label == "REPLICATED"


def label_after(label):
    return {"REPLICATED": "KL-FIXES-2SEED", "WEAKER": "KL-FIXES-1SEED-WEAKER-AT-SEED-2", "NOT-REPLICATED": "KL-FIXES-1SEED-NOT-REPLICATED",
            "INCONCLUSIVE": "KL-FIXES-1SEED (seed 2 inconclusive)"}.get(label, "KL-FIXES-1SEED (seed 2 " + label + ")")
