"""Score a finished D1 run against the frozen lines in prereg.json. usage: python -I d1_score.py RUN_DIR OUT_JSON
No thresholds are chosen here; everything comes from prereg.json."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import ft_lib as L

P = L.PREREG
G = P["gates"]
ACC = ["belebele_th", "xcopa_th", "xnli_th", "belebele_en", "mmlu_1000"]


def jl(p):
    return json.load(open(p))


def gate_vector(run, tag):
    d = os.path.join(run, "eval", tag)
    v = {a: jl(os.path.join(d, a + ".json"))["acc"] for a in ACC}
    v["alpaca_nll"] = L.q1_scalar(jl(os.path.join(d, "alpaca.json")))
    g = jl(os.path.join(d, "q5.json"))["gens"]
    v["q5_thai_ratio"] = float(np.mean([x["thai_ratio"] for x in g]))
    v["q5_loop"] = float(np.mean([x["loop"] for x in g]))
    v["q5_hit_limit"] = float(np.mean([x["hit_limit"] for x in g]))
    return v


def gate_check(v, b):
    """v, b: gate vectors (checkpoint, base). Returns dict of per-gate booleans (True = passes)."""
    out = {a: (v[a] - b[a]) * 100 >= -G["accuracy_drop_max_pp"] for a in ACC}
    out["alpaca_nll"] = v["alpaca_nll"] - b["alpaca_nll"] <= G["q4_nll_rise_max_nats_per_char"]
    out["q5_loop"] = (v["q5_loop"] - b["q5_loop"]) * 100 <= G["q5_loop_rate_max_rise_pp"]
    out["q5_hit_limit"] = (v["q5_hit_limit"] - b["q5_hit_limit"]) * 100 <= G["q5_hit_limit_max_rise_pp"]
    out["q5_thai_ratio"] = b["q5_thai_ratio"] - v["q5_thai_ratio"] <= G["q5_thai_ratio_max_drop"]
    return out


def score(run, ckpts=None, gate_ckpts=None, lrs=None, g05=0.5, g1M=1):
    T = P["training"]
    ckpts = ckpts or T["checkpoints_M_tokens"]; gate_ckpts = gate_ckpts or T["gate_checkpoints_M_tokens"]
    lrs = lrs or T["learning_rates"]
    base_q1 = jl(os.path.join(run, "eval", "base", "q1.json"))
    n = len(base_q1["ok"])
    bidx = L.boot_idx(n, P["bootstrap"]["B"], P["bootstrap"]["seed"])
    bq = L.q1_boot(base_q1, bidx); b_pt = L.q1_scalar(base_q1)
    base_gate = gate_vector(run, "base")
    arms = {}
    for lr in lrs:
        arm = f"lr{lr:g}"; arms[arm] = {}
        for k, m in enumerate(ckpts):
            d = os.path.join(run, "arms", arm, f"ckpt_{k}")
            r = jl(os.path.join(run, "eval", arm, f"ckpt_{k}", "q1.json")); meta = jl(os.path.join(d, "meta.json"))
            e = dict(q1=L.q1_scalar(r), gain=b_pt - L.q1_scalar(r), gain_boot=bq - L.q1_boot(r, bidx),
                     train_seconds=meta["train_seconds"], real_tokens=meta["real_tokens"], step=meta["step"])
            if m in gate_ckpts:
                e["gates"] = gate_vector(run, f"{arm}/ckpt_{k}"); e["gate_pass"] = gate_check(e["gates"], base_gate)
            arms[arm][m] = e
    idx = {m: i for i, m in enumerate(ckpts)}
    # envelope (max over arms), point and per bootstrap resample
    env_pt, env_boot, env_arm = {}, {}, {}
    for m in ckpts:
        pts = {a: arms[a][m]["gain"] for a in arms}
        env_arm[m] = max(pts, key=pts.get); env_pt[m] = pts[env_arm[m]]
        env_boot[m] = np.max(np.stack([arms[a][m]["gain_boot"] for a in arms]), axis=0)
    lo = lambda x: float(np.percentile(x, 2.5)); hi = lambda x: float(np.percentile(x, 97.5))
    last = max(ckpts)
    out = dict(base_q1=b_pt, base_gates=base_gate, n_q1_rows=int(np.sum(base_q1["ok"])), bootstrap=P["bootstrap"])
    out["envelope"] = {str(m): dict(gain=env_pt[m], arm=env_arm[m], ci=[lo(env_boot[m]), hi(env_boot[m])],
                                    train_seconds=arms[env_arm[m]][m]["train_seconds"]) for m in ckpts}
    out["per_arm"] = {a: {str(m): dict(q1=arms[a][m]["q1"], gain=arms[a][m]["gain"],
                                       ci=[lo(arms[a][m]["gain_boot"]), hi(arms[a][m]["gain_boot"])],
                                       train_seconds=arms[a][m]["train_seconds"], real_tokens=arms[a][m]["real_tokens"],
                                       gates=arms[a][m].get("gates"), gate_pass=arms[a][m].get("gate_pass")) for m in ckpts}
                       for a in arms}
    # ---- line 1: saturates early
    ratio_pt = env_pt[g05] / env_pt[last]
    ratio_boot = env_boot[g05] / env_boot[last]
    gates_ok = all(all(arms[env_arm[m]][m]["gate_pass"].values()) for m in (g05, last))
    sat = dict(ratio_point=ratio_pt, ratio_lower=lo(ratio_boot), ratio_ci=[lo(ratio_boot), hi(ratio_boot)], gates_ok=gates_ok,
               verdict="HOLDS" if (env_pt[last] > 0 and ratio_pt >= 0.95 and lo(ratio_boot) >= 0.90 and gates_ok) else "DOES NOT HOLD")
    out["line_saturates_early"] = sat
    # sensitivity: per arm
    sat["per_arm_sensitivity"] = {a: dict(ratio_point=arms[a][g05]["gain"] / arms[a][last]["gain"],
                                          ratio_lower=lo(arms[a][g05]["gain_boot"] / arms[a][last]["gain_boot"])) for a in arms}
    # ---- line 2: T binds
    r = env_pt[last] / env_pt[g1M]
    rb = env_boot[last] / env_boot[g1M]
    out["line_T_binds"] = dict(ratio_point=r, ratio_ci=[lo(rb), hi(rb)], verdict="HOLDS" if (env_pt[g1M] > 0 and r >= 1.25) else "DOES NOT HOLD",
                               per_arm={a: arms[a][last]["gain"] / arms[a][g1M]["gain"] for a in arms})
    # ---- T_sat
    thr = 0.95 * env_pt[last]
    tsat = next(m for m in sorted(ckpts) if env_pt[m] >= thr)
    out["T_sat"] = dict(M_tokens=tsat, train_seconds=arms[env_arm[tsat]][tsat]["train_seconds"], threshold_gain=thr,
                        right_censored=bool(tsat == last), arm=env_arm[tsat])
    # ---- deliverable
    cands = []
    for a in arms:
        for m in gate_ckpts:
            e = arms[a][m]
            cands.append(dict(arm=a, M=m, q1=e["q1"], gain=e["gain"], gain_lo=lo(e["gain_boot"]), gate_pass=e["gate_pass"],
                              all_pass=all(e["gate_pass"].values())))
    ok = [c for c in cands if c["all_pass"]]
    best = min(ok, key=lambda c: c["q1"]) if ok else None
    out["deliverable"] = dict(candidates=cands, best=best,
                              verdict=("PASS" if best and best["gain_lo"] > 0 else "FAIL (fall back to Qwen2.5-1.5B-Instruct)"))
    # best unconstrained checkpoint (info only)
    return out


if __name__ == "__main__":
    s = score(sys.argv[1])
    json.dump(s, open(sys.argv[2], "w"), indent=1, default=float)
    print(json.dumps({k: s[k] for k in ("line_saturates_early", "line_T_binds", "T_sat")}, indent=1, default=float))
    print("deliverable", s["deliverable"]["verdict"], s["deliverable"]["best"])
