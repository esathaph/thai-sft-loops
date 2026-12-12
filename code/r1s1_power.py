"""LOCAL-FT R1 Step 1 (DRAFT): power of the pre-registered loop-count contrasts, computed from the D3b q5b files (CPU only).
usage: python r1s1_power.py [--S 2000] [--seed 0] [--out ../r1_step1/power_r1s1.json] [--check-bootstrap]
Model (stated in PREREG_R1S1 sec. 6). Prompts of a fresh set are drawn with replacement from the 200 q5b prompts, keeping the joint
(base, A, K10) loop flags of each prompt (D3b files, decoding greedy or rp 1.1). An edited arm E is an "A-like redraw" of A's flags
(each prompt keeps A's flag with probability q, otherwise a fresh Bernoulli(p_A)) followed by uniform thinning of its loops so that
E[loops_E] = loops_A - r (loops_A - loops_base). The matched random arm R is an independent A-like redraw (same q, no thinning).
K10 + edit = K10-like redraw thinned by r of K10's excess. q = 0 is the pessimistic case (no prompt-level concordance beyond the
marginal rate); q = 0.2 is about what A vs K05 shows on q5b greedy (82 shared loops vs 73 expected under independence).
Interval of a paired count difference: point +- z sqrt(n var(d_i)) (the large-n form of the percentile paired bootstrap the
prereg uses; --check-bootstrap compares both on one cell). Primary contrasts use z(0.9875) = 2.241 (97.5% interval, Bonferroni for
two primaries); secondary ones z = 1.960. Power = share of simulated studies whose interval excludes 0 in the predicted direction
(two-sided for edit vs K10: any non-INCONCLUSIVE zone, direction reported). Exploratory input: the D3b files are known results."""
import os, sys, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LINE = os.path.normpath(os.path.join(HERE, ".."))
D3B = os.path.join(LINE, "results", "d3b", "eval")
Z_PRIMARY, Z_SECONDARY = 2.241, 1.960


def load_flags(d3b=D3B):
    out = {}
    for dec in ("greedy", "rp"):
        for tag, m in (("base", "base"), ("A", "A_4M"), ("K10", "K10_4M")):
            g = json.load(open(os.path.join(d3b, m, f"q5_{dec}.json")))
            out[(tag, dec)] = np.array([bool(x["loop"]) for x in g["gens"]], np.int8)
    return out


def redraw(src, p, q, rng):
    """A-like redraw of 0/1 flags (S, n): keep src with prob q, else Bernoulli(p)."""
    keep = rng.random(src.shape) < q
    return np.where(keep, src, (rng.random(src.shape) < p).astype(np.int8)).astype(np.int8)


def thin(x, keep_p, rng):
    return (x * (rng.random(x.shape) < keep_p)).astype(np.int8)


def interval(d, z):
    """d: (S, n) per-prompt differences in {-1, 0, 1}. Returns point, lo, hi of the summed difference (normal form)."""
    n = d.shape[1]
    pt = d.sum(1).astype(float)
    sd = np.sqrt(n * d.var(1))
    return pt, pt - z * sd, pt + z * sd


def frac_ci(a, e, b, z):
    """Delta-method interval of f = (sum a - sum e) / (sum a - sum b), prompts paired (per simulated study)."""
    n = a.shape[1]
    num, den = (a - e).astype(float), (a - b).astype(float)
    N, D = num.sum(1), den.sum(1)
    f = np.where(D > 0, N / np.maximum(D, 1e-9), np.nan)
    resid = num - f[:, None] * den
    se = np.sqrt(n * resid.var(1)) / np.maximum(D, 1e-9)
    return f, f - z * se, f + z * se


def simulate(F, dec, n, r, q, S, seed):
    rng = np.random.default_rng(seed)
    b0, a0, k0 = F[("base", dec)], F[("A", dec)], F[("K10", dec)]
    pB, pA, pK = b0.mean(), a0.mean(), k0.mean()
    idx = rng.integers(0, len(a0), size=(S, n))
    b, a, k = b0[idx], a0[idx], k0[idx]
    keepA = 1 - r * (pA - pB) / pA if pA > 0 else 1.0
    keepK = 1 - r * (pK - pB) / pK if pK > 0 else 1.0
    e = thin(redraw(a, pA, q, rng), keepA, rng)
    rr = redraw(a, pA, q, rng)
    ke = thin(redraw(k, pK, q, rng), keepK, rng)
    res = {}
    for name, ref, arm, z, two in (("edit_vs_random", rr, e, Z_PRIMARY, False), ("edit_vs_A", a, e, Z_SECONDARY, False),
                                   ("edit_vs_K10", k, e, Z_SECONDARY, True), ("K10edit_vs_K10", k, ke, Z_SECONDARY, False)):
        pt, lo, hi = interval(ref.astype(np.int16) - arm, z)
        pw = float(np.mean(lo > 0)) if not two else float(np.mean((lo > 0) | (hi < 0)))
        res[name] = dict(power=round(pw, 3), mean_diff=round(float(pt.mean()), 1),
                         **({"share_edit_better": round(float(np.mean(lo > 0)), 3), "share_K10_better": round(float(np.mean(hi < 0)), 3)} if two else {}))
    f, flo, fhi = frac_ci(a, e, b, Z_SECONDARY)
    ok = np.isfinite(f)
    res["fraction_removed"] = dict(mean=round(float(np.nanmean(f)), 3), mean_ci_halfwidth=round(float(np.nanmean((fhi - flo)[ok]) / 2), 3),
                                   share_undefined=round(float(1 - ok.mean()), 3))
    res["expected_loops"] = dict(base=round(n * pB, 1), A=round(n * pA, 1), K10=round(n * pK, 1), edit=round(n * pA * keepA, 1), K10edit=round(n * pK * keepK, 1))
    return res


def boot_check(F, dec="rp", n=200, r=0.5, q=0.2, S=200, B=2000, seed=1):
    """Agreement of the normal-form interval with the percentile paired bootstrap (B draws) on one cell, edit vs random."""
    rng = np.random.default_rng(seed)
    a0, b0 = F[("A", dec)], F[("base", dec)]
    pA, pB = a0.mean(), b0.mean()
    idx = rng.integers(0, len(a0), size=(S, n)); a = a0[idx]
    e = thin(redraw(a, pA, q, rng), 1 - r * (pA - pB) / pA, rng); rr = redraw(a, pA, q, rng)
    d = rr.astype(np.int16) - e
    _, lo_n, _ = interval(d, Z_PRIMARY)
    lo_b = np.empty(S)
    for s in range(S):
        bi = rng.integers(0, n, size=(B, n)); lo_b[s] = np.percentile(d[s][bi].sum(1), 1.25)
    return dict(power_normal=float(np.mean(lo_n > 0)), power_bootstrap=float(np.mean(lo_b > 0)), agree=float(np.mean((lo_n > 0) == (lo_b > 0))))


def table(F, S=2000, seed=0):
    rows = []
    for dec in ("greedy", "rp"):
        for n in (200, 400):
            for r in (0.25, 0.5):
                for q in (0.0, 0.2, 0.5):
                    rows.append(dict(decoding=dec, n=n, reduction=r, concordance_q=q, **simulate(F, dec, n, r, q, S, seed)))
    return rows


def choose(rows, need=0.8):
    """Pre-stated rule (PREREG_R1S1 sec. 6): primary decoding = the one whose edit-vs-random power at r = 0.5, q = 0 is higher at
    n = 200; n = the smallest of {200, 400} at which that power >= need for the primary decoding AND edit-vs-K10 power >= need at
    r = 0.5, q = 0.2 if reachable, else 400 (the largest affordable)."""
    get = lambda dec, n, r, q, c: next(x for x in rows if (x["decoding"], x["n"], x["reduction"], x["concordance_q"]) == (dec, n, r, q))[c]["power"]
    dec = max(("greedy", "rp"), key=lambda d: get(d, 200, 0.5, 0.0, "edit_vs_random"))
    n = next((m for m in (200, 400) if get(dec, m, 0.5, 0.0, "edit_vs_random") >= need and get(dec, m, 0.5, 0.2, "edit_vs_K10") >= need), 400)
    return dict(primary_decoding=dec, n=n, rule=choose.__doc__.strip())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(LINE, "r1_step1", "power_r1s1.json")); ap.add_argument("--check-bootstrap", action="store_true")
    ap.add_argument("--d3b", default=D3B)
    a = ap.parse_args(argv)
    F = load_flags(a.d3b)
    rows = table(F, a.S, a.seed)
    out = dict(label="EXPLORATORY power computation (inputs: D3b q5b files, known results)", S=a.S, seed=a.seed,
               observed_q5b={f"{t}_{d}": int(F[(t, d)].sum()) for (t, d) in F}, z_primary=Z_PRIMARY, z_secondary=Z_SECONDARY,
               rows=rows, choice=choose(rows))
    if a.check_bootstrap:
        out["bootstrap_check"] = boot_check(F)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for x in rows:
        print(x["decoding"], x["n"], x["reduction"], x["concordance_q"], {k: x[k]["power"] for k in ("edit_vs_random", "edit_vs_A", "edit_vs_K10", "K10edit_vs_K10")},
              "f+-", x["fraction_removed"]["mean_ci_halfwidth"])
    print("choice", out["choice"]["primary_decoding"], out["choice"]["n"], out.get("bootstrap_check"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
