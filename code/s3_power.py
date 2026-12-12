"""S3a power (EXPLORATORY design input; no data): probability that the S3a rules pass (Spearman >= 0.6 AND adapter-bootstrap 95% CI of
the partial Spearman given q1 gain has lo > 0) for n adapters, under Gaussian-copula scenarios for (drift, loops, gain).
usage: python s3_power.py [--S 400] [--B 1000] [--seed 0] [--out ../s3/power_s3a.json]
Scenario parameters: r_gl = corr(gain, loops) (40_LOOP_ROOTCAUSE: rank -0.60 over the 6 D1 checkpoints), r_dg = corr(drift, gain),
pc = partial correlation of drift and loops given gain (0 = drift is only a read-out of under-fit). Adapters are iid here; the real
adapters come in 8 training runs (reported as a weakness, run-cluster bootstrap reported in the verdict)."""
import os, sys, json, argparse
import numpy as np
from scipy.stats import rankdata


def corr_rows(a, b):
    a = a - a.mean(-1, keepdims=True); b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1) + 1e-30)


def partial_rows(x, y, z):
    rx, ry, rz = (rankdata(v, axis=-1) for v in (x, y, z))
    a, b, c = corr_rows(rx, ry), corr_rows(rx, rz), corr_rows(ry, rz)
    den = (1 - b * b) * (1 - c * c)
    return np.where(den > 1e-12, (a - b * c) / np.sqrt(np.maximum(den, 1e-12)), np.nan), a


def study(n, r_gl, r_dg, pc, S, B, rng):
    r_dl = pc * np.sqrt((1 - r_dg ** 2) * (1 - r_gl ** 2)) + r_dg * r_gl
    C = np.array([[1, r_dl, r_dg], [r_dl, 1, r_gl], [r_dg, r_gl, 1]])
    if np.linalg.eigvalsh(C).min() <= 0:
        return None
    Lc = np.linalg.cholesky(C); res = dict(spearman_ok=0, partial_ok=0, both=0)
    for _ in range(S):
        X = rng.standard_normal((n, 3)) @ Lc.T
        d, l, g = X[:, 0], X[:, 1], X[:, 2]
        p, rho = partial_rows(d[None], l[None], g[None])
        ix = rng.integers(0, n, size=(B, n))
        pb, _ = partial_rows(d[ix], l[ix], g[ix])
        pb = pb[np.isfinite(pb)]
        lo = np.percentile(pb, 2.5) if len(pb) else -1
        s_ok, p_ok = rho[0] >= 0.6, lo > 0
        res["spearman_ok"] += s_ok; res["partial_ok"] += p_ok; res["both"] += s_ok and p_ok
    return {k: v / S for k, v in res.items()} | dict(r_dl=float(r_dl))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--S", type=int, default=400); ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "s3", "power_s3a.json"))
    a = ap.parse_args(argv); rng = np.random.default_rng(a.seed); rows = []
    for n in (14, 24):
        for r_gl in (-0.6,):
            for r_dg in (-0.3, -0.6):
                for pc in (0.0, 0.3, 0.5, 0.7):
                    r = study(n, r_gl, r_dg, pc, a.S, a.B, rng)
                    if r:
                        rows.append(dict(n=n, r_gl=r_gl, r_dg=r_dg, pc=pc, **r)); print(rows[-1], flush=True)
    out = dict(label="EXPLORATORY power (design input, no data)", S=a.S, B=a.B, seed=a.seed, rows=rows,
               rule="pass = Spearman(drift, loops) >= 0.6 AND adapter-bootstrap 95% CI of partial Spearman(drift, loops | gain) has lo > 0")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
