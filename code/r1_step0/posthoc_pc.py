"""POST-HOC diagnostic (EXPLORATORY, no rule): is cos(u_SFT, u_THINK) carried by dominant residual directions?
Projects out the top-k principal components of the DEV residual states (all selected tokens) before the mean difference."""
import json, numpy as np, os
H = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(H, 'cache')
Z = np.load(os.path.join(C, 'dev_states.npz')); m = json.load(open(os.path.join(C, 'dev_meta.json'))); sel = m['sel']; y = np.array([s[2] for s in sel]); n = len(sel)
UT = np.load(os.path.join(C, 'u_think.npz')); LAY = [6, 9, 12, 15, 19, 21]; out = {}
u_ = lambda v: v / np.linalg.norm(v)
rng = np.random.default_rng(0)
for l in (15, 19):
    X = Z['DEV'][LAY.index(l), :n].astype(np.float64); ut = UT[f'L{l}'].astype(np.float64)
    usft = u_(X[y == 1].mean(0) - X[y == 0].mean(0))
    _, Sa, Vta = np.linalg.svd(X - X.mean(0), full_matrices=False)
    Xp = X[y == 0]; Xc = Xp - Xp.mean(0); _, S, Vt = np.linalg.svd(Xc, full_matrices=False)   # PCs of PRODUCTIVE tokens only (class-free anisotropy)
    r = dict(pcs_from='productive tokens only', abs_cos_uSFT_with_PC1_all_tokens=float(abs(Vta[0] @ usft)), abs_cos_uthink_with_PC1_all_tokens=float(abs(Vta[0] @ ut)),
             abs_cos_uSFT_with_top5_productive_pcs=[float(abs(Vt[k] @ usft)) for k in range(5)], var_share_top5=[float(x) for x in (S[:5] ** 2 / (S ** 2).sum())], abs_cos_uthink_with_top5_pcs=[float(abs(Vt[k] @ ut)) for k in range(5)],
             norm_ratio_mean_state=float(np.linalg.norm(X.mean(0)) / np.sqrt((Xc ** 2).sum(1).mean())))
    for k in (0, 1, 2, 5, 10, 20):
        P = np.eye(1024) - Vt[:k].T @ Vt[:k] if k else np.eye(1024)
        d = P @ (X[y == 1].mean(0) - X[y == 0].mean(0)); ut_p = P @ ut
        nul = []
        for _ in range(100):
            yp = rng.permutation(y); dp = P @ (X[yp == 1].mean(0) - X[yp == 0].mean(0)); nul.append(abs(u_(dp) @ u_(ut_p)))
        r[f'k{k}'] = dict(cos=float(u_(d) @ u_(ut_p)), null_p95=float(np.percentile(nul, 95)), share_of_uthink_kept=float(np.linalg.norm(ut_p)))
    out[str(l)] = r
json.dump(dict(label='EXPLORATORY POST-HOC (no rule)', result=out), open(os.path.join(H, 'out', 'posthoc_pc.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
