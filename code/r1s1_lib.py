"""LOCAL-FT R1 Step 1 (DRAFT): do rank-one down_proj edits remove fine-tuning-induced loops? Shared logic only (no GPU work here):
the q5e draw, the LP fit split, Step 0 token classes (copied verbatim, tested equal to r1_step0/step0.py), edit construction (THINK
rank-1 report, random orthogonal controls, AHA/Barry LP solved by PDHG), the weight overlay with its bit-identity contract, metrics
(paired three-zone contrasts, fraction of A's excess removed, P5 decomposition, entry and exit hazards), labels.
Frozen D1/D3/D3b/D3c code is IMPORTED, never modified. Constants come from ../prereg_r1s1.json (env R1S1_PREREG overrides).
The PDHG solver is adapted from AHA (Eppy-EpHard/AHA, src/aha/edit.py) and weight-space-lp (nathanrs, src/wslp/lp.py), both MIT."""
import os, sys, json, math, random, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import d3_lib as D3
import d3b_lib as B

LINE = D3.LINE
P1S = json.load(open(os.environ.get("R1S1_PREREG", os.path.join(LINE, "prereg_r1s1.json"))))
DEFAULT_OUT = os.path.join(LINE, "results", "r1s1")
D3_OUT = os.path.join(LINE, "results", "d3")
D3B_OUT = os.path.join(LINE, "results", "d3b")
ARMS = P1S["arms"]
EDITS = P1S["edits"]
CON = P1S["contrasts"]
G = P1S["gates"]
SCALE = 32 / 16                          # LoRA alpha / r of every D-series adapter


# ------------------------------------------------------------------ draws
def make_q5e(tr_instr, te_instr, te_input, d1sp, previous_q5, sd_user_texts, n, seed):
    """Fresh q5e: the D3b q5 rule (d3b_lib.make_q5_d3b) with every previous q5 set (D3 q5, q5b, q5c, q5d) excluded by index and text."""
    return B.make_q5_d3b(tr_instr, te_instr, te_input, d1sp, list(previous_q5), sd_user_texts, n, seed)


def lp_split(n_prompts, share, seed):
    """Positions 0..n-1 shuffled with Random(seed); the first round(share * n) are the SELECTION split, the rest FIT."""
    pos = list(range(n_prompts)); random.Random(seed).shuffle(pos)
    k = int(round(share * n_prompts))
    return sorted(pos[k:]), sorted(pos[:k])


# ------------------------------------------------------------------ Step 0 token definitions (verbatim copies; test_r1s1 checks equality)
N = 10
POS_LO, POS_HI, BIN, PER_GEN = 32, 512, 32, 48


def repeat_mask(ids, n=N):
    seen = set(); rep = [False] * len(ids)
    for t in range(n - 1, len(ids)):
        g = tuple(ids[t - n + 1:t + 1])
        if g in seen: rep[t] = True
        seen.add(g)
    return rep


def onset_period(ids, n=N):
    """onset = first position whose n-gram recurs later; period = distance between the last n-gram and its previous occurrence."""
    first = {}; last_prev = None
    grams = [tuple(ids[k:k + n]) for k in range(len(ids) - n + 1)]
    cnt = {}
    for g in grams: cnt[g] = cnt.get(g, 0) + 1
    onset = next((k for k, g in enumerate(grams) if cnt[g] > 1), None)
    if not grams: return None, None
    g = grams[-1]; pos = [k for k, h in enumerate(grams) if h == g]
    period = pos[-1] - pos[-2] if len(pos) >= 2 else None
    return onset, period


def class_positions(gens, rng):
    """returns list of (gen_index, pos, cls) cls 1 = in-loop repeat token of a looping generation, 0 = non-repeat token of a non-looping EOS generation;
    position-matched over [POS_LO, POS_HI) in bins of BIN; plus onset window positions (cls 2) of looping generations."""
    cand = {0: {}, 1: {}}; onset_pos = []
    for gi, g in enumerate(gens):
        ids = g['ids']; rep = repeat_mask(ids)
        if g['loop']:
            ps = [t for t in range(POS_LO, min(POS_HI, len(ids))) if rep[t]]; c = 1
            o, p = onset_period(ids)
            if o is not None and p:
                onset_pos += [(gi, t) for t in range(o + p, min(o + p + 10, len(ids)))]
        elif not g['hit_limit']:
            ps = [t for t in range(POS_LO, min(POS_HI, len(ids))) if not rep[t]]; c = 0
        else:
            continue
        if len(ps) > PER_GEN: ps = sorted(rng.sample(ps, PER_GEN))
        for t in ps: cand[c].setdefault(t // BIN, []).append((gi, t))
    sel = []
    for b in sorted(set(cand[0]) | set(cand[1])):
        a0, a1 = cand[0].get(b, []), cand[1].get(b, []); m = min(len(a0), len(a1))
        sel += [(gi, t, 0) for gi, t in rng.sample(a0, m)] + [(gi, t, 1) for gi, t in rng.sample(a1, m)]
    return sel, onset_pos


def lp_rows(gens_by_pos, fit_pos, sel_pos, seed=0):
    """Token rows for the LP: Step 0 classes on A's q5b generations. gens_by_pos: list over q5b positions of [greedy gen, rp gen].
    Returns rows (prompt_pos, decoding k, token pos, cls, split) with split 'fit' / 'select' (by prompt position, both decodings together)."""
    rows = []
    for split, P in (("fit", fit_pos), ("select", sel_pos)):
        flat = [(p, k, gens_by_pos[p][k]) for p in P for k in range(len(gens_by_pos[p]))]
        sel, _ = class_positions([g for _, _, g in flat], random.Random(seed))
        rows += [(flat[gi][0], flat[gi][1], t, c, split) for gi, t, c in sel]
    return rows


# ------------------------------------------------------------------ edits
def unit(v):
    v = np.asarray(v, np.float64)
    return v / (np.linalg.norm(v) + 1e-30)


def rank1_report(delta):
    """delta: (d_out, d_in) fp32/fp64 array (THINK - base). Returns u1, sigma1, v1 (unit), share of sigma1^2, non-zero columns."""
    d = np.asarray(delta, np.float64)
    U, S, Vt = np.linalg.svd(d, full_matrices=False)
    u, v = U[:, 0], Vt[0]
    j = int(np.argmax(np.abs(v)))                      # sign convention: the largest |v| entry is positive
    if v[j] < 0:
        u, v = -u, -v
    cols = np.flatnonzero(np.abs(d).sum(0) > 0)
    return dict(u=u, sigma=float(S[0]), v=v, share=float(S[0] ** 2 / (S ** 2).sum()), cols=cols, fro=float(np.linalg.norm(d)))


def random_orthogonal(u, seed, layer):
    """Barry's control direction: Gaussian draw from default_rng([seed, layer]), orthogonalised to u, unit norm."""
    u = unit(u)
    q = np.random.default_rng([int(seed), int(layer)]).standard_normal(len(u))
    q -= (q @ u) * u
    return unit(q)


def edit_tensor(W0_bf16, u, v):
    """AHA write_edit: W = bf16(W0.double() + u v^T). W0_bf16: torch bf16 tensor (d_out, d_in); u (d_out,), v (d_in,) numpy."""
    import torch
    w = W0_bf16.double() + torch.outer(torch.as_tensor(np.asarray(u, np.float64)), torch.as_tensor(np.asarray(v, np.float64)))
    return w.to(torch.bfloat16)


def tensor_sha(t):
    """sha256 of a tensor's raw bytes (bf16 viewed as int16), device- and layout-independent."""
    import torch
    x = t.detach().contiguous().cpu()
    if x.dtype == torch.bfloat16:
        x = x.view(torch.int16)
    return hashlib.sha256(x.numpy().tobytes()).hexdigest()


def edit_info(W0_bf16, W_bf16):
    d = W_bf16.float() - W0_bf16.float()
    ch = W_bf16 != W0_bf16
    return dict(changed_weights=int(ch.sum()), changed_columns=int(ch.any(0).sum()), delta_fro=float(d.norm()),
                rel_frobenius=float(d.norm() / W0_bf16.float().norm()), sha256=tensor_sha(W_bf16))


# ------------------------------------------------------------------ LP (PDHG), adapted from AHA / weight-space-lp (MIT)
def pdhg(h_loop, h_prod, delta, eps, C=10.0, cost=None, support=None, v_max=10.0, iters=20000, tol=1e-5, omega=100.0, device=None):
    """min sum_j c_j |v_j| + C sum_loop max(0, h.v + delta) + C sum_prod max(0, |h.v| - eps), Chambolle-Pock primal-dual.
    Returns v over all columns (zeros outside the support) and the best objective."""
    import torch
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    hl, hp = np.asarray(h_loop, np.float32), np.asarray(h_prod, np.float32)
    cols = np.arange(hl.shape[1]) if support is None else np.asarray(support)
    K = torch.tensor(np.concatenate([hl[:, cols], hp[:, cols]]), dtype=torch.float32, device=dev)
    nL = len(hl)
    dl = torch.full((nL,), float(delta), device=dev)
    c = torch.ones(len(cols), device=dev) if cost is None else torch.tensor(np.asarray(cost, np.float32)[cols], device=dev)
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(len(cols), generator=g).to(dev)
    for _ in range(50):
        x = K.T @ (K @ x); x /= x.norm()
    Lk = float((K @ x).norm())
    tau, sigma = 0.95 / (Lk * omega), 0.95 * omega / Lk
    v = torch.zeros(len(cols), device=dev); vbar = v.clone(); y = torch.zeros(K.shape[0], device=dev)

    def objective(v):
        z = K @ v
        return float((c * v.abs()).sum() + C * torch.relu(z[:nL] + dl).sum() + C * torch.relu(z[nL:].abs() - eps).sum())

    best, hist = (math.inf, v.clone()), []
    for it in range(iters):
        w = y + sigma * (K @ vbar)
        y = torch.cat([(w[:nL] + sigma * dl).clamp(0, C), torch.sign(w[nL:]) * (w[nL:].abs() - sigma * eps).clamp(min=0).clamp(max=C)])
        u = v - tau * (K.T @ y)
        vn = (torch.sign(u) * (u.abs() - tau * c).clamp(min=0)).clamp(-v_max, v_max)
        vbar = 2 * vn - v; v = vn
        if it % 200 == 0 or it == iters - 1:
            obj = objective(v)
            if obj < best[0]:
                best = (obj, v.clone())
            hist.append(obj)
            if it > 2000 and len(hist) > 5 and abs(hist[-5] - obj) < tol * max(1.0, abs(obj)):
                break
    out = np.zeros(hl.shape[1]); out[cols] = best[1].cpu().numpy()
    return out, best[0]


def lp_layer(h, resid, cls, split, W_eff, P=None, layer=0, device=None):
    """One layer of the AHA search, on our classes. h: (rows, d_in) down_proj inputs; resid: (rows, d_out) residual after the layer;
    cls: 1 in-loop / 0 productive; split: 'fit' / 'select'; W_eff: (d_out, d_in) effective down_proj weight (fp32).
    Returns (row dict, u, v) or (row dict with 'skipped', None, None)."""
    P = P or EDITS["lp"]
    h = np.asarray(h, np.float32); resid = np.asarray(resid, np.float32); cls = np.asarray(cls); split = np.asarray(split)
    fitL, fitP = (cls == 1) & (split == "fit"), (cls == 0) & (split == "fit")
    selL, selP = (cls == 1) & (split == "select"), (cls == 0) & (split == "select")
    row = dict(layer=int(layer), n_fit_loop=int(fitL.sum()), n_fit_prod=int(fitP.sum()), n_sel_loop=int(selL.sum()), n_sel_prod=int(selP.sum()))
    if fitL.sum() < 50 or fitP.sum() < 50:
        row["skipped"] = "too few FIT rows"; return row, None, None
    u = unit(resid[fitL].mean(0) - resid[fitP].mean(0)).astype(np.float32)
    writes = h @ (u @ np.asarray(W_eff, np.float32))
    delta = float(P["mult"] * (writes[fitL].mean() - writes[fitP].mean()))
    row["delta"] = delta
    if not np.isfinite(delta) or delta <= 0:
        row["skipped"] = "delta <= 0"; return row, None, None
    rng = np.random.default_rng(int(layer))
    lr = rng.choice(np.flatnonzero(fitL), min(P["max_loop_rows"], int(fitL.sum())), replace=False)
    pr = rng.choice(np.flatnonzero(fitP), min(P["max_prod_rows"], int(fitP.sum())), replace=False)
    kw = dict(C=P["C"], v_max=P["v_max"], iters=P["pdhg_iters"], tol=P["pdhg_tol"], omega=P["pdhg_omega"], device=device)
    dense, _ = pdhg(h[lr], h[pr], delta, P["eps"], cost=np.ones(h.shape[1]), **kw)
    neurons = np.sort(np.argsort(-np.abs(dense) * h[fitL | fitP].std(0))[:P["k"]])
    v, _ = pdhg(h[lr], h[pr], delta, P["eps"], cost=np.full(h.shape[1], 1e-3), support=neurons, **kw)
    shift = h @ v
    row.update(hit_rate=float((shift[selL] <= -delta).mean()) if selL.any() else 0.0,
               loop_shift=float(shift[selL].mean()) if selL.any() else None,
               productive_shift=float(shift[selP].mean()) if selP.any() else None,
               productive_shift_p90=float(np.percentile(np.abs(shift[selP]), 90)) if selP.any() else None,
               damage_per_delta=float(abs(shift[selP].mean()) / delta) if selP.any() else math.inf,
               fit_hit_rate=float((shift[fitL] <= -delta).mean()), neurons=[int(x) for x in neurons],
               v=[float(x) for x in v[neurons]], dense_nonzeros=int((dense != 0).sum()), loop_rows=int(len(lr)), prod_rows=int(len(pr)),
               productive_fp_rate=float((shift[selP] <= -delta).mean()) if selP.any() else None, delta_over_eps=float(delta / P["eps"]))
    return row, u, v


def lp_nonselective(row, max_fp=None):
    """Fable must-fix 7 (report + flag, no tuning): a chosen layer with delta <= eps, or a SELECTION productive false-positive rate
    (productive rows pushed past -delta) above 0.2, is NONSELECTIVE."""
    max_fp = EDITS["lp"]["selectivity"]["max_productive_fp_rate"] if max_fp is None else max_fp
    fp = row.get("productive_fp_rate")
    return bool(row.get("delta_over_eps", 0) <= 1.0 or (fp is not None and fp > max_fp))


def think_reader(h, cls, u_think, sv_think, u_a):
    """Fable must-fix 9 (report only): THINK reader response r = (sigma v) . h on loop vs productive rows (down_proj inputs under A), its
    AUC, and the implied write along u_A: (mean r_loop - mean r_prod) x cos(u_THINK, u_A). Negative = AT moves loop states away from the
    loop side of u_A relative to productive states (predicts C1 ARM-BETTER)."""
    h = np.asarray(h, np.float32); cls = np.asarray(cls)
    r = h @ np.asarray(sv_think, np.float32)
    c = float(unit(u_think) @ unit(u_a))
    rl, rp = r[cls == 1], r[cls == 0]
    from sklearn.metrics import roc_auc_score
    auc = float(roc_auc_score(np.r_[np.ones(len(rl)), np.zeros(len(rp))], np.r_[rl, rp])) if len(rl) and len(rp) else None
    d = float(rl.mean() - rp.mean()) if len(rl) and len(rp) else None
    return dict(reader_mean_loop=float(rl.mean()) if len(rl) else None, reader_mean_prod=float(rp.mean()) if len(rp) else None, auc_loop_vs_prod=auc,
                cos_u_think_u_a=c, implied_write_along_u_a_loop=float(rl.mean()) * c if len(rl) else None,
                implied_write_along_u_a_loop_minus_prod=d * c if d is not None else None,
                predicts_C1_helps=bool(d is not None and d * c < 0))


def rank_layers(rows, n_layers=None):
    """AHA ranking on the SELECTION split: hit rate descending, then damage_per_delta ascending; skipped layers excluded."""
    n_layers = n_layers or EDITS["lp"]["n_layers"]
    ok = [r for r in rows if "skipped" not in r]
    ok.sort(key=lambda r: (-r["hit_rate"], r["damage_per_delta"], r["layer"]))
    return sorted(r["layer"] for r in ok[:n_layers]), [r["layer"] for r in ok]


# ------------------------------------------------------------------ overlay with a bit-identity contract
def find_down_proj(pm, layer):
    """The bf16 weight tensor that the edit replaces: peft base_layer.weight of layers.<l>.mlp.down_proj (or .weight if not wrapped)."""
    suffix = f"layers.{layer}.mlp.down_proj"
    hits = [(n, m) for n, m in pm.named_modules() if n.endswith(suffix)]
    assert len(hits) == 1, ("down_proj module not unique", layer, [n for n, _ in hits])
    m = hits[0][1]
    return (m.base_layer if hasattr(m, "base_layer") else m).weight


def params_sha(pm, exclude=()):
    """sha256 over (name, bytes) of every parameter (frozen base and LoRA), skipping the tensors in `exclude` (by identity)."""
    ex = {id(t) for t in exclude}
    h = hashlib.sha256()
    for n, q in sorted(pm.named_parameters(), key=lambda x: x[0]):
        if id(q) in ex:
            continue
        h.update(n.encode()); h.update(tensor_sha(q).encode())
    return h.hexdigest()


class Overlay:
    """Replace the down_proj base weights of some layers by stored bf16 tensors; revert restores the originals bitwise."""

    def __init__(self, pm):
        self.pm = pm; self.saved = {}

    def apply(self, tensors, cast=False):
        """cast=True only for the CPU smoke model (fp32 base weights); real runs require the stored bf16 dtype exactly."""
        import torch
        targets = {l: find_down_proj(self.pm, l) for l in tensors}
        if cast:
            tensors = {l: t.to(targets[l].dtype) for l, t in tensors.items()}
        before_rest = params_sha(self.pm, exclude=list(targets.values()))
        for l, new in tensors.items():
            w = targets[l]
            assert tuple(new.shape) == tuple(w.shape) and new.dtype == w.dtype, ("edit tensor shape/dtype", l, new.shape, w.shape, new.dtype, w.dtype)
            self.saved[l] = w.detach().clone()
            with torch.no_grad():
                w.copy_(new.to(w.device))
        after_rest = params_sha(self.pm, exclude=list(targets.values()))
        ok_edit = all(tensor_sha(targets[l]) == tensor_sha(tensors[l]) for l in tensors)
        return dict(edited_equal_stored=ok_edit, rest_unchanged=before_rest == after_rest, layers=sorted(int(l) for l in tensors),
                    sha_edited={int(l): tensor_sha(targets[l]) for l in tensors})

    def revert(self):
        import torch
        for l, w0 in self.saved.items():
            with torch.no_grad():
                find_down_proj(self.pm, l).copy_(w0)
        self.saved = {}


# ------------------------------------------------------------------ metrics
def not_clean(g):
    """Fable must-fix 3: not clean = loop OR hit-limit OR fewer than 50 new tokens."""
    return bool(g["loop"] or g["hit_limit"] or g["n_new"] < P1S["outcomes"]["clean_min_tokens"])


def flags(gens, key="loop"):
    if key == "not_clean":
        return np.array([not_clean(g) for g in gens], np.int64)
    if key == "short":
        return np.array([g["n_new"] < P1S["outcomes"]["clean_min_tokens"] for g in gens], np.int64)
    return np.array([bool(g[key]) for g in gens], np.int64)


def paired_diff(x, y, level=0.95, B=None, seed=None):
    """count(x) - count(y) over the same prompts, prompts resampled jointly (= d3_lib.paired_count_diff at level 0.95)."""
    bc = D3.P3["bootstrap"]["q5_counts"]
    B = bc["B"] if B is None else B; seed = bc["seed"] if seed is None else seed
    x = np.asarray(x, np.int64); y = np.asarray(y, np.int64)
    assert x.shape == y.shape
    idx = np.random.default_rng(seed).integers(0, len(x), size=(B, len(x)))
    d = x[idx].sum(1) - y[idx].sum(1)
    a = (1 - level) / 2 * 100
    return dict(point=int(x.sum() - y.sum()), lo=float(np.percentile(d, a)), hi=float(np.percentile(d, 100 - a)), level=level)


def contrast(ref_gens, arm_gens, key="loop", level=0.95, margin=None, two_sided=False):
    """d = count(ref) - count(arm). ARM-BETTER iff lo > 0; REF-BETTER iff hi < 0; else INCONCLUSIVE (+ EQUIVALENT iff inside [-m, m])."""
    m = CON["equivalence_margin_n400"] if margin is None else margin
    d = paired_diff(flags(ref_gens, key), flags(arm_gens, key), level)
    z = "ARM-BETTER" if d["lo"] > 0 else ("REF-BETTER" if d["hi"] < 0 else "INCONCLUSIVE")
    return dict(d, zone=z, equivalent=bool(z == "INCONCLUSIVE" and d["lo"] >= -m and d["hi"] <= m), key=key, two_sided=two_sided)


def fraction_removed(a, e, b, B=10000, seed=0, level=0.95):
    """f = (sum a - sum e) / (sum a - sum b) for 0/1 flags over the same prompts (A, edited arm, base), joint prompt bootstrap."""
    a, e, b = (np.asarray(x, np.int64) for x in (a, e, b))
    den = a.sum() - b.sum()
    point = float((a.sum() - e.sum()) / den) if den > 0 else None
    idx = np.random.default_rng(seed).integers(0, len(a), size=(B, len(a)))
    D = a[idx].sum(1) - b[idx].sum(1); Nm = a[idx].sum(1) - e[idx].sum(1)
    ok = D > 0
    drop = float(1 - ok.mean())
    if point is None or drop > 0.025:
        return dict(point=point, lo=None, hi=None, dropped=drop, defined=False)
    f = Nm[ok] / D[ok]
    al = (1 - level) / 2 * 100
    return dict(point=point, lo=float(np.percentile(f, al)), hi=float(np.percentile(f, 100 - al)), dropped=drop, defined=True)


def fraction_specific(r, e, a, b, B=10000, seed=0, level=0.95):
    """Fable should-fix: f_specific = (sum r - sum e) / (sum a - sum b): the edit's gain over its matched random edit in units of A's excess."""
    r, e, a, b = (np.asarray(x, np.int64) for x in (r, e, a, b))
    den = a.sum() - b.sum()
    point = float((r.sum() - e.sum()) / den) if den > 0 else None
    idx = np.random.default_rng(seed).integers(0, len(a), size=(B, len(a)))
    D = a[idx].sum(1) - b[idx].sum(1); Nm = r[idx].sum(1) - e[idx].sum(1); ok = D > 0
    if point is None or 1 - ok.mean() > 0.025:
        return dict(point=point, lo=None, hi=None, defined=False)
    f = Nm[ok] / D[ok]; al = (1 - level) / 2 * 100
    return dict(point=point, lo=float(np.percentile(f, al)), hi=float(np.percentile(f, 100 - al)), defined=True)


def t3_zone(f):
    lo_l, hi_l = P1S["fraction_lines"]["T3"]
    if not f or not f.get("defined"):
        return "UNDEFINED"
    return "T3-HOLDS" if f["hi"] < lo_l else ("T3-FAILS-SHARED" if f["lo"] > hi_l else "T3-INCONCLUSIVE")


def t5_zone(f, retained_point=None, gates_ok=None):
    lo_l, hi_l = P1S["fraction_lines"]["T5"]
    if not f or not f.get("defined"):
        return "UNDEFINED"
    if f["lo"] >= hi_l and retained_point is not None and retained_point >= 0.95 and gates_ok:
        return "REPAIR-BEATS-REGULARISE"
    return "NOT-AN-OBSTACLE" if f["hi"] < lo_l else "T5-MIDDLE"


def spans(f, lines):
    return bool(f and f.get("defined") and f["lo"] <= min(lines) and f["hi"] >= max(lines))


def replicate_once(label_think, label_lp):
    """Fable must-fix 10: FABLE's 'both in the uninformative middle' line was written for n = 200 and cannot fire at n = 400. Replaced by:
    one replication on a fresh draw iff BOTH edits are labelled INCONCLUSIVE."""
    return label_think == "INCONCLUSIVE" and label_lp == "INCONCLUSIVE"


def p5(gens, B=2000, seed=0):
    """P(clean) = P(clean | finished) x P(finished); finished = not hit_limit; clean = finished, not loop, >= 50 tokens. Prompt bootstrap CIs."""
    fin = 1 - flags(gens, "hit_limit"); clean = 1 - flags(gens, "not_clean")             # clean implies finished
    n = len(fin)
    pf = float(fin.mean()); pc = float(clean.mean()); pcf = float(clean.sum() / fin.sum()) if fin.sum() else None
    idx = np.random.default_rng(seed).integers(0, n, size=(B, n))
    F, Cc = fin[idx].sum(1), clean[idx].sum(1)
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return dict(p_fin=pf, p_clean_given_fin=pcf, p_clean=pc, check=abs(pc - (pcf or 0) * pf) < 1e-12 if pcf is not None else pc == 0,
                p_fin_ci=ci(F / n), p_clean_ci=ci(Cc / n), p_clean_given_fin_ci=ci(Cc[F > 0] / F[F > 0]) if (F > 0).any() else None, n=n)


def onset_run(ids, run=10):
    """Fable must-fix 1: flag-independent onset = first position of the first run of `run` consecutive repeat tokens (repeat_mask); None if none."""
    rep = repeat_mask(ids); k = 0
    for t, x in enumerate(rep):
        k = k + 1 if x else 0
        if k == run:
            return t - run + 1
    return None


def onset_events(gens):
    """Per generation: onset (0/1), exposure (tokens before onset; all tokens if none), persist (flagged loop OR hit-limit), eos."""
    on, ex, pe, eo = [], [], [], []
    for g in gens:
        o = onset_run(g["ids"])
        on.append(0 if o is None else 1); ex.append(len(g["ids"]) if o is None else o)
        pe.append(int(bool(g["loop"] or g["hit_limit"]))); eo.append(int(not g["hit_limit"]))
    return np.array(on), np.array(ex, float), np.array(pe), np.array(eo)


def onset_summary(gens):
    on, ex, pe, eo = onset_events(gens)
    n_on = int(on.sum())
    return dict(n_onset=n_on, onset_rate_per_1k=float(1000 * on.sum() / max(ex.sum(), 1)), flagged=int(flags(gens, "loop").sum()),
                persistence=float((pe * on).sum() / n_on) if n_on else None, p_flagged_given_onset=float((flags(gens, "loop") * on).sum() / n_on) if n_on else None,
                p_eos_given_onset=float((eo * on).sum() / n_on) if n_on else None)


def onset_contrast(ref_gens, arm_gens, B=10000, seed=0):
    """ref - arm for the onset rate per 1k pre-onset tokens and for persistence = P(flagged or hit | onset); paired prompt bootstrap."""
    o1, x1, p1, _ = onset_events(ref_gens); o2, x2, p2, _ = onset_events(arm_gens)
    n = len(o1); idx = np.random.default_rng(seed).integers(0, n, size=(B, n))
    rate = lambda o, x, I: 1000 * o[I].sum(-1) / np.maximum(x[I].sum(-1), 1)
    pers = lambda o, p, I: (o[I] * p[I]).sum(-1) / np.maximum(o[I].sum(-1), 1)
    al = np.arange(n)
    dr = rate(o1, x1, idx) - rate(o2, x2, idx); dp = pers(o1, p1, idx) - pers(o2, p2, idx)
    ok = (o1[idx].sum(1) > 0) & (o2[idx].sum(1) > 0)
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return dict(onset_rate=dict(diff=float(rate(o1, x1, al) - rate(o2, x2, al)), ci=ci(dr)),
                persistence=dict(diff=float(pers(o1, p1, al) - pers(o2, p2, al)) if o1.sum() and o2.sum() else None,
                                 ci=ci(dp[ok]) if ok.mean() > 0.975 else [None, None]))


def mech_reading(oc):
    """Classify a (ref - arm) onset/persistence contrast: EXIT (persistence down, onset unchanged), ENTRY (onset down, persistence unchanged),
    BOTH, NONE, or REVERSE (either goes up with CI excluding 0). T4 HOLDS for an edit iff EXIT; FAILS iff ENTRY or REVERSE."""
    r, p = oc["onset_rate"]["ci"], oc["persistence"]["ci"]
    if p[0] is None:
        return "UNDEFINED"
    if r[1] < 0 or p[1] < 0:
        return "REVERSE"
    down_r, down_p = r[0] > 0, p[0] > 0
    return {(False, True): "EXIT", (True, False): "ENTRY", (True, True): "BOTH", (False, False): "NONE"}[(down_r, down_p)]


def t4_behavioural(oc):
    m = mech_reading(oc)
    return "HOLDS" if m == "EXIT" else ("FAILS" if m in ("ENTRY", "REVERSE") else "NEITHER")


def collateral_nonloop(a_gens, e_gens):
    """Fable must-fix 3: on prompts where A did not loop, share of token-identical outputs vs A and mean length ratio (arm / A)."""
    ix = [i for i, g in enumerate(a_gens) if not g["loop"]]
    if not ix:
        return None
    same = [a_gens[i]["ids"] == e_gens[i]["ids"] for i in ix]
    ratio = [e_gens[i]["n_new"] / max(a_gens[i]["n_new"], 1) for i in ix]
    return dict(n=len(ix), share_identical=float(np.mean(same)), length_ratio_mean=float(np.mean(ratio)), length_ratio_median=float(np.median(ratio)),
                share_short=float(np.mean([e_gens[i]["n_new"] < P1S["outcomes"]["clean_min_tokens"] for i in ix])))


def cut_at_onset(a_gens, arm_gens=None):
    """Fable Q10 yardstick (CPU): A's generations cut at the flag-independent onset (100% of loops removed by construction). Reports the
    cut outputs' clean share (>= 50 tokens) and, for an arm, the tokens it produces after A's onset position on prompts where A has an
    onset, and how many of those are new (non-repeat) tokens."""
    mt = P1S["outcomes"]["clean_min_tokens"]
    ons = [(i, onset_run(g["ids"])) for i, g in enumerate(a_gens)]
    ons = [(i, o) for i, o in ons if o is not None]
    out = dict(n_onset=len(ons), cut_clean_share=float(np.mean([o >= mt for _, o in ons])) if ons else None,
               cut_mean_len=float(np.mean([o for _, o in ons])) if ons else None)
    if arm_gens is not None and ons:
        after, new = [], []
        for i, o in ons:
            ids = arm_gens[i]["ids"]; rep = repeat_mask(ids)
            after.append(max(0, len(ids) - o)); new.append(sum(1 for t in range(o, len(ids)) if not rep[t]))
        out.update(mean_tokens_after_A_onset=float(np.mean(after)), mean_new_tokens_after_A_onset=float(np.mean(new)))
    return out


def entry_events(gens):
    """Step 0 M4a: per generation (event, exposure) = (1, onset) for looping ones (len if no onset), (0, len) otherwise."""
    ev, ex = [], []
    for g in gens:
        if g["loop"]:
            o, _ = onset_period(g["ids"]); ev.append(1); ex.append(o if o is not None else len(g["ids"]))
        else:
            ev.append(0); ex.append(len(g["ids"]))
    return np.array(ev), np.array(ex, float)


def entry_hazard(gens):
    ev, ex = entry_events(gens)
    return float(1000 * ev.sum() / max(ex.sum(), 1))


def entry_contrast(ref_gens, arm_gens, B=2000, seed=0):
    """hazard(ref) - hazard(arm) per 1k pre-onset tokens, paired prompt bootstrap (Step 0 _boot_ci form)."""
    e1, x1 = entry_events(ref_gens); e2, x2 = entry_events(arm_gens)
    hz = lambda e, x, ix: 1000 * e[ix].sum() / max(x[ix].sum(), 1)
    n = len(e1); allix = np.arange(n); rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        ix = rng.integers(0, n, n); bs.append(hz(e1, x1, ix) - hz(e2, x2, ix))
    return dict(ref=hz(e1, x1, allix), arm=hz(e2, x2, allix), diff=hz(e1, x1, allix) - hz(e2, x2, allix),
                ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def exit_stats(lp, onset, period):
    """Step 0 M4c on one trace: per-cycle exit hazard averaged over consecutive period windows from onset + 2 period, and the mean
    per-token P(continue) there. lp[k] = log P(generated token k). Returns None if the trace is too short (onset + 3 period > len)."""
    n = len(lp); o, p = onset, period
    if o is None or not p or o + p + 10 > n or o + 3 * p > n:
        return None
    w = [1 - math.exp(float(np.sum(lp[s:s + p]))) for s in range(o + 2 * p, n - p + 1, p)]
    return dict(exit_hazard=float(np.mean(w)), p_continue=float(np.exp(np.asarray(lp[o + 2 * p:], np.float64)).mean()))


def paired_mean_ci(x, y, B=2000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float); n = len(x); rng = np.random.default_rng(seed)
    bs = [float((x[ix] - y[ix]).mean()) for ix in (rng.integers(0, n, n) for _ in range(B))]
    return dict(diff=float((x - y).mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=n)


def t4_reading(exit_e_minus_a, entry_a_minus_e):
    ex, en = exit_e_minus_a["ci"], entry_a_minus_e["ci"]
    if ex[0] > 0 and en[0] <= 0 <= en[1]:
        return "HOLDS"
    if ex[1] < 0 or (en[0] > 0 and not ex[0] > 0):
        return "FAILS"
    return "NEITHER"


def deploy_gate(arm_gens, base_gens):
    """rp deploy point rule at n = 400 (D3b pooled-400 replicate thresholds): loop D <= 10, hit D <= 10, Thai drop <= 0.05."""
    t = G["deploy_rp_n400"]
    a, b = D3.summarize(arm_gens), D3.summarize(base_gens)
    out = dict(loop_d=a["loop"] - b["loop"], hit_d=a["hit"] - b["hit"], thai_drop=b["thai"] - a["thai"])
    out["point_pass"] = bool(out["loop_d"] <= t["loop_max_rise"] and out["hit_d"] <= t["hit_max_rise"] and out["thai_drop"] <= t["thai_max_drop"] + 1e-12)
    return out


# ------------------------------------------------------------------ labels
def edit_label(complete, base_rp_loops, excess, primary, f, random_vs_a=None, cost=None, gates_ok=None, rp_vs_a=None, deploy=None,
               notclean=None, ramble=False, short=False, nonselective=False):
    """First match wins (prereg outcome_labels). excess = contrast(A -> base) greedy (d = loops_A - loops_base: ARM-BETTER = A loopier);
    primary = contrast(random -> edit) greedy loops at level 0.975; f = fraction_removed; notclean = contrast(random -> edit) on not-clean
    (95%); ramble / short = degenerate-cure flags; rp_vs_a = contrast(A -> edit) rp loops (C3/C4). Returns (label, flags)."""
    fl = []
    if random_vs_a and random_vs_a.get("zone") == "ARM-BETTER":
        fl.append("RANDOM-ALSO-HELPS")
    if cost and cost.get("zone") == "FIRES":
        fl.append("COSTLY")
    if gates_ok is False:
        fl.append("GATES-FAIL")
    if rp_vs_a and rp_vs_a.get("zone") == "REF-BETTER":
        fl.append("RP-DISAGREES")
    if deploy:
        fl.append("DEPLOY-PASS")
    if ramble:
        fl.append("RAMBLE")
    if short:
        fl.append("SHORT")
    if nonselective:
        fl.append("LP-NONSELECTIVE")
    if base_rp_loops is not None and base_rp_loops > G["base_invalid_rp_loops_n400"]:
        return "INVALID-BASE", fl
    if not complete:
        return "INCOMPLETE", fl
    if excess["lo"] <= 0:
        return "NO-EXCESS", fl
    if primary["zone"] == "ARM-BETTER":
        clean_ok = bool(notclean and notclean.get("zone") == "ARM-BETTER" and not ramble and not short)
        cured = bool(f and f.get("defined") and f["lo"] > P1S["fraction_lines"]["T3"][1] and clean_ok)
        return ("CURES" if cured else "HELPS-PARTIAL"), fl
    if primary["zone"] == "REF-BETTER":
        return "HARMS", fl
    if f and f.get("defined") and f["hi"] < P1S["fraction_lines"]["T3"][0]:
        return "NO-EFFECT", fl
    return "INCONCLUSIVE", fl


def counts_as_evidence(label):
    return label in ("CURES", "HELPS-PARTIAL")


def specificity(edit_gens, random_gens_list, level=0.95):
    """Fable must-fix 5: 'direction-specific' needs the edit to beat EVERY random seed (paired, 95%) and to have fewer loops than the best
    random seed; with one seed the allowed wording is 'beats one matched random edit'."""
    cs = [contrast(r, edit_gens, "loop", level) for r in random_gens_list]
    n_e = int(flags(edit_gens).sum()); best = min(int(flags(r).sum()) for r in random_gens_list)
    beats_all = all(c["zone"] == "ARM-BETTER" for c in cs) and n_e < best
    if len(random_gens_list) >= 4:
        w = "direction-specific" if beats_all else ("beats some but not all random seeds" if any(c["zone"] == "ARM-BETTER" for c in cs) else "not direction-specific")
    else:
        w = "beats one matched random edit" if cs and cs[0]["zone"] == "ARM-BETTER" else "does not beat its matched random edit"
    return dict(n_seeds=len(random_gens_list), beats_all=bool(beats_all), edit_loops=n_e, best_random_loops=best, wording=w,
                contrasts=[dict(point=c["point"], lo=c["lo"], hi=c["hi"], zone=c["zone"]) for c in cs])


def reading(edit, label):
    if edit == "think" and label == "CURES":
        return ("THINK-EDIT-TRANSFERS: the released thinking-loop edit removes most of A's excess SFT loops cleanly (one model, one seed); "
                "'shared axis' as a causal reading needs the Step 1b decomposition arms")
    return {"CURES": "the LP edit removes most of A's excess SFT loops cleanly (one model, one seed, one LP fit)",
            "HELPS-PARTIAL": "the edit lowers SFT loops relative to its matched random edit, but f lo <= 0.5 or the clean guard failed (f point may be higher)",
            "HARMS": "the edit adds loops relative to its matched random edit",
            "NO-EFFECT": "no effect detected (interval below 25% of A's excess); not equivalence unless EQUIVALENT is set",
            "NO-EXCESS": "A is not loopier than base on q5e under greedy: the edit is not testable",
            "INCONCLUSIVE": "never a pass, never evidence"}.get(label, label)
