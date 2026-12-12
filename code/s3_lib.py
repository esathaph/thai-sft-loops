"""LOCAL-FT S3 (prereg PREREG_S3): does drift along a base-owned lock-in axis predict (S3a) and cause (S3b) loop entry after
fine-tuning? Shared logic only (no GPU work here): fresh draws (q5f, dev, copy set) and the freshness check, axis and drift
statistics, rank statistics (Spearman, partial Spearman, adapter and run-cluster bootstraps), the residual steering hook, the copy
score, S3b metrics and every outcome label.
Frozen D1/D3/D3b/D3c/R1S1 code is IMPORTED, never modified. Constants come from ../prereg_s3.json (env S3_PREREG overrides)."""
import os, sys, json, glob, random, difflib, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import d3_lib as D3
import d3b_lib as B
import r1s1_lib as R          # frozen: Step 0 token classes (verbatim copies), onset_run, not_clean, paired_diff, fraction_removed

LINE = D3.LINE
P3S = json.load(open(os.environ.get("S3_PREREG", os.path.join(LINE, "prereg_s3.json"))))
DEFAULT_OUT = os.path.join(LINE, "results", "s3")
D3_OUT = os.path.join(LINE, "results", "d3")
SCREEN = P3S["screen"]["adapters"]                  # list of {tag, path, run, nominal_M, q1_file}
SCREEN_TAGS = [a["tag"] for a in SCREEN]
AX = P3S["axis"]
ST = P3S["steering"]
RA = P3S["s3a_rules"]
RB = P3S["s3b_rules"]
SCALE = 32 / 16


# ------------------------------------------------------------------ draws
def make_q5f(tr_instr, te_instr, te_input, d1sp, previous_q5, sd_user_texts, n_test, n_dev, seed):
    """Fresh q5f (S3 test prompts) + dev prompts: the D3b q5 rule (d3b_lib.make_q5_d3b candidate filter) with every previous q5 set
    (D3 q5, q5b, q5c, q5d, q5e) excluded by index and normalised text. One Random(seed) sample of n_test + n_dev candidates:
    the first n_test (sorted) are q5f, the rest (sorted) are dev. Returns (q5f, dev, n_candidates)."""
    excl_idx = set(d1sp["q1_test_idx"]) | set(d1sp["q5_test_idx"]) | set(previous_q5)
    excl_txt = {D3.norm(te_instr[i]) for i in excl_idx} | {D3.norm(x) for x in tr_instr} | set(sd_user_texts)
    seen, cand = set(), []
    for i in range(len(te_instr)):
        if i in excl_idx or not D3.q5_like(te_instr[i], te_input[i]):
            continue
        t = D3.norm(te_instr[i])
        if t in excl_txt or t in seen:
            continue
        seen.add(t); cand.append(i)
    s = random.Random(seed).sample(cand, n_test + n_dev)
    return sorted(s[:n_test]), sorted(s[n_test:]), len(cand)


def copy_candidates(te_instr, te_output, excluded_rows, tr_texts, min_chars, max_chars, min_thai):
    """Test-split reference outputs usable as copy passages (passage_of: normalised, prefix cut to [min_chars, max_chars]), Thai share >=
    min_thai, row not in excluded_rows (every q1/q5/q5f/dev row), text not equal to any train/test instruction or train output."""
    import ft_lib as L
    seen, out = set(), []
    for i in range(len(te_output)):
        if i in excluded_rows:
            continue
        p = passage_of(te_output[i], min_chars, max_chars)
        if p is None or L.thai_ratio(p) < min_thai or p in seen or p in tr_texts:
            continue
        seen.add(p); out.append(i)
    return out


def window(name):
    return next(w for w in P3S["copy"]["windows"] if w["name"] == name)


def passage_of(text, min_chars, max_chars):
    """Copy passage = the whitespace-normalised output if it has min..max chars; if longer, its prefix cut at the last space inside
    [min_chars, max_chars] (Thai separates phrases with spaces); None if no such cut exists or the text is too short."""
    lo, hi = min_chars, max_chars
    p = D3.norm(text)
    if len(p) < lo:
        return None
    if len(p) <= hi:
        return p
    k = p.rfind(" ", lo, hi + 1)
    return p[:k].strip() if k >= lo else None


def make_copy_set(cand, n_test, n_dev, seed, passage_fn=None, train_blob=None):
    """Random(seed) order over the candidates; a passage that is a substring of any train output (train_blob) is skipped (Fable must-fix
    7c); the first n_test accepted (sorted) are the test set, the next n_dev (sorted) the dev set."""
    order = random.Random(seed).sample(cand, len(cand)); acc = []
    for i in order:
        if train_blob is not None and passage_fn is not None and passage_fn(i) in train_blob:
            continue
        acc.append(i)
        if len(acc) == n_test + n_dev:
            break
    return sorted(acc[:n_test]), sorted(acc[n_test:])


def choose_copy_window(pilot_ok):
    """pilot_ok: {window name: base copy-ok rate on the pilot passages}. The widest window (copy.windows order: narrow -> wide) with
    rate >= copy.pilot_min_ok; if none, the window with the highest rate (ties -> narrower). Frozen rule, run in chain b1 (copypilot)."""
    W = [w["name"] for w in P3S["copy"]["windows"]]
    ok = [w for w in W if w in pilot_ok and pilot_ok[w] >= P3S["copy"]["pilot_min_ok"] - 1e-12]
    if ok:
        return ok[-1], "widest-at-min-ok"
    best = max(pilot_ok[w] for w in W if w in pilot_ok)
    return next(w for w in W if w in pilot_ok and pilot_ok[w] == best), "best-rate"


def screen_q1(tag):
    return next(a for a in SCREEN if a["tag"] == tag)["q1_file"]


def copy_prompt(passage):
    return P3S["copy"]["template"].format(passage=passage)


def _cnorm(s):
    s = D3.norm(s)
    for q in ('"', "'", "“", "”", "‘", "’", "«", "»"):
        s = s.strip(q).strip()
    return s


def copy_score(output_text, passage):
    """exact = normalised output equals the passage; sim = difflib ratio of normalised strings; ok = sim >= copy.ok_min_sim."""
    a, b = _cnorm(output_text), _cnorm(passage)
    sim = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() if (a or b) else 1.0
    return dict(exact=bool(a == b), sim=float(sim), ok=bool(sim >= P3S["copy"]["ok_min_sim"]))


def list_sha(xs):
    return hashlib.sha256(json.dumps(sorted(int(x) for x in xs)).encode()).hexdigest()


# ------------------------------------------------------------------ freshness check (written for the owner's requirement)
def idx_lists_in_json(obj, path=""):
    """Every list of ints found under a key containing 'idx' (recursively), except alpaca_* keys: {json path: list}."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            kl = str(k).lower()
            if "alpaca" in kl:        # alpaca_idx indexes the alpaca-cleaned NLL gate set, not the WangchanThaiInstruct test split
                continue
            if "idx" in kl and isinstance(v, list) and v and all(isinstance(x, int) for x in v):
                out[p] = v
            else:
                out.update(idx_lists_in_json(v, p))
    elif isinstance(obj, list):
        for j, v in enumerate(obj[:50]):
            if isinstance(v, (dict, list)):
                out.update(idx_lists_in_json(v, f"{path}[{j}]"))
    return out


def scan_previous_sets(line=LINE):
    """All earlier prompt-index sets on disk: every prereg*.json of the line, every results/*/split.json (+ seed2), every q5 eval
    file's prompts_idx (results/**/q5*.json, d1b). Returns {source: sorted list}. Read-only."""
    srcs = {}
    files = sorted(glob.glob(os.path.join(line, "prereg*.json")))
    files += sorted(glob.glob(os.path.join(line, "results", "*", "split.json")) + glob.glob(os.path.join(line, "results", "*", "*", "split.json")))
    for f in files:
        if os.sep + "s3" + os.sep in f:
            continue
        try:
            J = json.load(open(f))
        except Exception:
            continue
        for k, v in idx_lists_in_json(J).items():
            srcs[os.path.relpath(f, line) + ":" + k] = sorted(set(v))
    evs = glob.glob(os.path.join(line, "results", "**", "q5*.json"), recursive=True) + glob.glob(os.path.join(line, "results", "d1b", "*.json"))
    for f in sorted(set(evs)):
        if os.sep + "s3" + os.sep in f:
            continue
        try:
            J = json.load(open(f))
        except Exception:
            continue
        if isinstance(J, dict) and isinstance(J.get("prompts_idx"), list):
            srcs[os.path.relpath(f, line) + ":prompts_idx"] = sorted(set(J["prompts_idx"]))
    return srcs


def fresh_check(new_sets, te_instr, previous):
    """new_sets: {name: idx list into the test split}; previous: {source: idx list}. Disjointness by index AND normalised instruction
    text (test-split instructions), and pairwise between the new sets. Returns a report; ok False on any overlap."""
    rep = dict(n_previous_sources=len(previous), overlaps=[], ok=True)
    prev_idx = set().union(*previous.values()) if previous else set()
    prev_txt = {D3.norm(te_instr[i]) for i in prev_idx if 0 <= i < len(te_instr)}
    names = list(new_sets)
    for n in names:
        s = set(new_sets[n]); t = {D3.norm(te_instr[i]) for i in s}
        bad_i = sorted(s & prev_idx); bad_t = len(t & prev_txt)
        if bad_i or bad_t:
            rep["overlaps"].append(dict(set=n, index_overlap=bad_i[:20], n_index_overlap=len(bad_i), n_text_overlap=bad_t))
        for m in names[names.index(n) + 1:]:
            o = s & set(new_sets[m])
            if o:
                rep["overlaps"].append(dict(set=f"{n}&{m}", n_index_overlap=len(o)))
    rep["ok"] = not rep["overlaps"]
    rep["n_previous_idx"] = len(prev_idx)
    return rep


# ------------------------------------------------------------------ axis
def unit(v):
    v = np.asarray(v, np.float64)
    return v / (np.linalg.norm(v) + 1e-30)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


def mean_diff(X, y):
    X = np.asarray(X, np.float64); y = np.asarray(y)
    return unit(X[y == 1].mean(0) - X[y == 0].mean(0))


def separation(X, y, u):
    s = np.asarray(X, np.float64) @ u
    y = np.asarray(y)
    return float(s[y == 1].mean() - s[y == 0].mean())


def onset_window_positions(gens, k=None, min_tokens=None):
    """Gemini Idea 5 onset tokens (Fable must-fix 1). For each looping generation with a flag-independent onset o (r1s1_lib.onset_run,
    which fires about 9 tokens AFTER copying starts), walk back from o while the previous token closes a repeated 3-gram; from that point
    p, the window is the last k tokens before p that do NOT close a repeated 3-gram. Loops with fewer than min_tokens such tokens are
    skipped. Returns ([(gen index, pos)], n_loops_kept)."""
    k = AX["onset_window"] if k is None else k
    mn = AX["onset_min_tokens"] if min_tokens is None else min_tokens
    out, kept = [], 0
    for gi, g in enumerate(gens):
        if not g["loop"]:
            continue
        o = R.onset_run(g["ids"])
        if o is None:
            continue
        r3 = R.repeat_mask(g["ids"], n=3); p = o
        while p > 0 and r3[p - 1]:
            p -= 1
        w = [t for t in range(p) if not r3[t]][-k:]
        if len(w) < mn:
            continue
        kept += 1; out += [(gi, t) for t in w]
    return out, kept


def productive_positions(gen):
    """Step 0 act definition: non-repeat tokens at positions [32, 512) of one generation."""
    rep = R.repeat_mask(gen["ids"])
    return [t for t in range(R.POS_LO, min(R.POS_HI, len(gen["ids"]))) if not rep[t]]


# ------------------------------------------------------------------ drift
def drift_stats(Mk, Mb, u, sep, B=None, seed=0):
    """Mk, Mb: (n_texts, d) per-text mean residual (productive tokens of base rp texts) under adapter k and under base; rows with no
    tokens are all-zero in Mb and are dropped. drift = mean_t <Mk_t - Mb_t, u> / sep (sep = base loop-minus-productive separation
    along u). Returns raw and normalised drift with a text bootstrap CI, and the total shift norm (competitor)."""
    B = RA["B"] if B is None else B
    ok = np.abs(Mb).sum(1) > 0
    d = (np.asarray(Mk, np.float64)[ok] - np.asarray(Mb, np.float64)[ok])
    p = d @ u
    tot = np.linalg.norm(d.mean(0))
    rng = np.random.default_rng(seed); n = len(p)
    bs = p[rng.integers(0, n, size=(B, n))].mean(1)
    return dict(raw=float(p.mean()), norm=float(p.mean() / sep), ci_norm=[float(np.percentile(bs, 2.5) / sep), float(np.percentile(bs, 97.5) / sep)],
                total_shift_norm=float(tot), axis_share=float(abs(p.mean()) / (tot + 1e-30)), n_texts=int(n))


# ------------------------------------------------------------------ rank statistics
def ranks(x):
    from scipy.stats import rankdata
    return rankdata(np.asarray(x, float))


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def partial_spearman(x, y, z):
    """Partial rank correlation of x and y given z: Pearson partial correlation of the ranks."""
    rx, ry, rz = ranks(x), ranks(y), ranks(z)
    if min(np.std(rx), np.std(ry), np.std(rz)) == 0:
        return float("nan")
    c = np.corrcoef([rx, ry, rz]); a, b, cc = c[0, 1], c[0, 2], c[1, 2]
    den = (1 - b * b) * (1 - cc * cc)
    return float((a - b * cc) / np.sqrt(den)) if den > 1e-12 else float("nan")


def boot_stat(fn, arrays, B=None, seed=None, level=0.95, clusters=None):
    """Percentile bootstrap of fn(*arrays). Unit = adapter (rows) or, with clusters (one label per row), whole training runs.
    Draws with fewer than 4 distinct rows or a nan statistic are dropped; the share dropped is reported (> 5% -> defined False)."""
    B = RA["B"] if B is None else B; seed = RA["seed"] if seed is None else seed
    arrays = [np.asarray(a, float) for a in arrays]; n = len(arrays[0]); rng = np.random.default_rng(seed); vals = []
    if clusters is not None:
        lab = np.asarray(clusters); groups = [np.where(lab == g)[0] for g in sorted(set(lab.tolist()))]
    for _ in range(B):
        if clusters is None:
            ix = rng.integers(0, n, n)
        else:
            ix = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        if len(set(ix.tolist())) < 4:
            continue
        v = fn(*[a[ix] for a in arrays])
        if np.isfinite(v):
            vals.append(v)
    drop = 1 - len(vals) / B; al = (1 - level) / 2 * 100
    if not vals:
        return dict(lo=None, hi=None, dropped=drop, defined=False)
    return dict(lo=float(np.percentile(vals, al)), hi=float(np.percentile(vals, 100 - al)), dropped=float(drop), defined=bool(drop <= 0.05))


# ------------------------------------------------------------------ onset rate, robustness rows (Fable must-fixes 5, 6; should-fix 1)
def onset_rate(gens):
    """Flag-independent onset rate per 1,000 pre-onset tokens (r1s1_lib.onset_events: onset = first run of 10 repeat tokens)."""
    on, ex, _, _ = R.onset_events(gens)
    return float(1000 * on.sum() / max(ex.sum(), 1))


def within_run_spearman(x, y, runs):
    """Spearman with run-centred ranks: global ranks minus the run's mean rank, then Pearson (runs of size 1 contribute 0)."""
    rx, ry = ranks(x), ranks(y); lab = np.asarray(runs)
    for g in set(lab.tolist()):
        k = lab == g; rx[k] -= rx[k].mean(); ry[k] -= ry[k].mean()
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def robust_tier(label, cluster_ci, loro_min, s4m):
    """ROBUST iff PASS-PREDICTOR AND run-cluster CI lo > 0 AND leave-one-run-out min Spearman >= robust.loro_min AND the 4M
    cross-section Spearman > 0; FRAGILE for any other PASS; None otherwise. Wording only; the kill lines are unchanged."""
    if label != "PASS-PREDICTOR":
        return None
    r = RA["robust"]
    ok = bool(cluster_ci and cluster_ci.get("defined") and cluster_ci["lo"] > 0 and np.isfinite(loro_min) and loro_min >= r["loro_min"]
              and np.isfinite(s4m) and s4m > r["s4m_min"])
    return "ROBUST" if ok else "FRAGILE"


# ------------------------------------------------------------------ S3a label
def s3a_label(complete, axis_valid, loops, drift, gain, runs):
    """Pre-registered S3a decision (first match wins): INCOMPLETE, AXIS-INVALID, NO-SPREAD, KILL-PREDICTOR (Spearman(drift, greedy
    loops) < spearman_min), KILL-UNDERFIT (partial Spearman given q1 gain: adapter-bootstrap CI lo <= 0 or undefined), PASS-PREDICTOR."""
    out = dict(spearman=None, partial=None)
    if not complete:
        return "INCOMPLETE", out
    if not axis_valid:
        return "AXIS-INVALID", out
    loops = np.asarray(loops, float)
    if loops.max() - loops.min() < RA["min_loop_spread"]:
        return "NO-SPREAD", out
    rho = spearman(drift, loops); pr = partial_spearman(drift, loops, gain)
    ci = boot_stat(partial_spearman, [drift, loops, gain], level=RA["partial_ci_level"])
    cl = boot_stat(partial_spearman, [drift, loops, gain], level=RA["partial_ci_level"], clusters=runs)
    out.update(spearman=rho, partial=pr, partial_ci=ci, partial_ci_cluster=cl, n=int(len(loops)))
    if not np.isfinite(rho) or rho < RA["spearman_min"]:
        return "KILL-PREDICTOR", out
    if not ci["defined"] or ci["lo"] <= 0:
        return "KILL-UNDERFIT", out
    return "PASS-PREDICTOR", out


# ------------------------------------------------------------------ steering
def find_layer(core, l):
    """The decoder layer module whose output is hidden_states[l + 1] (name ends with 'layers.<l>', class *DecoderLayer)."""
    hits = [m for n, m in core.named_modules() if n.endswith(f"layers.{l}") and "DecoderLayer" in type(m).__name__]
    if len(hits) != 1:
        raise RuntimeError(f"decoder layer {l} not found uniquely ({len(hits)})")
    return hits[0]


class Steer:
    """Adds a constant vector v to the output of decoder layer l at EVERY position (prompt and generated, also under the KV cache).
    v is cast to the hidden-state dtype on the fly. remove() restores the model exactly (hook-only, no weight change)."""
    def __init__(self, core, layer, v):
        import torch
        self.v = torch.as_tensor(np.asarray(v, np.float32))
        self.h = find_layer(core, layer).register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        if isinstance(out, tuple):
            return (out[0] + self.v.to(out[0].device, out[0].dtype),) + tuple(out[1:])
        return out + self.v.to(out.device, out.dtype)

    def remove(self):
        self.h.remove()


def random_unit_orthogonal(u, seed, layer):
    return R.random_orthogonal(u, seed, layer)


def steer_vectors(u_axis, u_onset, u_pc, delta_A, mean_shift_A, c_star, sep, layer, seeds, adc_run=True):
    """Pre-registered vectors (residual space, raw units; Fable must-fixes 2 and 4, should-fix 6).
    ADC = -delta_A u (exact cancellation of A's mean drift along u; only if adc_run, i.e. delta_A > 0 with its CI); RD<s> at |delta_A|.
    AFC = -(mean m_A - mean m_base) (the FULL mean-shift cancel at the layer; reported arm).
    With a dose c* (absolute units, chosen on DEV): AST = -c* sep u; AON = -c* sep u_onset; APC = -c* sep u_pc (top principal direction of
    productive states orthogonal to u); RS<s> = random unit directions orthogonal to u at norm c* sep. Random directions: seeds s, layer."""
    u = unit(u_axis); v = {"AFC": -np.asarray(mean_shift_A, np.float64)}
    if adc_run:
        v["ADC"] = -delta_A * u
    if c_star is not None:
        n = c_star * sep
        v.update(AST=-n * u, AON=-n * unit(u_onset), APC=-n * unit(u_pc))
    for s in seeds:
        q = random_unit_orthogonal(u, s, layer)
        if adc_run:
            v[f"RD{s}"] = -abs(delta_A) * q
        if c_star is not None:
            v[f"RS{s}"] = -c_star * sep * q
    return v


def top_pc_orthogonal(X, u):
    """Top principal direction of the rows of X after projecting out u (unit, sign: largest |entry| positive)."""
    u = unit(u); Xc = np.asarray(X, np.float64); Xc = Xc - Xc.mean(0); Xc = Xc - np.outer(Xc @ u, u)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False); v = Vt[0] - (Vt[0] @ u) * u
    v = unit(v); j = int(np.argmax(np.abs(v)))
    return v if v[j] >= 0 else -v


# ------------------------------------------------------------------ dose rule (on DEV, dev prompts)
def choose_dose(rows, grid=None):
    """rows: {c: dict(f=fraction of DEV's dev excess removed or None, copy_drop=pp drop of copy ok vs unsteered DEV, short, ramble,
    retained=retained q1 gain of DEV under the vector)}. c* = smallest grid c with f >= dose.f_target, copy_drop <= dose.copy_drop_max,
    no SHORT, no RAMBLE, retained >= dose.retained_min (should-fix 3); else the admissible c with the largest f (ties -> smaller c);
    else None (AST/AON/APC not run, reported)."""
    D = ST["dose"]; grid = D["grid"] if grid is None else grid
    adm = [a for a in grid if a in rows and rows[a]["f"] is not None and rows[a]["copy_drop"] <= D["copy_drop_max"] + 1e-12
           and not rows[a]["short"] and not rows[a]["ramble"] and rows[a].get("retained") is not None
           and rows[a]["retained"] >= D["retained_min"] - 1e-12]
    hit = [a for a in adm if rows[a]["f"] >= D["f_target"]]
    if hit:
        return min(hit), "target"
    if adm:
        best = max(rows[a]["f"] for a in adm)
        return min(a for a in adm if rows[a]["f"] == best), "best-admissible"
    return None, "none-admissible"


# ------------------------------------------------------------------ S3b metrics
def flags(gens, key="loop"):
    if key == "not_clean":
        return np.array([R.not_clean(g) for g in gens], np.int64)
    if key == "short":
        return np.array([g["n_new"] < RB["clean_min_tokens"] for g in gens], np.int64)
    return np.array([bool(g[key]) for g in gens], np.int64)


def contrast(ref_gens, arm_gens, key="loop", level=0.95):
    d = R.paired_diff(flags(ref_gens, key), flags(arm_gens, key), level, B=RB["B"], seed=RB["seed"])
    return dict(d, zone="ARM-BETTER" if d["lo"] > 0 else ("REF-BETTER" if d["hi"] < 0 else "INCONCLUSIVE"), key=key)


def fraction(a_gens, e_gens, b_gens):
    return R.fraction_removed(flags(a_gens), flags(e_gens), flags(b_gens), B=RB["B"], seed=RB["seed"])


def guards(a_gens, e_gens):
    """Degenerate-cure guards (R1S1 fix 3, same definitions): not-clean contrast A -> arm must be ARM-BETTER; RAMBLE = hit-limit
    contrast A -> arm REF-BETTER; SHORT = share of outputs < 50 tokens above A's by > short_max_pp."""
    nc = contrast(a_gens, e_gens, "not_clean"); hit = contrast(a_gens, e_gens, "hit_limit")
    sh = float(flags(e_gens, "short").mean() - flags(a_gens, "short").mean())
    return dict(not_clean=nc, hit=hit, short_rise=sh, clean_ok=nc["zone"] == "ARM-BETTER", ramble=hit["zone"] == "REF-BETTER",
                short=bool(sh > RB["short_max_pp"] / 100 + 1e-12))


def copy_damage(ref_rows, arm_rows, base_ok_rate):
    """d = ok-rate(ref) - ok-rate(arm) on the same copy prompts (paired bootstrap). margin = max(copy_margin_min_pp, 2 x binomial SE of
    the BASE ok rate at this n) (frozen formula; the value comes from base's own run). COPY-DAMAGE iff point > margin (Fable must-fix 7a:
    the margin is the noise allowance; the CI is reported only)."""
    x = np.array([r["ok"] for r in ref_rows], np.int64); y = np.array([r["ok"] for r in arm_rows], np.int64); n = len(x)
    d = R.paired_diff(x, y, 0.95, B=RB["B"], seed=RB["seed"])
    se = np.sqrt(max(base_ok_rate * (1 - base_ok_rate), 1e-12) / n)
    m = max(RB["copy_margin_min_pp"] / 100, 2 * se)
    pt = d["point"] / n
    return dict(point=pt, lo=d["lo"] / n, hi=d["hi"] / n, margin=float(m), damage=bool(pt > m + 1e-12))


def retained(gain_arm, gain_A):
    return float(gain_arm / gain_A) if gain_A > 0 else None


def random_band(arm_gens, rand_gens_list):
    """DIRECTION-SPECIFIC iff the arm has fewer greedy loops than EVERY norm-matched random direction (paired 95%, d = loops(random) -
    loops(arm), lo > 0 for each) and fewer loops than the best random direction (point)."""
    cs = [contrast(r, arm_gens) for r in rand_gens_list]
    best = min(int(flags(r).sum()) for r in rand_gens_list) if rand_gens_list else None
    spec = bool(rand_gens_list) and all(c["zone"] == "ARM-BETTER" for c in cs) and int(flags(arm_gens).sum()) < best
    return dict(n_random=len(rand_gens_list), contrasts=cs, best_random_loops=best, specific=spec,
                random_loops=[int(flags(r).sum()) for r in rand_gens_list])


def s3b_label(arm, complete, f, ret, copy, g, band, s3a_pass, copy_informative=True, cancel_ok=True):
    """Per arm (ADC = the causal test, AST = the steering arm). First match wins:
    NOT-ELIGIBLE (S3a not PASS), INCOMPLETE, INVALID (ADC only: realised cancellation at the layer outside [0.8, 1.2] of delta_A, must-fix
    3), KILL-CAUSE / NOT-A-CURE (f point < f_min), KILL-COST (retained < retained_min), KILL-COPY, DEGENERATE (clean guard fails, RAMBLE
    or SHORT), PROVISIONAL (random band not yet run), KILL-NONSPECIFIC (inside the random band), PASS-COPY-UNTESTED (base copy ok rate
    below copy_min_base_ok: never a pass, must-fix 7b), PASS (CAUSAL-PASS for ADC, STEER-PASS for AST)."""
    kill_f = "KILL-CAUSE" if arm == "ADC" else "NOT-A-CURE"
    if not s3a_pass:
        return "NOT-ELIGIBLE"
    if not complete:
        return "INCOMPLETE"
    if arm == "ADC" and not cancel_ok:
        return "INVALID"
    if f is None or f.get("point") is None or f["point"] < RB["f_min"]:
        return kill_f
    if ret is None or ret < RB["retained_min"]:
        return "KILL-COST"
    if copy is None:
        return "INCOMPLETE"
    if copy["damage"]:
        return "KILL-COPY"
    if not g["clean_ok"] or g["ramble"] or g["short"]:
        return "DEGENERATE"
    if band is None:
        return "PROVISIONAL"
    if not band["specific"]:
        return "KILL-NONSPECIFIC"
    if not copy_informative:
        return "PASS-COPY-UNTESTED"
    return "CAUSAL-PASS" if arm == "ADC" else "STEER-PASS"


def band_complete(present_by_arm, required_by_arm):
    """FINAL iff, for every arm that triggered chain b2, all of its random-direction files are present (Fable must-fix 8)."""
    return all(present_by_arm.get(a, False) for a, r in required_by_arm.items() if r)


def chain_b2_required(f_by_arm):
    """Random band chain is required iff ADC or AST reaches the f line (point >= f_min) in chain b1."""
    return {a: bool(f and f.get("point") is not None and f["point"] >= RB["f_min"]) for a, f in f_by_arm.items()}


def copy_readout_reading(st_gens, on_gens, st_copy, on_copy):
    """Gemini Idea 5 (reported, no gate): COPY-READOUT-SUPPORTED iff AON removes at least as many loops as AST (paired contrast
    AST -> AON not REF-BETTER) AND AST has copy damage while AON has none; AXIS-NOT-JUST-COPY iff AST beats AON on loops (contrast
    AON -> AST ARM-BETTER) and AST has no copy damage; else NEITHER."""
    c = contrast(on_gens, st_gens)
    if c["zone"] != "ARM-BETTER" and st_copy["damage"] and not on_copy["damage"] and contrast(st_gens, on_gens)["zone"] != "REF-BETTER":
        return "COPY-READOUT-SUPPORTED", c
    if c["zone"] == "ARM-BETTER" and not st_copy["damage"]:
        return "AXIS-NOT-JUST-COPY", c
    return "NEITHER", c
