"""LOCAL-FT D3b: one KL-to-base arm family on top of the frozen D3 Arm A recipe (40_LOOP_ROOTCAUSE rank 2, LwF-style).
Shared logic only: fresh q5b draw, blind-read positions, the chunked CE + KL loss (base logits from an adapter-disabled forward under
no_grad, no backward through the base), the KL-to-base eval on q1 rows, labels, human-gate eligibility, kill lines, the sequential
K05 trigger, the q5c replicate, the deliverable rule and the analytic memory estimate.
Frozen D3/D1 code is IMPORTED, never modified: d3_lib (q5 gate, factor zone, gates, generation), ft_lib (data, NLL, evals).
All new constants come from ../prereg_d3b.json (DRAFT); the D3 gates are read from the frozen ../prereg_d3.json through d3_lib."""
import os, sys, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import ft_lib as L
import d3_lib as D3

LINE = D3.LINE
P3B = json.load(open(os.environ.get("D3B_PREREG", os.path.join(LINE, "prereg_d3b.json"))))
DEFAULT_OUT = os.path.join(LINE, "results", "d3b")
D3_OUT = D3.DEFAULT_OUT                      # frozen D3 results: read-only references
ARMS = dict(P3B["kl"]["lambdas"])            # {"K05": 0.5, "K10": 1.0}
ARM_ORDER = list(P3B["kl"]["arm_order"])     # ["K10", "K05"]: K05 runs only if K10 is a replicated/confirmed PASS (Fable fix 1)
G3 = D3.G3                                   # D3 gates, unchanged (asserted equal to prereg_d3b.gates in the tests)
HG = P3B["human_gate"]


# ------------------------------------------------------------------ fresh q5b prompts
def make_q5_d3b(tr_instr, te_instr, te_input, d1sp, d3_q5, sd_user_texts, n, seed):
    """Fresh q5b prompt indices into the test split (rule: prereg_d3b data.q5_d3b_rule). Returns (sorted indices, n_candidates).
    Excluded: D1 q1/q5 and D3 q5 indices; any normalised instruction text equal to one of those, to any train-split instruction,
    or to any SD-pool user text; duplicates inside the candidate list (first kept). Same q5-like filter as D1/D3."""
    excl_idx = set(d1sp["q1_test_idx"]) | set(d1sp["q5_test_idx"]) | set(d3_q5)
    excl_txt = {D3.norm(te_instr[i]) for i in excl_idx} | {D3.norm(x) for x in tr_instr} | set(sd_user_texts)
    seen, cand = set(), []
    for i in range(len(te_instr)):
        if i in excl_idx or not D3.q5_like(te_instr[i], te_input[i]):
            continue
        t = D3.norm(te_instr[i])
        if t in excl_txt or t in seen:
            continue
        seen.add(t); cand.append(i)
    return sorted(random.Random(seed).sample(cand, n)), len(cand)


def blind_positions(n_q5, n_blind, seed):
    """Positions (0-based, into the sorted q5b list) whose outputs go to the blind read; fixed before any data."""
    return sorted(random.Random(seed).sample(range(n_q5), n_blind))


def char3_max_cos(queries, refs):
    """Max character-3-gram cosine of each query against refs (count vectors). Reported only (near-duplicate check)."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize
    v = CountVectorizer(analyzer="char", ngram_range=(3, 3)).fit(list(refs) + list(queries))
    R = normalize(v.transform(refs)); Q = normalize(v.transform(queries))
    return np.asarray((Q @ R.T).max(axis=1).todense()).ravel()


# ------------------------------------------------------------------ CE + KL-to-base loss (chunked)
def _chunk_ce_kl(w, h, hb, y):
    """One vocabulary chunk. h: adapter hidden states (grad), hb: base hidden states (no grad), y: labels.
    Returns per-token CE and per-token KL(p_base || p_theta) = sum_v pb (log pb - log p_theta). The base part runs under no_grad,
    so no gradient reaches the base path; pb is a constant for autograd. Only one fp32 [chunk, V] base tensor (pb) stays alive."""
    logits = (h @ w.t()).float()
    logp = F.log_softmax(logits, -1)
    ce = -logp.gather(1, y[:, None]).squeeze(1)
    with torch.no_grad():
        lpb = F.log_softmax((hb @ w.t()).float(), -1)
        pb = lpb.exp()
        negent = (pb * lpb).sum(-1)
        del lpb
    kl = negent - (pb * logp).sum(-1)
    return ce, kl


def base_hidden(pm, core, ids, att, m):
    """Base-model hidden states at the supervised positions (shifted by one, boolean mask m), adapter disabled, no grad."""
    with torch.no_grad(), pm.disable_adapter():
        return core.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1][m].detach()


def weighted_nll_kl(pm, core, ids, att, lab, Wm, grad, chunk=None):
    """D3 Arm A loss terms plus the KL term, on the supervised positions only (same boolean-mask order as d3_lib.weighted_nll).
    Returns (ce vector, kl vector, weights). Training loss = sum_i w_i (ce_i + lambda kl_i) / sum_i w_i (prereg_d3b kl.loss).
    chunk defaults to the frozen D3 training.loss_chunk_tokens (256, deviation D4); the CE and KL share one logits tensor per chunk."""
    chunk = D3.P3["training"]["loss_chunk_tokens"] if chunk is None else chunk
    y = lab[:, 1:]; m = y != -100
    hb = base_hidden(pm, core, ids, att, m)
    h = core.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
    hs, ys = h[m], y[m]
    w = core.lm_head.weight
    ces, kls = [], []
    for s in range(0, hs.shape[0], chunk):
        args = (w, hs[s:s + chunk], hb[s:s + chunk], ys[s:s + chunk])
        ce, kl = checkpoint(_chunk_ce_kl, *args, use_reentrant=False) if grad else _chunk_ce_kl(*args)
        ces.append(ce); kls.append(kl)
    wv = Wm.to(hs.device)[:, 1:][m]
    return torch.cat(ces), torch.cat(kls), wv


@torch.no_grad()
def eval_klbase(pm, core, tok, rows, device, maxlen, budget=8192, chunk=256):
    """Manipulation check: per-token KL(p_base || p_model) on the supervised positions of `rows` (teacher forced; the q1 rows).
    Same encoding, sorting and batching as ft_lib.eval_nll, so every model sees identical batches. Returns per-row kl_sum, ntok, ok
    and the pooled mean KL per supervised token."""
    enc = [(k, L.encode_row(tok, a, b, c, maxlen)) for k, (a, b, c) in enumerate(rows)]
    enc = [(k, e) for k, e in enc if e is not None]
    enc.sort(key=lambda x: len(x[1][0]))
    kls = np.zeros(len(rows)); ntok = np.zeros(len(rows)); ok = np.zeros(len(rows), bool)
    cuda = "cuda" in str(device)
    core.eval(); i = 0
    while i < len(enc):
        j = i
        while j < len(enc) and len(enc[j][1][0]) * (j - i + 1) <= budget:
            j += 1
        j = max(j, i + 1)
        grp = enc[i:j]; i = j
        ids, att, lab, _ = L.collate([e for _, e in grp], tok.pad_token_id, device)
        with torch.autocast(device_type="cuda" if cuda else "cpu", dtype=torch.bfloat16, enabled=cuda):
            Wm = torch.ones_like(lab, dtype=torch.float32)
            _, kl, _ = weighted_nll_kl(pm, core, ids, att, lab, Wm, grad=False, chunk=chunk)
        rows_of = torch.arange(ids.shape[0], device=ids.device)[:, None].expand_as(lab[:, 1:])[lab[:, 1:] != -100]
        s = torch.zeros(len(grp), dtype=torch.float64, device=kl.device).index_add_(0, rows_of, kl.double()).cpu().numpy()
        for q, (k, (idl, n)) in enumerate(grp):
            kls[k] = s[q]; ntok[k] = len(idl) - n; ok[k] = True
    tot = float(ntok[ok].sum())
    return dict(kl_sum=kls.tolist(), ntok=ntok.tolist(), ok=ok.tolist(), mean_kl_per_token=float(kls[ok].sum() / max(tot, 1.0)))


# ------------------------------------------------------------------ memory (CPU analytic estimate; the GPU memprobe measures it)
def peak_estimate_gib(measured_ce_peak_gib, chunk, vocab, extra_fp32_buffers=None):
    """PROJECTION. The KL path adds, per vocabulary chunk, fp32 [chunk, V] buffers on top of the measured D3 chunk-256 CE peak:
    in the no_grad base block log_softmax + pb + the product (3 alive at its peak, then only pb survives); in the grad block the
    pb*logp product and, in backward, the KL gradient wrt logp. Counted conservatively as 4 extra buffers alive together.
    Base hidden states at supervised positions (<= 1,024 x 1,024 bf16 = 2 MiB) are negligible."""
    k = P3B["memory"]["extra_fp32_chunk_buffers"] if extra_fp32_buffers is None else extra_fp32_buffers
    buf = chunk * vocab * 4 / 2 ** 30
    return dict(chunk_buffer_gib=buf, extra_gib=k * buf, peak_gib=measured_ce_peak_gib + k * buf)


def probe_microbatches(plan, lengths, n_mb):
    """The n_mb largest micro-batches of the plan by padded size (rows x longest row), ties by real tokens: the memprobe set."""
    def key(mb):
        ls = [lengths[r] for r in mb]
        return (len(ls) * max(ls), sum(ls))
    order = sorted(range(len(plan)), key=lambda i: key(plan[i]), reverse=True)
    return [plan[i] for i in order[:n_mb]]


def memprobe_choice(attempts, limit):
    """Fable fix 4. attempts: list of dicts (chunk, oom, peak_gib) in the order tried (256, then 128). The chosen chunk is the first
    attempt without OutOfMemoryError and with allocated peak <= limit; None if neither passes."""
    for a in attempts:
        if not a["oom"] and a["peak_gib"] <= limit:
            return a["chunk"]
    return None


# ------------------------------------------------------------------ statistics, labels, gates
def factor_zone_kl(a_gens, k_gens, flag="loop"):
    """F = count(A) - count(KL) on the same prompts (d3_lib.factor_zone with B := the KL arm). KL-BETTER iff lo > 0; A-BETTER iff
    hi < 0; else INCONCLUSIVE (EQUIVALENT sub-label iff the interval lies inside [-5, 5])."""
    z = D3.factor_zone(a_gens, k_gens, flag)
    z["zone"] = {"B-BETTER": "KL-BETTER", "A-BETTER": "A-BETTER"}.get(z["zone"], z["zone"])
    return z


def anchor_ok(kl_arm, kl_a):
    """Guard (point; not expected to fire): the KL arm is closer to the base than A on the q1 rows."""
    return kl_arm < kl_a


def ratio_boot(r_k, r_a, B=2000, seed=0):
    """Ratio of pooled per-token KL (model K over A) with rows resampled jointly (paired by row/prompt). r_*: klbase/klgen dicts."""
    ok = np.array(r_k["ok"]) & np.array(r_a["ok"])
    kk, nk = np.array(r_k["kl_sum"])[ok], np.array(r_k["ntok"])[ok]
    ka, na = np.array(r_a["kl_sum"])[ok], np.array(r_a["ntok"])[ok]
    idx = np.random.default_rng(seed).integers(0, len(kk), size=(B, len(kk)))
    rb = (kk[idx].sum(1) / nk[idx].sum(1)) / (ka[idx].sum(1) / na[idx].sum(1))
    return dict(point=float((kk.sum() / nk.sum()) / (ka.sum() / na.sum())), ci=[float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))])


def replicate_pass(cell_b, base_b, cell_c, base_c):
    """Fable fix 2: pooled 400-prompt rule (q5b + q5c, rp): loop D <= 10, hit D <= 10, Thai drop <= 0.05 (mean over the 400)."""
    R = P3B["replicate"]
    loop_d = sum(g["loop"] for g in cell_b + cell_c) - sum(g["loop"] for g in base_b + base_c)
    hit_d = sum(g["hit_limit"] for g in cell_b + cell_c) - sum(g["hit_limit"] for g in base_b + base_c)
    thai = float(np.mean([g["thai_ratio"] for g in base_b + base_c]) - np.mean([g["thai_ratio"] for g in cell_b + cell_c]))
    q5c_gate = D3.q5_gate(cell_c, base_c)
    ok = loop_d <= R["pooled_loop_max"] and hit_d <= R["pooled_hit_max"] and thai <= R["pooled_thai_max_drop"] + 1e-12
    return {"pooled_loop_d": int(loop_d), "pooled_hit_d": int(hit_d), "pooled_thai_drop": thai, "n": len(cell_b) + len(cell_c),
            "q5c_alone": {k: q5c_gate[k] for k in ("loop", "hit", "thai", "point_pass", "tier")}, "pass": bool(ok)}


def grade(cell):
    """Deliverable grade of a cell: None (not PASS on q5b), CONFIRMED (tier PASS-CONFIRMED, no replicate needed), PENDING (PASS-POINT,
    replicate not measured yet), REPLICATED / NOT-REPLICATED (pooled-400 rule)."""
    if cell.get("status") != "PASS":
        return None
    if cell.get("tier") == "PASS-CONFIRMED":
        return "CONFIRMED"
    r = cell.get("replicate")
    if not r or r.get("pass") is None:
        return "PENDING"
    return "REPLICATED" if r["pass"] else "NOT-REPLICATED"


def k05_triggered(k10_grade):
    """Fable fix 1: K05 (chain 2) runs only if K10 4M is a deliverable-grade PASS (CONFIRMED or REPLICATED)."""
    return k10_grade in ("CONFIRMED", "REPLICATED")


def required_arms(k10_grade):
    return ["K10", "K05"] if k05_triggered(k10_grade) else ["K10"]


def outcome_label(base_rp_loop, complete, anchors, status, status_a, zones, fpoints):
    """First match wins (prereg_d3b outcome_labels). anchors/status/zones/fpoints: dicts over the required arms.
    zones = rp factor zone (A vs KL arm); fpoints = point of loop(A) - loop(KL arm). Suffixes are added by label_suffix."""
    if base_rp_loop is not None and base_rp_loop > G3["base_invalid_rp_loops"]:
        return "INVALID-BASE"
    if not complete:
        return "INCOMPLETE"
    arms = list(status)
    if not any(anchors[k] for k in arms):
        return "INVALID-ANCHOR"
    passing = [k for k in arms if status[k] == "PASS"]
    if passing:
        if status_a == "PASS":
            return "KL-PASS-A-ALSO-PASSES"
        if any(zones[k] == "KL-BETTER" for k in passing):
            return "KL-FIXES-1SEED"
        return "KL-PASS-FACTOR-UNRESOLVED"
    if any(zones[k] == "KL-BETTER" for k in arms):
        return "KL-HELPS-NOT-ENOUGH"
    if all(fpoints[k] <= P3B["outcome_params"]["no_effect_max_point_gain"] for k in arms):
        return "NO-EFFECT"
    return "INCONCLUSIVE"


PASS_LABELS = ("KL-PASS-A-ALSO-PASSES", "KL-FIXES-1SEED", "KL-PASS-FACTOR-UNRESOLVED")


def label_suffix(label, lead_grade, costly):
    """Pass labels carry the replicate result of the lead passing cell (Fable fix 2) and -COSTLY (fix 6)."""
    if not label.startswith(PASS_LABELS):
        return label
    label += {"REPLICATED": "-REPLICATED", "NOT-REPLICATED": "-NOT-REPLICATED", "CONFIRMED": "-CONFIRMED", "PENDING": "-REPLICATE-PENDING"}.get(lead_grade, "")
    return label + ("-COSTLY" if costly else "")


def counts_as_kl_evidence(label):
    """Only these labels may be written up as 'KL lowers rp loops'; INCONCLUSIVE never counts as a pass or as evidence;
    a pass that was NOT-REPLICATED is not evidence either."""
    return label.startswith(("KL-FIXES", "KL-HELPS-NOT-ENOUGH")) and "NOT-REPLICATED" not in label and "REPLICATE-PENDING" not in label


def reading(label, fz_by_arm):
    """Fable fix 5: the wording that may be written for the label."""
    R = P3B["outcome_readings"]
    if label.startswith("NO-EFFECT"):
        eq = fz_by_arm and all(z.get("equivalent") or (z["lo"] >= -5 and z["hi"] <= 5) for z in fz_by_arm.values())
        return R["NO-EFFECT-EQUIVALENT"] if eq else R["NO-EFFECT"]
    for k in ("KL-FIXES-1SEED", "KL-PASS-FACTOR-UNRESOLVED", "KL-PASS-A-ALSO-PASSES", "KL-HELPS-NOT-ENOUGH", "INCONCLUSIVE", "INVALID-ANCHOR"):
        if label.startswith(k):
            return R[k]
    return None


def kl_cost(gain_k_boot, gain_a_boot, gain_k, gain_a):
    """KILL-KL-COST (suffix only; factor 0.75, Fable fix 6): fires iff hi of the paired q1 bootstrap of gain_K - 0.75 x gain_A < 0."""
    f = P3B["kill_lines_params"]["kl_cost_factor"]
    d = np.asarray(gain_k_boot) - f * np.asarray(gain_a_boot)
    lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
    point = gain_k - f * gain_a
    z = "FIRES" if hi < 0 else ("INCONCLUSIVE" if point < 0 else "DOES NOT FIRE")
    return dict(point=point, lo=lo, hi=hi, zone=z, factor=f)


def retained_fraction(gain_k_boot, gain_a_boot, gain_k, gain_a):
    """gain_KL / gain_A with the paired q1 bootstrap interval (reported; fix 6). Lower bound by concavity: 1/(1+lambda)."""
    r = np.asarray(gain_k_boot) / np.asarray(gain_a_boot)
    return dict(point=gain_k / gain_a, ci=[float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))])


def human_eligible(cell, a_loops):
    """Secondary (human) gate eligibility of a KL 4M cell (prereg_d3b human_gate.eligibility, Fable fix 3): the primary q5 point rule
    fails ONLY on loops, by at most 3 (loop D in 6..8), hit D <= 5, Thai ok, every non-q5 gate passes, q1 lower bound > 0, AND the
    cell has strictly fewer rp loops than A_4M on q5b (point F >= 1)."""
    g = cell.get("q5_gate")
    if not g or "gate_pass" not in cell or "gain_ci" not in cell or a_loops is None:
        return False
    tol = G3["q5_loop_max_rise_count"]
    return bool((not g["point_pass"]) and tol < g["loop"]["point"] <= tol + HG["max_loop_excess_over_gate"]
                and g["hit"]["point_pass"] and g["thai"]["ok"] and all(cell["gate_pass"].values()) and cell["gain_ci"][0] > 0
                and g["arm"]["loop"] < a_loops)


def human_pass(kl_usable, base_usable, n_kl, n_base):
    """Pre-stated pass line: n == 30 for both sources, KL usable >= 24 and base usable - KL usable <= 3 (usable after the detector
    floor: items flagged loop or hit-limit count as not usable)."""
    ok_n = n_kl == HG["n_items_per_source"] and n_base == HG["n_items_per_source"]
    return bool(ok_n and kl_usable >= HG["min_usable"] and base_usable - kl_usable <= HG["max_worse_than_base"])


def length_auc(base_lens, kl_lens):
    """P(a base item is longer than a KL item) + 0.5 P(tie), over all pairs (unpaired AUC): how much length could unmask the source."""
    b, k = np.asarray(base_lens, float)[:, None], np.asarray(kl_lens, float)[None, :]
    return float(((b > k).sum() + 0.5 * (b == k).sum()) / (b.size * k.size))


def deliverable(cells, req_arms, human_result, a_loops):
    """Deliverable over the KL 4M cells of the required arms (A is never a candidate). Verdicts: PASS (route primary: the lowest-q1
    cell graded CONFIRMED or REPLICATED; route secondary-human), PENDING-REPLICATE, PENDING-HUMAN, FAIL, INCOMPLETE.
    A cell that passed q5b and failed the replicate makes the deliverable FAIL with no human route (Fable fix 2)."""
    tags = [f"{k}_4M" for k in req_arms]
    have = [t for t in tags if "status" in cells.get(t, {})]
    missing = [t for t in tags if t not in have]
    g = {t: grade(cells[t]) for t in have}
    base = dict(missing=missing, human_cell=None, grades=g, best=None, tier=None, provisional=False, route=None)
    ok = [t for t in have if g[t] in ("CONFIRMED", "REPLICATED")]
    if ok:
        best = min(ok, key=lambda t: cells[t]["q1"])
        tier = cells[best]["tier"]
        return dict(base, verdict="PASS", route="primary", best=best, tier=tier, provisional=tier != "PASS-CONFIRMED",
                    label=f"PASS-PRIMARY ({tier}, {g[best]})")
    if any(v == "PENDING" for v in g.values()):
        return dict(base, verdict="PENDING-REPLICATE", label="PENDING-REPLICATE")
    if missing:
        return dict(base, verdict="INCOMPLETE", label="INCOMPLETE")
    if any(v == "NOT-REPLICATED" for v in g.values()):
        return dict(base, verdict="FAIL", label="FAIL (q5b point pass not replicated on q5c)")
    elig = [t for t in tags if human_eligible(cells[t], a_loops)]
    if not elig:
        return dict(base, verdict="FAIL", label="FAIL")
    chosen = min(elig, key=lambda t: (cells[t]["q5_gate"]["arm"]["loop"], cells[t]["q1"]))
    k = cells[chosen]["q5_gate"]["loop"]["point"]
    sec = dict(base, route="secondary-human", tier=cells[chosen]["tier"], provisional=True, human_cell=chosen)
    if human_result is None:
        return dict(sec, verdict="PENDING-HUMAN", label="PENDING-HUMAN")
    if human_result.get("cell") != chosen:
        raise ValueError(f"human_result is for {human_result.get('cell')}, the eligible cell is {chosen}")
    if human_result["pass"]:
        return dict(sec, verdict="PASS", best=chosen, label=f"PASS-SECONDARY (loop gate failed: +{k})")
    return dict(sec, verdict="FAIL", label=f"FAIL (source-masked read failed; loop gate failed: +{k})")


def park_decision(dv):
    """Owner decision 2026-11-14 encoded: one attempt; on deliverable FAIL LOCAL-FT is parked and written up."""
    return {"PASS": "SHIP (merged export) and write the note", "PENDING-HUMAN": "owner scores the source-masked page; then chain ship or park",
            "PENDING-REPLICATE": "run the q5c replicate steps (same chain); not a decision point",
            "FAIL": "PARK LOCAL-FT and write the note (no further 0.8B attempt)",
            "INCOMPLETE": "owner decides on one continuation chain; otherwise PARK"}[dv]
