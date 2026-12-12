"""LOCAL-FT D3 (DRAFT): anchored-SFT recipe test. Shared logic: splits, hygiene, mixing, EOS-weighted loss, LR schedule,
generation with explicit EOS ids, self-distillation filters, q5 gates (three-zone), factor test, outcome labels, export config.
All constants come from ../prereg_d3.json (DRAFT) and, for unchanged D1 items, ../prereg.json via ft_lib. ft_lib is imported,
never modified. Run with /home/user/flyproj/.venv/bin/python (ft_lib appends the vendored peft path itself)."""
import os, sys, json, re, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import ft_lib as L

HERE = L.HERE
LINE = os.path.normpath(os.path.join(HERE, ".."))
P3 = json.load(open(os.environ.get("D3_PREREG", os.path.join(LINE, "prereg_d3.json"))))
DEFAULT_OUT = os.path.join(LINE, "results", "d3")
D1_RESULTS = os.path.join(LINE, "results", "d1")          # read-only
EOS_IDS = list(P3["generation"]["eos_token_ids"])          # [248046 <|im_end|>, 248044 <|endoftext|>]
IM_END = EOS_IDS[0]
PAD_ID = EOS_IDS[1]
SD_OFF = 1_000_000                                         # row ids >= SD_OFF are self-distilled rows (index into sd_rows)
G1 = L.PREREG["gates"]
G3 = P3["gates"]
ACC = ["belebele_th", "xcopa_th", "xnli_th", "belebele_en", "mmlu_1000"]


def check_tok(tok):
    """The two stop ids must map as assumed; fails loudly if a different tokenizer is loaded."""
    assert tok.convert_tokens_to_ids("<|im_end|>") == IM_END, "im_end id"
    assert tok.convert_tokens_to_ids("<|endoftext|>") == PAD_ID, "endoftext id"
    assert tok.eos_token_id == IM_END and tok.pad_token_id == PAD_ID


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip()


# ------------------------------------------------------------------ splits
def d1_split():
    """Recompute the D1 split (same seeds, same function) -> q1 rows, D1 q5 rows, alpaca rows, train_order."""
    D = L.PREREG["data"]
    return L.make_splits(D["seed_train"], D["seed_eval"], D["n_q1"], D["n_q5"], D["n_alpaca"])


def q5_like(instr, inp):
    return not (isinstance(inp, str) and inp.strip()) and len(str(instr)) <= 300


def make_q5_d3(tr_instr, te_instr, te_input, d1sp, n, seed):
    """Fresh q5 prompt indices into the test split (rule in prereg_d3.json data.q5_d3_rule)."""
    excl_idx = set(d1sp["q1_test_idx"]) | set(d1sp["q5_test_idx"])
    excl_txt = {norm(te_instr[i]) for i in excl_idx} | {norm(x) for x in tr_instr}
    seen, cand = set(), []
    for i in range(len(te_instr)):
        if i in excl_idx or not q5_like(te_instr[i], te_input[i]):
            continue
        t = norm(te_instr[i])
        if t in excl_txt or t in seen:
            continue
        seen.add(t); cand.append(i)
    return sorted(random.Random(seed).sample(cand, n))


def make_sd_pool(prompt_len_fn, tr_instr, tr_input, te_instr, train_order, start, max_prompt, n_pool, seed):
    """Self-distillation prompt pool: train row ids (rule in prereg_d3.json data.sd_pool_rule). prompt_len_fn(row)->tokens."""
    test_txt = {norm(x) for x in te_instr}
    prefix_user = {norm(L.user_text(tr_instr[r], tr_input[r])) for r in train_order[:start]}
    cand = [r for r in train_order[start:] if norm(tr_instr[r]) not in test_txt
            and norm(L.user_text(tr_instr[r], tr_input[r])) not in prefix_user]
    random.Random(seed).shuffle(cand)
    pool, seen = [], set()
    for r in cand:
        u = norm(L.user_text(tr_instr[r], tr_input[r]))
        if u in seen:
            continue
        if prompt_len_fn(r) <= max_prompt:
            pool.append(r); seen.add(u)
            if len(pool) == n_pool:
                break
    return pool


# ------------------------------------------------------------------ hygiene / plans / mixing
def enc_hyg(tok, instr, inp, out, maxlen):
    """D3 hygiene: like ft_lib.encode_row but a row whose prompt + Output + <|im_end|> does not fit is DROPPED (None), never cut."""
    p = L.prompt_ids(tok, L.user_text(instr, inp))
    o = tok(str(out), add_special_tokens=False)["input_ids"] + [IM_END]
    if len(p) + len(o) > maxlen:
        return None
    return p + o, len(p)


def interleave(w_ids, s_ids, length, frac):
    """Merged order: next SD row iff (SD tokens + its length) <= frac * (all tokens + its length), else next Wangchan row.
    The SD share therefore never exceeds frac at any prefix; when one list runs out the other continues."""
    out, tw, ts, i, j = [], 0, 0, 0, 0
    while i < len(w_ids) or j < len(s_ids):
        if j < len(s_ids) and (i >= len(w_ids) or ts + length(s_ids[j]) <= frac * (tw + ts + length(s_ids[j]))):
            out.append(s_ids[j]); ts += length(s_ids[j]); j += 1
        else:
            out.append(w_ids[i]); tw += length(w_ids[i]); i += 1
    return out


def plan_steps(plan, length, mpb):
    """Optimizer steps (lists of micro-batches) + cumulative real tokens after each step."""
    steps = [plan[i:i + mpb] for i in range(0, len(plan), mpb)]
    cum, c = [], 0
    for s in steps:
        c += sum(length(r) for mb in s for r in mb); cum.append(c)
    return steps, cum


def ckpt_steps(cum, ckpts_M):
    """For each nominal checkpoint, the 1-based optimizer step at which cumulative real tokens first reach it (D1 rule)."""
    out = []
    for m in ckpts_M:
        k = next((i for i, c in enumerate(cum) if c >= m * 1e6), None)
        assert k is not None, f"plan too short for {m}M"
        out.append(k + 1)
    return out


def lr_at(step, peak, warmup, total):
    """step = 0-based optimizer step. Linear warm-up to peak over `warmup` steps, then linear decay reaching 0 at `total`."""
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * max(0.0, (total - step) / max(total - warmup, 1))


def weight_matrix(items, Lpad, w_eos):
    """items: list of (ids, n_prompt) as passed to ft_lib.collate. Float (B, Lpad): 1 on supervised positions, w_eos on the final
    supervised position when it is <|im_end|>, 0 on prompt and pad. Index-aligned with collate's labels."""
    W = torch.zeros((len(items), Lpad), dtype=torch.float32)
    for r, (ids, n) in enumerate(items):
        W[r, n:len(ids)] = 1.0
        if ids[-1] == IM_END:
            W[r, len(ids) - 1] = w_eos
    return W


def step_weight_total(items_per_mb, w_eos):
    """sum of weights over all supervised tokens of an optimizer step (denominator of the weighted loss)."""
    tot = 0.0
    for mb in items_per_mb:
        for ids, n in mb:
            tot += (len(ids) - n) + ((w_eos - 1.0) if ids[-1] == IM_END else 0.0)
    return tot


def weighted_nll(core, ids, att, lab, Wm, grad, chunk=None):
    """Per-token NLL at supervised positions (ft_lib.per_token_nll) and the matching weights (same boolean-mask order).
    Deviation D4: the vocab-projection chunk is training.loss_chunk_tokens (256) instead of ft_lib's default 1024. Per-token losses
    are independent of the chunking (same values up to kernel-shape rounding; lm_head is frozen), but the fp32 logits and their
    gradient for one chunk shrink from ~0.95 GiB each to ~0.24 GiB, which keeps training under the 0.92 memory cap (deviation D3)."""
    chunk = P3["training"]["loss_chunk_tokens"] if chunk is None else chunk
    v, rows = L.per_token_nll(core, ids, att, lab, chunk=chunk, grad=grad)
    m = lab[:, 1:] != -100
    w = Wm.to(v.device)[:, 1:][m]
    return v, w


# ------------------------------------------------------------------ generation (explicit EOS ids, always)
def tail_repeat(ids, n=10, k=3):
    if len(ids) < n:
        return False
    last = tuple(ids[-n:])
    return sum(1 for i in range(len(ids) - n + 1) if tuple(ids[i:i + n]) == last) >= k


@torch.no_grad()
def generate(core, tok, enc, max_new, rp, bs, device, cap_fn=None):
    """Greedy (optionally repetition-penalised) generation, thinking-off prompts given as token id lists `enc`.
    eos_token_id=EOS_IDS is ALWAYS passed explicitly (the model config's eos is 248044 only; see prereg_d3 generation.eos_note).
    cap_fn(longest_prompt_len)->max_new_tokens per batch (self-distillation); else max_new. Halves the batch on CUDA OOM.
    Returns per-prompt dicts: ids, text, hit_limit, n_new, cap, thai_ratio, loop, tail_repeat."""
    order = sorted(range(len(enc)), key=lambda k: len(enc[k]))
    res = [None] * len(enc)
    cuda = "cuda" in str(device)

    def run(grp):
        Lm = max(len(enc[k]) for k in grp)
        mn = max_new if cap_fn is None else cap_fn(Lm)
        ids = torch.full((len(grp), Lm), tok.pad_token_id, dtype=torch.long); att = torch.zeros_like(ids)
        for r, k in enumerate(grp):  # left padding
            ids[r, Lm - len(enc[k]):] = torch.tensor(enc[k]); att[r, Lm - len(enc[k]):] = 1
        kw = dict(repetition_penalty=rp) if rp != 1.0 else {}
        with torch.autocast(device_type="cuda" if cuda else "cpu", dtype=torch.bfloat16, enabled=cuda):
            out = core.generate(input_ids=ids.to(device), attention_mask=att.to(device), max_new_tokens=mn, do_sample=False,
                                eos_token_id=list(EOS_IDS), pad_token_id=tok.pad_token_id, **kw)
        out = out[:, Lm:].cpu().tolist()
        for r, k in enumerate(grp):
            g = out[r]; cut = next((q for q, t in enumerate(g) if t in EOS_IDS), None); gg = g if cut is None else g[:cut]
            txt = tok.decode(gg, skip_special_tokens=True)
            res[k] = dict(ids=gg, text=txt, hit_limit=cut is None, n_new=len(gg), cap=mn, thai_ratio=L.thai_ratio(txt),
                          loop=bool(L.loop_flag(gg)), tail_repeat=bool(tail_repeat(gg)))

    def safe(grp):
        try:
            run(grp)
        except torch.cuda.OutOfMemoryError:
            if len(grp) == 1:
                raise
            torch.cuda.empty_cache(); h = len(grp) // 2; safe(grp[:h]); safe(grp[h:])

    core.eval()
    for s in range(0, len(order), bs):
        safe(order[s:s + bs])
    return res


def cap_cuda_memory(device, torch_mod=None):
    """Deviation D3 (DEVIATIONS.md): under WSL, CUDA silently oversubscribes into shared system memory instead of raising
    OutOfMemoryError (dmesg: dxgkio_make_resident -12) and the context later dies with 'CUDA error: unknown error'. Capping the
    caching allocator at a fraction of the card makes an over-large batch raise OutOfMemoryError, so generate() halves it."""
    torch_mod = torch_mod or torch
    if "cuda" not in str(device):
        return None
    frac = P3["generation"]["cuda_memory_fraction"]
    idx = torch_mod.device(device).index
    torch_mod.cuda.set_per_process_memory_fraction(frac, 0 if idx is None else idx)
    return frac


def sd_cap_fn(maxlen):
    return lambda longest_prompt: maxlen - longest_prompt


def sd_filter(g, ref_output, prompt_len, out_len_reencoded, maxlen=1024):
    """Pre-registered SD filters F1..F7 in order; returns the first failing filter name or None (kept)."""
    if g["hit_limit"]:
        return "F1_hit"
    if g["loop"]:
        return "F2_loop"
    if g["tail_repeat"]:
        return "F3_tail_repeat"
    if g["n_new"] < 8:
        return "F4_short"
    if "<think" in g["text"] or "<|" in g["text"]:
        return "F5_tags"
    if g["thai_ratio"] < 0.5 and L.thai_ratio(str(ref_output)) >= 0.5:
        return "F6_language"
    if out_len_reencoded is None or prompt_len + out_len_reencoded + 1 > maxlen:
        return "F7_hygiene"
    return None


# ------------------------------------------------------------------ q5 summaries, three-zone gates, factor test
def summarize(gens):
    eos = [g for g in gens if not g["hit_limit"]]
    return dict(n=len(gens), loop=int(sum(g["loop"] for g in gens)), hit=int(sum(g["hit_limit"] for g in gens)), eos=len(eos),
                thai=float(np.mean([g["thai_ratio"] for g in gens])) if gens else float("nan"),
                tail_repeat=int(sum(g.get("tail_repeat", False) for g in gens)),
                median_eos_len=float(np.median([g["n_new"] for g in eos])) if eos else None)


def paired_count_diff(x, y, B=None, seed=None):
    """x, y: 0/1 flags over the same prompts. Point and percentile 95% interval of sum(x) - sum(y), prompts resampled jointly."""
    bc = P3["bootstrap"]["q5_counts"]
    B = bc["B"] if B is None else B; seed = bc["seed"] if seed is None else seed
    x = np.asarray(x, dtype=np.int64); y = np.asarray(y, dtype=np.int64)
    assert x.shape == y.shape
    idx = np.random.default_rng(seed).integers(0, len(x), size=(B, len(x)))
    d = x[idx].sum(1) - y[idx].sum(1)
    return dict(point=int(x.sum() - y.sum()), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))


def zone_upper_line(lo, hi, line):
    """House three-zone for 'must not exceed line': PASS iff hi <= line, FAIL iff lo > line, else INCONCLUSIVE."""
    return "PASS" if hi <= line else ("FAIL" if lo > line else "INCONCLUSIVE")


def q5_gate(arm_gens, base_gens):
    """D3 q5 gate (rp decoding), arm vs base on the same prompts (prereg_d3 gates.q5_rule, Fable fix 1).
    DECISIVE = D2 point rule: loop D <= 5, hit D <= 5 (integer counts), Thai drop <= 0.05. The three-zone result of the paired
    prompt bootstrap is kept as a TIER: PASS-CONFIRMED (point pass and hi <= 5 on loop and hit), PASS-POINT, FAIL-POINT,
    FAIL-CONFIRMED (lo > 5 on loop or hit)."""
    a, b = summarize(arm_gens), summarize(base_gens)
    out = {}
    for key, flag, tol in (("loop", "loop", G3["q5_loop_max_rise_count"]), ("hit", "hit_limit", G3["q5_hit_max_rise_count"])):
        d = paired_count_diff([g[flag] for g in arm_gens], [g[flag] for g in base_gens])
        out[key] = dict(d, zone=zone_upper_line(d["lo"], d["hi"], tol), point_pass=d["point"] <= tol)
    out["thai"] = dict(drop=b["thai"] - a["thai"], ok=(b["thai"] - a["thai"]) <= G3["q5_thai_ratio_max_drop"] + 1e-12)
    out["point_pass"] = bool(out["loop"]["point_pass"] and out["hit"]["point_pass"] and out["thai"]["ok"])
    if out["point_pass"]:
        out["tier"] = "PASS-CONFIRMED" if out["loop"]["zone"] == "PASS" and out["hit"]["zone"] == "PASS" else "PASS-POINT"
    else:
        out["tier"] = "FAIL-CONFIRMED" if "FAIL" in (out["loop"]["zone"], out["hit"]["zone"]) else "FAIL-POINT"
    out["arm"], out["base"] = a, b
    return out


def factor_zone(a_gens, b_gens, flag="loop"):
    """D_BA = count(A) - count(B) on the same prompts. B-BETTER iff lo > 0; A-BETTER iff hi < 0; else INCONCLUSIVE
    (sub-label EQUIVALENT iff the interval lies inside [-5, 5]). Used for rp (decisive) and greedy (pre-declared secondary)."""
    d = paired_count_diff([g[flag] for g in a_gens], [g[flag] for g in b_gens])
    z = "B-BETTER" if d["lo"] > 0 else ("A-BETTER" if d["hi"] < 0 else "INCONCLUSIVE")
    eq = d["lo"] >= -G3["q5_loop_max_rise_count"] and d["hi"] <= G3["q5_loop_max_rise_count"]
    return dict(d, zone=z, equivalent=bool(eq and z == "INCONCLUSIVE"))


def gate_check_non_q5(v, b):
    """D1 gates without q5 (point estimates, unchanged tolerances)."""
    out = {a: (v[a] - b[a]) * 100 >= -G1["accuracy_drop_max_pp"] for a in ACC}
    out["alpaca_nll"] = v["alpaca_nll"] - b["alpaca_nll"] <= G1["q4_nll_rise_max_nats_per_char"]
    return out


def arm_status(q5g, non_q5_pass, q1_lo):
    """PASS / FAIL (prereg_d3 arm_status): PASS iff the q5 POINT rule passes, all non-q5 gates pass and q1 lower bound > 0.
    The q5 tier (PASS-CONFIRMED / PASS-POINT / FAIL-POINT / FAIL-CONFIRMED) is reported beside it."""
    return "PASS" if (q5g["point_pass"] and all(non_q5_pass.values()) and q1_lo > 0) else "FAIL"


FACTOR_LABELS = ("B-FIXES-LOOPS", "A-ONLY-SD-HURTS")
SEED2_TRIGGER = ("B-FIXES-LOOPS", "A-ONLY-SD-HURTS", "B-PASS-FACTOR-UNRESOLVED", "A-PASS-FACTOR-UNRESOLVED")


def outcome_label(base_rp_loop, complete, sd_share, st_a, st_b, fz, fit_ratio_a=None):
    """First match wins (prereg_d3 outcome_labels, Fable fixes 1, 3, 4, 8). Factor labels carry -1SEED until seed 2 replicates."""
    if base_rp_loop is not None and base_rp_loop > G3["base_invalid_rp_loops"]:
        return "INVALID-BASE"
    if not complete:
        return "INCOMPLETE"
    if sd_share < P3["self_distillation"]["invalid_dose_share"]:
        return "INVALID-DOSE"
    if st_a == "PASS" and st_b == "PASS":
        return "BOTH-FIX"
    if st_b == "PASS":
        return "B-FIXES-LOOPS-1SEED" if fz == "B-BETTER" else "B-PASS-FACTOR-UNRESOLVED"
    if st_a == "PASS":
        return "A-ONLY-SD-HURTS-1SEED" if fz == "A-BETTER" else "A-PASS-FACTOR-UNRESOLVED"
    if fit_ratio_a is not None and fit_ratio_a < P3["kill_lines_params"]["fit_ratio_min"]:
        return "NEITHER-UNDERFIT"
    return "NEITHER"


def seed2_triggered(label):
    return any(label.startswith(t) for t in SEED2_TRIGGER)


def kill_lines(b_loop_vs_base, anchor_cost, fit_ratio_a):
    """b_loop_vs_base: paired_count_diff dict (B 4M rp minus base rp). anchor_cost: dict(point, lo, hi) of the paired q1
    bootstrap of gain_B - 0.75 * gain_A at 4M. fit_ratio_a = gain_A(4M) / 0.0806 (Fable fix 3)."""
    kp = P3["kill_lines_params"]
    if b_loop_vs_base["lo"] > kp["recipe_loop_lo"]:
        k1 = "FIRES" if fit_ratio_a >= kp["fit_ratio_min"] else "SUPPRESSED-UNDERFIT"
    else:
        k1 = "KILL-INCONCLUSIVE" if b_loop_vs_base["point"] > kp["recipe_loop_lo"] else "DOES NOT FIRE"
    k2 = "FIRES" if anchor_cost["hi"] < 0 else ("INCONCLUSIVE" if anchor_cost["point"] < 0 else "DOES NOT FIRE")
    return {"KILL-0.8B-RECIPE": k1, "KILL-ANCHOR-COST": k2, "fit_ratio_A": fit_ratio_a, "anchor_cost": anchor_cost}


def frac_eff(kept_sd_tokens, plan_target):
    """Fable fix 6: spread a dose shortfall over the whole plan instead of front-loading it."""
    return min(P3["self_distillation"]["mix_fraction_tokens"], kept_sd_tokens / plan_target)


def replication(a1, b1, a2, b2, sign1, B=None, seed=None):
    """Seed-2 rule (Fable fix 8). a1,b1,a2,b2: 0/1 rp loop flags at 4M on the same prompts (seed 1 A/B, seed 2 A/B).
    sign1 = +1 (seed-1 factor favours B) or -1 (favours A). Replicated iff seed 2's point D_BA has the same sign and the
    seed-pooled paired bootstrap (prompts resampled, D summed over both seeds) excludes 0 on that side."""
    bc = P3["bootstrap"]["q5_counts"]
    B = bc["B"] if B is None else B; seed = bc["seed"] if seed is None else seed
    a1, b1, a2, b2 = (np.asarray(x, dtype=np.int64) for x in (a1, b1, a2, b2))
    d = (a1 - b1) + (a2 - b2)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(B, len(d)))
    boot = d[idx].sum(1)
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    p2 = int((a2 - b2).sum())
    ok = (np.sign(p2) == sign1) and ((lo > 0) if sign1 > 0 else (hi < 0))
    return dict(seed2_point=p2, pooled_point=int(d.sum()), pooled_lo=lo, pooled_hi=hi, replicated=bool(ok))


def export_stop_check(gen_ids, cap):
    """Fable fix 5 (batch size 1, so no padding). 'stopped' iff the last generated id is an EOS id and no EOS occurs earlier;
    'hit_cap' iff no EOS at all and the length equals the cap; 'past_eos' iff an EOS occurs before the last token (the bare
    generate ignored it and carried on); else 'short_no_eos'."""
    pos = [i for i, t in enumerate(gen_ids) if t in EOS_IDS]
    if pos:
        return "stopped" if pos[0] == len(gen_ids) - 1 else "past_eos"
    return "hit_cap" if len(gen_ids) == cap else "short_no_eos"


# ------------------------------------------------------------------ export
def write_generation_config(model_dir):
    """Export fix: write generation_config.json with eos [248046, 248044], pad 248044 and the deliverable decoding (greedy,
    repetition_penalty 1.1, cap 1024) so a bare model.generate() on the exported model stops at <|im_end|>. Call AFTER
    save_pretrained (which writes its own config from the model config, eos 248044 only)."""
    from transformers import GenerationConfig
    gc = GenerationConfig(eos_token_id=list(EOS_IDS), pad_token_id=PAD_ID, do_sample=False,
                          repetition_penalty=P3["generation"]["q5_decodings"]["rp"], max_new_tokens=P3["generation"]["q5_cap"])
    gc.save_pretrained(model_dir)
    return gc
