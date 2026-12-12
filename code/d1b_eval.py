"""D1b (DEVIATIONS D2): q5 re-evaluation at cap 1024, repetition_penalty 1.1 (gated) and greedy (secondary), base + the 6 gate checkpoints.
Reuses ft_lib (prompts, thai_ratio, loop_flag) and d1_score (frozen gates). d1_diag_gen.py runs at import, so its generate loop is
re-implemented here with the same settings; a reproducibility check against results/d1_diag is printed when a matching file exists.
usage (GPU, under the locks, via queue_d1b.sh):
  python -I d1b_eval.py gen --step STEP [--budget_s 1500]   STEP in STEPS; resumable (per-job json + STEP.done marker)
  python -I d1b_eval.py verdict                             CPU only: writes results/d1b/verdict.json
Exit codes: 0 ok, 5 internal budget reached (nothing lost, rerun), 1 exception."""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import ft_lib as L

G = L.PREREG["gates"]
CAP = 1024; RP = 1.1
OUT = os.path.join(L.HERE, "..", "results", "d1b")
STEPS = ["base", "lr0.0001_4M", "lr0.0001_1M", "lr0.0001_0.5M", "lr0.0004_1M", "lr0.0004_0.5M", "lr0.0004_4M"]
CK_IDX = {0.5: 1, 1.0: 2, 4.0: 4}  # tokens (M) -> ckpt_k, prereg checkpoints [0.25,0.5,1,2,4]
LOOP_TOL = int(round(G["q5_loop_rate_max_rise_pp"] / 100 * 200)); HIT_TOL = int(round(G["q5_hit_limit_max_rise_pp"] / 100 * 200))
BASE_INVALID_LOOPS = 20
DIAG_REF = {"base": "base", "lr0.0001_4M": "lr1e-4_4M", "lr0.0001_1M": "lr1e-4_1M", "lr0.0001_0.5M": "lr1e-4_0.5M", "lr0.0004_4M": "lr4e-4_4M"}


def parse_step(step):
    arm, m = step.split("_"); return arm, float(m[:-1])


def step_adapter(step):
    if step == "base": return None
    arm, m = parse_step(step)
    return os.path.join(L.HERE, "..", "results", "d1", "arms", arm, "ckpt_%d" % CK_IDX[m], "adapter.pt")


def summarize(gens):
    eos = [g for g in gens if not g["hit_limit"]]
    return dict(n=len(gens), loop=int(sum(g["loop"] for g in gens)), hit=int(sum(g["hit_limit"] for g in gens)), eos=len(eos),
                thai=float(np.mean([g["thai_ratio"] for g in gens])),
                median_eos_len=float(np.median([g["n_new"] for g in eos])) if eos else None)


def q5_gate(c, b):
    """c, b: summarize() dicts (checkpoint, base) under the SAME decoding. Integer counts (DEVIATIONS D2)."""
    out = dict(q5_loop=c["loop"] - b["loop"] <= LOOP_TOL, q5_hit_limit=c["hit"] - b["hit"] <= HIT_TOL,
               q5_thai_ratio=b["thai"] - c["thai"] <= G["q5_thai_ratio_max_drop"] + 1e-12)
    out["q5_all"] = all(out.values()); return out


def _arm_entry(score, arm, m):
    d = score["per_arm"][arm]
    for k in (str(m), str(int(m)) if m == int(m) else str(m)):
        if k in d: return d[k]
    raise KeyError((arm, m))


def verdict(score, summ):
    """score: results/d1/score.json; summ: {step: {'rp': summary, 'greedy': summary}} (needs 'base')."""
    b = summ["base"]["rp"]
    if b["loop"] > BASE_INVALID_LOOPS:
        return dict(verdict="INVALID-BASE", reason="base loop %d > %d at rp 1.1" % (b["loop"], BASE_INVALID_LOOPS))
    cands = []
    for step, s in summ.items():
        if step == "base": continue
        arm, m = parse_step(step); e = _arm_entry(score, arm, m)
        other = {k: v for k, v in e["gate_pass"].items() if not k.startswith("q5_")}
        q5 = q5_gate(s["rp"], b)
        cands.append(dict(step=step, q1=e["q1"], gain=e["gain"], gain_lo=e["ci"][0], other_gates_pass=all(other.values()),
                          failed_other=[k for k, v in other.items() if not v], q5=q5, all_pass=all(other.values()) and q5["q5_all"],
                          rp=s["rp"], greedy=s.get("greedy")))
    ok = [c for c in cands if c["all_pass"]]; best = min(ok, key=lambda c: c["q1"]) if ok else None
    return dict(verdict="PASS" if best and best["gain_lo"] > 0 else "FAIL", best=best, candidates=cands, base_rp=b,
                base_greedy=summ["base"].get("greedy"), missing=[s for s in STEPS if s not in summ])


def _load_summ():
    summ = {}
    for st in STEPS:
        d = {}
        for tag in ("rp", "greedy"):
            f = os.path.join(OUT, "%s_%s.json" % (st, tag))
            if os.path.exists(f): d[tag] = summarize(json.load(open(f))["gens"])
        if "rp" in d: summ[st] = d
    return summ


def cmd_verdict():
    summ = _load_summ()
    if "base" not in summ: print("no base rp result"); return 1
    v = verdict(json.load(open(os.path.join(L.HERE, "..", "results", "d1", "score.json"))), summ)
    json.dump(v, open(os.path.join(OUT, "verdict.json"), "w"), indent=1, default=float)
    print("D1b deliverable verdict", v["verdict"], "missing", v.get("missing"))
    for c in v.get("candidates", []): print(c["step"], "q5", c["q5"], "other_ok", c["other_gates_pass"], "rp", c["rp"], "greedy", c["greedy"])
    return 0


def cmd_gen(args):
    import torch
    t0 = time.time(); st = args.step; assert st in STEPS
    os.makedirs(OUT, exist_ok=True)
    done = os.path.join(OUT, st + ".done")
    if os.path.exists(done): print("already done", st); return 0
    P = L.PREREG; T = P["training"]; D = P["data"]
    sp = json.load(open(os.path.join(L.HERE, "..", "results", "d1", "split.json")))
    _, te = L.load_wangchan()
    prompts = [str(te.iloc[i].Instruction) for i in sp["q5_test_idx"]]
    tok = L.load_tok(P["base"])
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(D["seed_lora_init"])
    m = AutoModelForCausalLM.from_pretrained(P["base"], dtype=torch.bfloat16).to("cuda")
    pm = get_peft_model(m, LoraConfig(r=T["rank"], lora_alpha=T["alpha"], lora_dropout=T["dropout"], target_modules=T["target_modules"], bias="none"))
    for n, p in pm.named_parameters():
        if p.requires_grad: p.data = p.data.float()
    core = pm.base_model.model
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    enc = [L.prompt_ids(tok, p) for p in prompts]; order = sorted(range(len(enc)), key=lambda k: len(enc[k]))
    adp = step_adapter(st)
    if adp:
        sd = torch.load(adp, map_location="cpu")
        with torch.no_grad():
            for n, p in pm.named_parameters():
                if p.requires_grad: p.copy_(sd[n].to(p.device))

    @torch.no_grad()
    def gen(rep):
        core.eval(); res = [None] * len(enc)
        for s in range(0, len(order), args.bs):
            grp = order[s:s + args.bs]; Lm = max(len(enc[k]) for k in grp)
            ids = torch.full((len(grp), Lm), tok.pad_token_id, dtype=torch.long); att = torch.zeros_like(ids)
            for r, k in enumerate(grp):
                ids[r, Lm - len(enc[k]):] = torch.tensor(enc[k]); att[r, Lm - len(enc[k]):] = 1
            kw = dict(repetition_penalty=rep) if rep != 1.0 else {}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = core.generate(input_ids=ids.cuda(), attention_mask=att.cuda(), max_new_tokens=CAP, do_sample=False,
                                    eos_token_id=list(eos), pad_token_id=tok.pad_token_id, **kw)
            out = out[:, Lm:].cpu().tolist()
            for r, k in enumerate(grp):
                g = out[r]; cut = next((q for q, t in enumerate(g) if t in eos), None); gg = g if cut is None else g[:cut]
                txt = tok.decode(gg, skip_special_tokens=True)
                res[k] = dict(ids=gg, text=txt, hit_limit=cut is None, n_new=len(gg), thai_ratio=L.thai_ratio(txt), loop=bool(L.loop_flag(gg)))
        return res

    est = None  # rp (gated arm) first, greedy (secondary) second
    for tag, rep in (("rp", RP), ("greedy", 1.0)):
        f = os.path.join(OUT, "%s_%s.json" % (st, tag))
        if os.path.exists(f): continue
        left = args.budget_s - (time.time() - t0)
        if est is not None and left < est * 1.15:
            print("internal budget: %.0fs left < est %.0fs, stop before %s" % (left, est, tag), flush=True); return 5
        t1 = time.time()
        if adp is None:
            with pm.disable_adapter(): r = gen(rep)
        else:
            r = gen(rep)
        sec = time.time() - t1; est = sec
        json.dump(dict(step=st, max_new=CAP, rep_penalty=rep, seconds=sec, gens=r), open(f + ".tmp", "w"), ensure_ascii=False); os.replace(f + ".tmp", f)
        s = summarize(r); print(time.strftime("%H:%M:%S"), st, tag, "%.0fs" % sec, s, flush=True)
        if st in DIAG_REF:
            ref = os.path.join(OUT, "..", "d1_diag", "%s_n%d%s.json" % (DIAG_REF[st], CAP, "_rp1.1" if tag == "rp" else ""))
            if os.path.exists(ref):
                rs = summarize(json.load(open(ref))["gens"])
                print("  repro vs d1_diag:", "MATCH" if (rs["loop"], rs["hit"]) == (s["loop"], s["hit"]) else "DIFF", rs, flush=True)
    open(done, "w").write(time.strftime("%F %T") + " %.0fs\n" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["gen", "verdict"]); ap.add_argument("--step"); ap.add_argument("--budget_s", type=float, default=1500)
    ap.add_argument("--bs", type=int, default=25); a = ap.parse_args()
    sys.exit(cmd_verdict() if a.cmd == "verdict" else cmd_gen(a))
