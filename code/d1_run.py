"""LOCAL-FT D1 ENVELOPE runner. Resumable: every step writes a done-marker (a json/pt file, atomic rename) and is skipped on re-run.
usage: PYTHONPATH=.../WSP-CPU/pylib python -I d1_run.py --out DIR [--device cuda] [--smoke]
Frozen settings: ../prereg.json (committed before the real run). --smoke shrinks everything and is NEVER a result."""
import os, sys, json, time, argparse, random, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if "cpu" in sys.argv:
    os.environ["LOCALFT_CPU"] = "1"
import numpy as np, torch
import ft_lib as L

P = L.PREREG
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--base", default=P["base"])
ap.add_argument("--device", default="cuda")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--stop_after_s", type=float, default=0, help="soft stop (exit 4) at the next checkpoint boundary once this many seconds have passed; re-run to continue")
ap.add_argument("--max_hours", type=float, default=P["budget"]["max_gpu_hours"])
ap.add_argument("--micro_tokens", type=int, default=0, help="DEVIATION D1 (DEVIATIONS.md): override micro_budget_padded_tokens; "
                "micro_batches_per_step is scaled so the padded tokens per optimizer step stay equal to the frozen value")
args = ap.parse_args()
if os.environ.get("LOCALFT_FH"):
    import faulthandler; faulthandler.dump_traceback_later(int(os.environ["LOCALFT_FH"]), exit=True)
if args.threads:
    torch.set_num_threads(args.threads)

D, T = dict(P["data"]), dict(P["training"])
if args.micro_tokens:
    _step_tok = T["micro_budget_padded_tokens"] * T["micro_batches_per_step"]
    if _step_tok % args.micro_tokens:
        sys.exit(f"--micro_tokens {args.micro_tokens} must divide the frozen padded tokens per step {_step_tok}")
    T.update(micro_budget_padded_tokens=args.micro_tokens, micro_batches_per_step=_step_tok // args.micro_tokens)
CKPT_M, GATE_M, LRS = list(T["checkpoints_M_tokens"]), list(T["gate_checkpoints_M_tokens"]), list(T["learning_rates"])
MAX_NEW, NGATE = 256, None
if args.smoke:  # tiny, for plumbing tests only
    D.update(n_q1=12, n_q5=6, n_alpaca=6, train_maxlen=256, eval_maxlen=256)
    CKPT_M, GATE_M, LRS = [0.002, 0.004], [0.004], LRS[:1]
    T.update(micro_budget_padded_tokens=512, warmup_steps=2)
    MAX_NEW, NGATE = 16, 8
OUT = args.out
for sub in ("eval", "arms"):
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)


def jdump(obj, path):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w")); os.replace(tmp, path)


T_START = time.time()


def soft_stop():
    if args.stop_after_s and time.time() - T_START > args.stop_after_s:
        log("soft stop at a safe boundary; re-run the same command to continue"); sys.exit(4)


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    open(os.path.join(OUT, "run.log"), "a").write(s + "\n")


tok = L.load_tok(args.base)
dev = args.device
wc_tr, wc_te = L.load_wangchan()

# ---------------------------------------------------------------- splits (done-marker: split.json)
sp_path = os.path.join(OUT, "split.json")
if not os.path.exists(sp_path):
    sp = L.make_splits(D["seed_train"], D["seed_eval"], D["n_q1"], D["n_q5"], D["n_alpaca"])
    jdump(sp, sp_path)
sp = json.load(open(sp_path))
alp = json.load(open(L._g("datasets--yahma--alpaca-cleaned/snapshots/*/alpaca_data_cleaned.json")))
q1_rows = [(wc_te.iloc[i].Instruction, wc_te.iloc[i].Input, wc_te.iloc[i].Output) for i in sp["q1_test_idx"]]
al_rows = [(alp[i]["instruction"], alp[i]["input"], alp[i]["output"]) for i in sp["alpaca_idx"]]
q5_prompts = [str(wc_te.iloc[i].Instruction) for i in sp["q5_test_idx"]]
gate_items = L.build_gate_items(D["seed_eval"])
if NGATE:
    gate_items = {k: v[:NGATE] for k, v in gate_items.items()}

# ---------------------------------------------------------------- step 0: data stats (CPU, once)
st_path = os.path.join(OUT, "data_stats.json")
if not os.path.exists(st_path):
    nrow = 40 if args.smoke else 3000
    tot = sup = 0; outtok = set(); lens = []
    for r in sp["train_order"][:nrow]:
        x = wc_tr.iloc[r]
        e = L.encode_row(tok, x.Instruction, x.Input, x.Output, 10 ** 9)
        ids, n = e
        tot += len(ids); sup += len(ids) - n; outtok.update(ids[n:]); lens.append(len(ids))
    jdump(dict(rows=nrow, mean_tokens=tot / nrow, median_tokens=float(np.median(lens)), supervised_share=sup / tot,
               distinct_output_tokens_V_prime=len(outtok), vocab=len(tok)), st_path)

# ---------------------------------------------------------------- model
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model


def new_model():
    torch.manual_seed(D["seed_lora_init"])
    if os.environ.get("LOCALFT_TINY") == "1":  # plumbing smoke only: random 4-layer model, NEVER a result
        from transformers import AutoConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
        cfg = AutoConfig.from_pretrained(args.base).text_config
        cfg.hidden_size = 64; cfg.intermediate_size = 128; cfg.num_hidden_layers = 4
        cfg.layer_types = ["linear_attention"] * 3 + ["full_attention"]; cfg.num_attention_heads = 2; cfg.num_key_value_heads = 1
        cfg.head_dim = 32; cfg.linear_num_key_heads = 2; cfg.linear_num_value_heads = 2; cfg.linear_key_head_dim = 16; cfg.linear_value_head_dim = 16
        m = Qwen3_5ForCausalLM(cfg).to(torch.bfloat16 if "cuda" in dev else torch.float32).to(dev)
    else:
        m = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16 if "cuda" in dev else torch.float32).to(dev)
    pm = get_peft_model(m, LoraConfig(r=T["rank"], lora_alpha=T["alpha"], lora_dropout=T["dropout"],
                                      target_modules=T["target_modules"], bias="none"))
    for n, p in pm.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return pm


def core_of(pm):
    return pm.base_model.model


def lora_sd(pm):
    return {n: p.detach().cpu().clone() for n, p in pm.named_parameters() if p.requires_grad}


def load_lora(pm, sd):
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if p.requires_grad:
                p.copy_(sd[n].to(p.device))


# ---------------------------------------------------------------- evals (each result file is its own done-marker)
def run_eval(pm, tag, level, base_mode=False):
    d = os.path.join(OUT, "eval", tag); os.makedirs(d, exist_ok=True)
    core = core_of(pm)
    import contextlib
    ctx = pm.disable_adapter() if base_mode else contextlib.nullcontext()
    times = {}
    with ctx:
        def once(name, fn):
            p = os.path.join(d, name + ".json")
            if os.path.exists(p):
                return
            t0 = time.time(); r = fn(); times[name] = time.time() - t0
            r["_seconds"] = times[name]; jdump(r, p); log("eval", tag, name, f"{times[name]:.0f}s")
        once("q1", lambda: L.eval_nll(core, tok, q1_rows, dev, D["eval_maxlen"]))
        if level == "gates":
            once("alpaca", lambda: L.eval_nll(core, tok, al_rows, dev, D["eval_maxlen"]))
            for name, items in gate_items.items():
                def f(items=items):
                    c, p = L.eval_mc(core, tok, items, dev)
                    return dict(correct=c, pred=p, acc=float(np.mean(c)), n=len(c))
                once(name, f)
            once("q5", lambda: dict(gens=L.eval_gen(core, tok, q5_prompts, dev, MAX_NEW)))
    return times


def eval_seconds(tag):
    d = os.path.join(OUT, "eval", tag)
    out = {}
    for f in os.listdir(d):
        if f.endswith(".json"):
            out[f[:-5]] = json.load(open(os.path.join(d, f))).get("_seconds", 0)
    return out


# ---------------------------------------------------------------- training
_enc_cache = {}


def enc_train(r):
    if r not in _enc_cache:
        x = wc_tr.iloc[r]
        _enc_cache[r] = L.encode_row(tok, x.Instruction, x.Input, x.Output, D["train_maxlen"])
    return _enc_cache[r]


def make_plan():
    target = max(CKPT_M) * 1e6 + 20000
    return L.build_batches(lambda r: (None if enc_train(r) is None else len(enc_train(r)[0])), sp["train_order"],
                           T["micro_budget_padded_tokens"], T["chunk_rows"], D["seed_train"], target)


def train_arm(lr, plan):
    arm = f"lr{lr:g}"
    ad = os.path.join(OUT, "arms", arm); os.makedirs(ad, exist_ok=True)
    pm = new_model(); core = core_of(pm)
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    mpb = T["micro_batches_per_step"]
    steps = [plan[i:i + mpb] for i in range(0, len(plan), mpb)]
    # ---- resume: evaluate finished checkpoints first (loading their adapters), then restore latest training state
    state_p = os.path.join(ad, "state.pt")
    done_k = [k for k in range(len(CKPT_M)) if os.path.exists(os.path.join(ad, f"ckpt_{k}", "meta.json"))]
    for k in done_k:
        lvl = "gates" if CKPT_M[k] in GATE_M else "q1"
        load_lora(pm, torch.load(os.path.join(ad, f"ckpt_{k}", "adapter.pt")))
        run_eval(pm, f"{arm}/ckpt_{k}", lvl)
    step, cum, sup_cum, tsec, next_k = 0, 0, 0, 0.0, 0
    if os.path.exists(state_p) and done_k:
        s = torch.load(state_p)
        load_lora(pm, s["lora"]); opt.load_state_dict(s["opt"])
        step, cum, sup_cum, tsec, next_k = s["step"], s["cum"], s["sup"], s["tsec"], s["next_k"]
        log(arm, "resumed at step", step, "tokens", cum)
    elif done_k:
        raise RuntimeError("checkpoint without state.pt")
    losses = []
    pm.train()
    while next_k < len(CKPT_M):
        grp = steps[step]
        encs = [[enc_train(r) for r in mb] for mb in grp]
        nsup = sum(len(e[0]) - e[1] for mb in encs for e in mb)
        cur_lr = lr * min(1.0, (step + 1) / T["warmup_steps"])
        for g in opt.param_groups:
            g["lr"] = cur_lr
        if "cuda" in dev:
            torch.cuda.synchronize()
        t0 = time.time(); tot_loss = 0.0
        for mb in encs:
            ids, att, lab, _ = L.collate(mb, tok.pad_token_id, dev)
            with torch.autocast(device_type="cuda" if "cuda" in dev else "cpu", dtype=torch.bfloat16, enabled="cuda" in dev):
                v, _ = L.per_token_nll(core, ids, att, lab, grad=True)
            (v.sum() / nsup).backward(); tot_loss += float(v.detach().sum()) / nsup
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if "cuda" in dev:
            torch.cuda.synchronize()
        tsec += time.time() - t0
        step += 1; cum += sum(len(e[0]) for mb in encs for e in mb); sup_cum += nsup; losses.append(tot_loss)
        if step % 20 == 0:
            log(arm, "step", step, "tok", cum, f"loss {np.mean(losses[-20:]):.4f}", f"train_s {tsec:.0f}")
        if cum >= CKPT_M[next_k] * 1e6:
            k = next_k; cd = os.path.join(ad, f"ckpt_{k}"); os.makedirs(cd, exist_ok=True)
            sd = lora_sd(pm); torch.save(sd, os.path.join(cd, "adapter.pt"))
            next_k += 1
            torch.save(dict(lora=sd, opt=opt.state_dict(), step=step, cum=cum, sup=sup_cum, tsec=tsec, next_k=next_k), state_p + ".tmp")
            os.replace(state_p + ".tmp", state_p)
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if "cuda" in dev else 0.0
            jdump(dict(nominal_M=CKPT_M[k], step=step, real_tokens=cum, supervised_tokens=sup_cum, train_seconds=tsec,
                       mean_loss_last20=float(np.mean(losses[-20:])), peak_gib=peak, lr=lr), os.path.join(cd, "meta.json"))
            log(arm, f"CKPT {k} nominal {CKPT_M[k]}M real {cum} step {step} train_s {tsec:.0f} peak {peak:.1f}GiB")
            run_eval(pm, f"{arm}/ckpt_{k}", "gates" if CKPT_M[k] in GATE_M else "q1")
            pm.train()
            yield arm, k
            soft_stop()
    del pm, opt
    if "cuda" in dev:
        torch.cuda.empty_cache()


def projection(first_arm, base_secs):
    meta = json.load(open(os.path.join(OUT, "arms", first_arm, "ckpt_0", "meta.json")))
    ev = eval_seconds(f"{first_arm}/ckpt_0")
    t_train = meta["train_seconds"] * (max(CKPT_M) * 1e6) / meta["real_tokens"]
    t_q1 = ev["q1"]; t_gates = sum(base_secs.values()) - base_secs.get("q1", 0) + t_q1  # gate evals cost ~ base gate evals
    per_arm = t_train + len(CKPT_M) * t_q1 + len(GATE_M) * (sum(base_secs.values()) - base_secs.get("q1", 0))
    total = len(LRS) * per_arm + sum(base_secs.values()) + 120 * (len(LRS) + 2)
    return dict(train_s_per_arm_proj=t_train, q1_eval_s=t_q1, per_arm_s=per_arm, total_s=total, total_h=total / 3600,
                label="PROJECTION from first checkpoint of first arm")


def main():
    t_all = time.time()
    log("start", dict(base=args.base, smoke=args.smoke, device=dev, micro_tokens=T["micro_budget_padded_tokens"], micro_per_step=T["micro_batches_per_step"]))
    pm = new_model()
    run_eval(pm, "base", "gates", base_mode=True)
    base_secs = eval_seconds("base")
    soft_stop()
    del pm
    if "cuda" in dev:
        torch.cuda.empty_cache()
    plan = make_plan()
    log("plan micro-batches", len(plan), "real tokens", sum(len(enc_train(r)[0]) for mb in plan for r in mb))
    checked = os.path.exists(os.path.join(OUT, "projection.json"))
    a0 = f"lr{LRS[0]:g}"
    if not checked and os.path.exists(os.path.join(OUT, "arms", a0, "ckpt_0", "meta.json")) and os.path.exists(os.path.join(OUT, "eval", a0, "ckpt_0", "q1.json")):
        pr = projection(a0, base_secs); jdump(pr, os.path.join(OUT, "projection.json")); checked = True  # crash-recovery path
        if pr["total_h"] > args.max_hours and not args.smoke:
            jdump(dict(aborted=True, **pr), os.path.join(OUT, "ABORT.json")); sys.exit(3)
    for lr in LRS:
        for arm, k in train_arm(lr, plan):
            if not checked and k == 0:
                pr = projection(arm, base_secs); jdump(pr, os.path.join(OUT, "projection.json")); checked = True
                log("projection", pr)
                if pr["total_h"] > args.max_hours and not args.smoke:
                    jdump(dict(aborted=True, reason="projected GPU hours over budget", **pr), os.path.join(OUT, "ABORT.json"))
                    log("ABORT: projected", pr["total_h"], "h > budget", args.max_hours); sys.exit(3)
    jdump(dict(finished=time.strftime("%F %T"), wall_s=time.time() - t_all), os.path.join(OUT, "ALL_DONE.json"))
    log("all done")


if __name__ == "__main__":
    if os.path.exists(os.path.join(OUT, "ABORT.json")):
        sys.exit("ABORT.json present; remove it only by an explicit decision")
    main()
