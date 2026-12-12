"""DIAGNOSTIC ONLY (never a verdict change). Re-generates q5 (same 200 prompts, greedy, thinking off, same chat template)
from saved D1 adapters, SAVING the texts and token ids (frozen D1 q5.json kept only per-prompt metrics), with optional longer cap
and repetition_penalty. Reuses ft_lib. Resumable: each job writes results/d1_diag/<job>.json.
usage: PYTHONPATH=.../WSP-CPU/pylib python -I scripts/d1_diag_gen.py [--budget_s 3000]"""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import ft_lib as L
ap = argparse.ArgumentParser(); ap.add_argument("--budget_s", type=float, default=3000); ap.add_argument("--bs", type=int, default=25)
args = ap.parse_args()
P = L.PREREG; T = P["training"]; D = P["data"]
OUT = os.path.join(L.HERE, "..", "results", "d1_diag"); os.makedirs(OUT, exist_ok=True)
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
enc = [L.prompt_ids(tok, p) for p in prompts]
order = sorted(range(len(enc)), key=lambda k: len(enc[k]))


def load_adapter(path):
    sd = torch.load(path, map_location="cpu")
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if p.requires_grad: p.copy_(sd[n].to(p.device))


@torch.no_grad()
def gen(max_new, rep):
    core.eval(); res = [None] * len(enc)
    for s in range(0, len(order), args.bs):
        grp = order[s:s + args.bs]; Lm = max(len(enc[k]) for k in grp)
        ids = torch.full((len(grp), Lm), tok.pad_token_id, dtype=torch.long); att = torch.zeros_like(ids)
        for r, k in enumerate(grp):
            ids[r, Lm - len(enc[k]):] = torch.tensor(enc[k]); att[r, Lm - len(enc[k]):] = 1
        kw = dict(repetition_penalty=rep) if rep != 1.0 else {}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = core.generate(input_ids=ids.cuda(), attention_mask=att.cuda(), max_new_tokens=max_new, do_sample=False,
                                eos_token_id=list(eos), pad_token_id=tok.pad_token_id, **kw)
        out = out[:, Lm:].cpu().tolist()
        for r, k in enumerate(grp):
            g = out[r]; cut = next((q for q, t in enumerate(g) if t in eos), None); gg = g if cut is None else g[:cut]
            res[k] = dict(ids=gg, text=tok.decode(gg, skip_special_tokens=True), hit_limit=cut is None, n_new=len(gg),
                          thai_ratio=L.thai_ratio(tok.decode(gg, skip_special_tokens=True)), loop=bool(L.loop_flag(gg)))
    return res


A = "results/d1/arms/lr%s/ckpt_%d/adapter.pt"
def ad(lr, k): return os.path.join(L.HERE, "..", A % (lr, k))
# (name, adapter or None, max_new, rep)  ; priority order
JOBS = [("base_n256", None, 256, 1.0), ("lr1e-4_1M_n256", ad("0.0001", 2), 256, 1.0), ("lr1e-4_4M_n256", ad("0.0001", 4), 256, 1.0),
        ("lr1e-4_4M_n1024", ad("0.0001", 4), 1024, 1.0), ("base_n1024", None, 1024, 1.0), ("lr1e-4_1M_n1024", ad("0.0001", 2), 1024, 1.0),
        ("lr1e-4_4M_n1024_rp1.1", ad("0.0001", 4), 1024, 1.1), ("lr1e-4_1M_n1024_rp1.1", ad("0.0001", 2), 1024, 1.1),
        ("lr1e-4_0.5M_n256", ad("0.0001", 1), 256, 1.0), ("lr4e-4_4M_n256", ad("0.0004", 4), 256, 1.0)]
t0 = time.time()
for name, adp, mx, rep in JOBS:
    f = os.path.join(OUT, name + ".json")
    if os.path.exists(f): continue
    if time.time() - t0 > args.budget_s: print("budget reached, skipping", name, flush=True); continue
    t1 = time.time()
    if adp is None:
        with pm.disable_adapter(): r = gen(mx, rep)
    else:
        load_adapter(adp); r = gen(mx, rep)
    sec = time.time() - t1
    json.dump(dict(DIAGNOSTIC=True, name=name, max_new=mx, rep_penalty=rep, seconds=sec, gens=r), open(f + ".tmp", "w"), ensure_ascii=False); os.replace(f + ".tmp", f)
    print(time.strftime("%H:%M:%S"), name, f"{sec:.0f}s", "loop", sum(x["loop"] for x in r), "hit", sum(x["hit_limit"] for x in r), flush=True)
