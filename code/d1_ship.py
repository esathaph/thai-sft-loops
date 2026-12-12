"""Merge the chosen adapter into the bf16 base and save a standalone model + check q1 of the MERGED model.
usage: d1_ship.py RUN_DIR SCORE_JSON OUT_MODEL_DIR  (device cuda; run under the same locks)"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, numpy as np
import ft_lib as L
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
run, sj, outd = sys.argv[1:4]
P = L.PREREG; T = P["training"]
sc = json.load(open(sj)); best = sc["deliverable"]["best"]
if best is None:
    sys.exit("no gate-passing checkpoint; nothing shipped")
k = T["checkpoints_M_tokens"].index(best["M"]); arm = best["arm"]
os.makedirs(outd, exist_ok=True)
tok = L.load_tok(P["base"])
m = AutoModelForCausalLM.from_pretrained(P["base"], dtype=torch.bfloat16)
pm = get_peft_model(m, LoraConfig(r=T["rank"], lora_alpha=T["alpha"], target_modules=T["target_modules"], bias="none"))
sd = torch.load(os.path.join(run, "arms", arm, f"ckpt_{k}", "adapter.pt"))
with torch.no_grad():
    for n, p in pm.named_parameters():
        if p.requires_grad:
            p.data = p.data.float(); p.copy_(sd[n])
merged = pm.merge_and_unload().to("cuda").eval()
merged.save_pretrained(outd); tok.save_pretrained(outd)
tr, te = L.load_wangchan(); spl = json.load(open(os.path.join(run, "split.json")))
rows = [(te.iloc[i].Instruction, te.iloc[i].Input, te.iloc[i].Output) for i in spl["q1_test_idx"]]
r = L.eval_nll(merged, tok, rows, "cuda", P["data"]["eval_maxlen"])
q = L.q1_scalar(r)
info = dict(arm=arm, ckpt_M=best["M"], q1_unmerged_from_score=best["q1"], q1_merged=q, abs_diff=abs(q - best["q1"]), path=outd)
json.dump(info, open(os.path.join(run, "ship.json"), "w"), indent=1); print(info)
