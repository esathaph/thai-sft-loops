"""LOCAL-FT D1 ENVELOPE: shared library (data, loss, evals, bootstrap).
Run with /home/user/flyproj/.venv/bin/python and PYTHONPATH=/home/user/research/lines/WSP-CPU/pylib (vendored peft 0.21.2).
All data/model access is offline (HF_HUB_OFFLINE=1). Frozen constants live in prereg.json; this file reads them.
"""
import os, sys, glob, json, math, random, unicodedata
sys.path.append("/home/user/research/lines/WSP-CPU/pylib")  # vendored peft 0.21.2 (appended: the venv wins for torch/numpy/pandas)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
if os.environ.get("LOCALFT_CPU") == "1":  # CPU smoke/tests: kernels (fla, causal_conv1d) are CUDA-only; force transformers' torch fallbacks
    sys.modules["fla"] = None; sys.modules["causal_conv1d"] = None
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HUB = os.path.expanduser("~/.cache/huggingface/hub")
HERE = os.path.dirname(os.path.abspath(__file__))
PREREG = json.load(open(os.path.join(HERE, "..", "prereg.json")))


def _g(pat):
    r = sorted(glob.glob(os.path.join(HUB, pat)))
    assert r, pat
    return r[0]


# ------------------------------------------------------------------ tokenisation / formatting
def load_tok(base):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(base)


def user_text(instr, inp):
    s = str(instr)
    if isinstance(inp, str) and inp.strip():
        s += "\n\n" + inp
    return s


def prompt_ids(tok, user):
    """Chat template, thinking OFF (Qwen3.5 template emits an empty think block)."""
    t = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                add_generation_prompt=True, enable_thinking=False)
    return tok(t, add_special_tokens=False)["input_ids"]


def encode_row(tok, instr, inp, out, maxlen):
    """Returns (ids, n_prompt). Supervised positions = ids[n_prompt:], i.e. Output tokens + <|im_end|>.
    Prompt and output are tokenised separately (no cross-boundary merge). Truncation keeps the prompt and cuts the
    output tail; a row whose prompt alone fills maxlen is dropped (returns None)."""
    p = prompt_ids(tok, user_text(instr, inp))
    o = tok(str(out), add_special_tokens=False)["input_ids"] + [tok.convert_tokens_to_ids("<|im_end|>")]
    if len(p) >= maxlen:
        return None
    o = o[: maxlen - len(p)]
    return p + o, len(p)


def collate(items, pad_id, device="cpu"):
    """items: list of (ids, n_prompt). Right padding. labels = -100 on prompt and pad. Returns tensors + real token count."""
    L = max(len(i) for i, _ in items)
    ids = torch.full((len(items), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(items), L), dtype=torch.long)
    lab = torch.full((len(items), L), -100, dtype=torch.long)
    for r, (i, n) in enumerate(items):
        ids[r, : len(i)] = torch.tensor(i)
        att[r, : len(i)] = 1
        lab[r, n: len(i)] = torch.tensor(i[n:])
    return ids.to(device), att.to(device), lab.to(device), int(att.sum())


# ------------------------------------------------------------------ loss on supervised positions only, chunked head
def _chunk_nll(lm_w, h, y):
    logits = (h @ lm_w.t()).float()
    return F.cross_entropy(logits, y, reduction="none")


def per_token_nll(core, ids, att, lab, chunk=1024, grad=False):
    """core = causal LM (has .model and .lm_head). Hidden states -> lm_head only at supervised positions (shift by one),
    in chunks so the 248k-vocab logits never exist for the whole batch. Returns (nll vector over supervised tokens,
    row index per supervised token)."""
    h = core.model(input_ids=ids, attention_mask=att).last_hidden_state  # B,L,d
    h = h[:, :-1]
    y = lab[:, 1:]
    m = y != -100
    rows = torch.arange(ids.shape[0], device=ids.device)[:, None].expand_as(y)[m]
    hs, ys = h[m], y[m]
    w = core.lm_head.weight
    outs = []
    for s in range(0, hs.shape[0], chunk):
        if grad:
            outs.append(checkpoint(_chunk_nll, w, hs[s:s + chunk], ys[s:s + chunk], use_reentrant=False))
        else:
            outs.append(_chunk_nll(w, hs[s:s + chunk], ys[s:s + chunk]))
    return torch.cat(outs), rows


# ------------------------------------------------------------------ data
def load_wangchan():
    d = _g("datasets--airesearch--WangchanThaiInstruct/snapshots/*/data")
    return (pd.read_parquet(os.path.join(d, "train-00000-of-00001.parquet")),
            pd.read_parquet(os.path.join(d, "test-00000-of-00001.parquet")))


def make_splits(seed_train, seed_eval, n_q1, n_q5, n_alpaca):
    tr, te = load_wangchan()
    rng = random.Random(seed_eval)
    q1_idx = sorted(rng.sample(range(len(te)), n_q1))
    rest = [i for i in range(len(te)) if i not in set(q1_idx)
            and not (isinstance(te.iloc[i].Input, str) and te.iloc[i].Input.strip()) and len(str(te.iloc[i].Instruction)) <= 300]
    q5_idx = sorted(random.Random(seed_eval + 1).sample(rest, n_q5))
    order = list(range(len(tr)))
    random.Random(seed_train).shuffle(order)
    al = json.load(open(_g("datasets--yahma--alpaca-cleaned/snapshots/*/alpaca_data_cleaned.json")))
    al_idx = sorted(random.Random(seed_eval + 2).sample(range(len(al)), n_alpaca))
    return dict(train_order=order, q1_test_idx=q1_idx, q5_test_idx=q5_idx, alpaca_idx=al_idx,
                n_train=len(tr), n_test=len(te), n_alpaca_total=len(al))


def build_batches(lengths_fn, order, micro_budget, chunk_rows, seed, target_tokens):
    """Deterministic micro-batch plan. lengths_fn(row_id)->token length or None(dropped). Rows are taken in `order`, in chunks of
    chunk_rows; inside a chunk rows are sorted by length (length bucketing), packed greedily into micro-batches with
    padded size (n_rows*max_len) <= micro_budget; micro-batch order inside the chunk is shuffled by `seed`.
    Stops once real tokens >= target_tokens. Returns list of lists of row ids."""
    rng = random.Random(seed)
    out, real = [], 0
    pos = 0
    while real < target_tokens:
        assert pos < len(order), "ran out of training rows"
        chunk = []
        for r in order[pos:pos + chunk_rows]:
            n = lengths_fn(r)
            if n is not None:
                chunk.append((n, r))
        pos += chunk_rows
        chunk.sort()
        mbs, cur, mx = [], [], 0
        for n, r in chunk:
            if cur and max(mx, n) * (len(cur) + 1) > micro_budget:
                mbs.append(cur); cur, mx = [], 0
            cur.append((n, r)); mx = max(mx, n)
        if cur:
            mbs.append(cur)
        rng.shuffle(mbs)
        for mb in mbs:
            out.append([r for _, r in mb])
            real += sum(n for n, _ in mb)
    return out


# ------------------------------------------------------------------ evals
@torch.no_grad()
def eval_nll(core, tok, rows, device, maxlen, budget=8192):
    """rows: list of (instr, input, output). Returns per-row dict arrays: nll_sum (nats over supervised tokens), chars (code points
    of the decoded kept output tokens, <|im_end|> excluded), ntok. Same batches for every call (sorted by length) => deterministic."""
    enc = []
    for k, (a, b, c) in enumerate(rows):
        e = encode_row(tok, a, b, c, maxlen)
        enc.append((k, e))
    enc = [(k, e) for k, e in enc if e is not None]
    enc.sort(key=lambda x: len(x[1][0]))
    nll = np.zeros(len(rows)); chars = np.zeros(len(rows)); ntok = np.zeros(len(rows)); ok = np.zeros(len(rows), bool)
    i = 0
    core.eval()
    while i < len(enc):
        j = i
        while j < len(enc) and len(enc[j][1][0]) * (j - i + 1) <= budget:
            j += 1
        j = max(j, i + 1)
        grp = enc[i:j]; i = j
        ids, att, lab, _ = collate([e for _, e in grp], tok.pad_token_id, device)
        with torch.autocast(device_type="cuda" if "cuda" in str(device) else "cpu", dtype=torch.bfloat16, enabled="cuda" in str(device)):
            v, r = per_token_nll(core, ids, att, lab, grad=False)
        s = torch.zeros(len(grp), device=v.device, dtype=torch.float64).index_add_(0, r, v.double()).cpu().numpy()
        for q, (k, (idl, n)) in enumerate(grp):
            nll[k] = s[q]; ntok[k] = len(idl) - n; ok[k] = True
            chars[k] = len(tok.decode(idl[n:-1] if idl[-1] == tok.convert_tokens_to_ids("<|im_end|>") else idl[n:], skip_special_tokens=True))
    return dict(nll_sum=nll.tolist(), chars=chars.tolist(), ntok=ntok.tolist(), ok=ok.tolist())


def q1_scalar(res, idx=None):
    ok = np.array(res["ok"]); n = np.array(res["nll_sum"]); c = np.array(res["chars"])
    if idx is not None:
        ok, n, c = ok[idx], n[idx], c[idx]
    return float(n[ok].sum() / c[ok].sum())


LETTERS = ["A", "B", "C", "D"]


@torch.no_grad()
def eval_mc(core, tok, items, device, budget=8192):
    """items: list of (prompt_text, n_options, gold_index). Raw text (no chat template), prompt ends with 'Answer:'.
    Score = argmax of next-token logit over the single tokens ' A',' B',... Returns list of 0/1 and predicted index."""
    opt_ids = [tok(" " + L, add_special_tokens=False)["input_ids"] for L in LETTERS]
    assert all(len(o) == 1 for o in opt_ids), opt_ids
    opt_ids = [o[0] for o in opt_ids]
    enc = [(k, tok(p, add_special_tokens=False)["input_ids"][-1500:], n, g) for k, (p, n, g) in enumerate(items)]
    enc.sort(key=lambda x: len(x[1]))
    corr = [0] * len(items); pred = [0] * len(items)
    i = 0
    core.eval()
    while i < len(enc):
        j = i
        while j < len(enc) and len(enc[j][1]) * (j - i + 1) <= budget:
            j += 1
        j = max(j, i + 1)
        grp = enc[i:j]; i = j
        L = max(len(e[1]) for e in grp)
        ids = torch.full((len(grp), L), tok.pad_token_id, dtype=torch.long); att = torch.zeros_like(ids)
        for r, e in enumerate(grp):
            ids[r, :len(e[1])] = torch.tensor(e[1]); att[r, :len(e[1])] = 1
        ids, att = ids.to(device), att.to(device)
        with torch.autocast(device_type="cuda" if "cuda" in str(device) else "cpu", dtype=torch.bfloat16, enabled="cuda" in str(device)):
            h = core.model(input_ids=ids, attention_mask=att).last_hidden_state
            last = h[torch.arange(len(grp)), att.sum(1) - 1]
            lg = (last @ core.lm_head.weight[opt_ids].t()).float()
        for r, (k, _, n, g) in enumerate(grp):
            p = int(lg[r, :n].argmax()); pred[k] = p; corr[k] = int(p == g)
    return corr, pred


def build_gate_items(seed=0):
    """All gate item lists. Frozen formats (see PREREG section 4). Returns dict name -> list of (prompt, n_opts, gold)."""
    out = {}
    for name, f in [("belebele_th", "tha_Thai"), ("belebele_en", "eng_Latn")]:
        p = _g(f"datasets--facebook--belebele/snapshots/*/data/{f}.jsonl")
        it = []
        for line in open(p):
            r = json.loads(line)
            q = (f"Passage: {r['flores_passage']}\nQuestion: {r['question']}\n"
                 + "".join(f"{LETTERS[k]}. {r[f'mc_answer{k+1}']}\n" for k in range(4)) + "Answer:")
            it.append((q, 4, int(r["correct_answer_num"]) - 1))
        out[name] = it
    x = pd.read_parquet(_g("datasets--cambridgeltl--xcopa/snapshots/*/th/test-00000-of-00001.parquet"))
    out["xcopa_th"] = [(f"Premise: {r.premise}\nQuestion: Which option is the more plausible {r.question}?\nA. {r.choice1}\nB. {r.choice2}\nAnswer:", 2, int(r.label))
                       for r in x.itertuples()]
    x = pd.read_parquet(_g("datasets--facebook--xnli/snapshots/*/th/test-00000-of-00001.parquet"))
    idx = sorted(random.Random(seed).sample(range(len(x)), 1000))
    out["xnli_th"] = [(f"Premise: {x.iloc[i].premise}\nHypothesis: {x.iloc[i].hypothesis}\nDoes the premise entail the hypothesis?\nA. entailment\nB. neutral\nC. contradiction\nAnswer:", 3, int(x.iloc[i].label))
                      for i in idx]
    files = sorted(glob.glob(os.path.join(HUB, "datasets--cais--mmlu/snapshots/*/*/test-00000-of-00001.parquet")))
    files = [f for f in files if "/all/" not in f and "/auxiliary_train/" not in f]
    pool = []
    for f in files:
        d = pd.read_parquet(f)
        for r in d.itertuples():
            pool.append((r.subject, r.question, list(r.choices), int(r.answer)))
    idx = sorted(random.Random(seed).sample(range(len(pool)), 1000))
    it = []
    for i in idx:
        s, q, ch, a = pool[i]
        it.append((f"The following is a multiple choice question about {s.replace('_', ' ')}.\n{q}\n" + "".join(f"{LETTERS[k]}. {c}\n" for k, c in enumerate(ch)) + "Answer:", 4, a))
    out["mmlu_1000"] = it
    return out


def thai_ratio(text):
    th = oth = 0
    for ch in text:
        c = unicodedata.category(ch)
        if c[0] in "LM":
            if 0x0E00 <= ord(ch) <= 0x0E7F:
                th += 1
            else:
                oth += 1
    return th / max(th + oth, 1)


def loop_flag(gen_ids, n=10, thr=0.5, min_len=50):
    """Loop = at least min_len generated tokens and fewer than thr of the token n-grams are distinct."""
    if len(gen_ids) < min_len:
        return False
    g = [tuple(gen_ids[k:k + n]) for k in range(len(gen_ids) - n + 1)]
    return len(set(g)) / len(g) < thr


@torch.no_grad()
def eval_gen(core, tok, prompts, device, max_new, bs=25):
    """Greedy generation, thinking off. Returns per-prompt dict(thai_ratio, loop, hit_limit, n_new)."""
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    enc = [prompt_ids(tok, p) for p in prompts]
    order = sorted(range(len(enc)), key=lambda k: len(enc[k]))
    res = [None] * len(enc)
    core.eval()
    for s in range(0, len(order), bs):
        grp = order[s:s + bs]
        L = max(len(enc[k]) for k in grp)
        ids = torch.full((len(grp), L), tok.pad_token_id, dtype=torch.long); att = torch.zeros_like(ids)
        for r, k in enumerate(grp):  # left padding for generation
            ids[r, L - len(enc[k]):] = torch.tensor(enc[k]); att[r, L - len(enc[k]):] = 1
        with torch.autocast(device_type="cuda" if "cuda" in str(device) else "cpu", dtype=torch.bfloat16, enabled="cuda" in str(device)):
            out = core.generate(input_ids=ids.to(device), attention_mask=att.to(device), max_new_tokens=max_new,
                                do_sample=False, eos_token_id=list(eos), pad_token_id=tok.pad_token_id)
        out = out[:, L:].cpu().tolist()
        for r, k in enumerate(grp):
            g = out[r]
            cut = next((q for q, t in enumerate(g) if t in eos), None)
            gen = g if cut is None else g[:cut]
            res[k] = dict(thai_ratio=thai_ratio(tok.decode(gen, skip_special_tokens=True)), loop=bool(loop_flag(gen)),
                          hit_limit=cut is None, n_new=len(gen))
    return res


# ------------------------------------------------------------------ bootstrap
def boot_idx(n, B, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(B, n))


def q1_boot(res, bidx):
    """q1 per bootstrap resample (rows resampled jointly). res from eval_nll."""
    ok = np.array(res["ok"], float); n = np.array(res["nll_sum"]) * ok; c = np.array(res["chars"]) * ok
    return n[bidx].sum(1) / c[bidx].sum(1)
