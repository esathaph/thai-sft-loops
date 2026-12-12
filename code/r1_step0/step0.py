"""EXPLORATORY R1 Step 0 (GATE_R1_STEP0.md). Teacher forcing on generations already on disk; no generation, no training.
usage (GPU steps under the locks, see run_step0.sh):
  python step0.py dev      DEV + A residual states at matched in-loop / productive positions (under own adapter and base)
  python step0.py act      per-generation mean residuals on base-rp q5b texts under base / A / K05 / K10
  python step0.py tf       per-token log P on pooled q5b loop traces under base / A / K05 / K10
  python step0.py think    base residuals on the 20 base thinking traces (layers 15, 19)
  python step0.py weights  CPU: THINK - base SVD, LoRA dW tensors (residual writers), SHIP sanity
  python step0.py analyze  CPU: all statistics -> out/step0_results.json
Outputs: r1_step0/cache/*.npz (not committed, large) and r1_step0/out/*.json (committed). Label: EXPLORATORY.
"""
import os, sys, json, glob, time, math, random
HERE = os.path.dirname(os.path.abspath(__file__)); LINE = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(LINE, 'scripts'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import numpy as np

CACHE = os.path.join(HERE, 'cache'); OUT = os.path.join(HERE, 'out')
os.makedirs(CACHE, exist_ok=True); os.makedirs(OUT, exist_ok=True)
HUB = os.path.expanduser('~/.cache/huggingface/hub')
BASE_DIR = glob.glob(os.path.join(HUB, 'models--Qwen--Qwen3.5-0.8B/snapshots/*'))[0]
THINK_DIR = glob.glob(os.path.join(HUB, 'models--RikiyaT--Qwen3.5-0.8B-weight-space-programming/snapshots/*'))[0]
R = os.path.join(LINE, 'results')
ADP = dict(DEV=os.path.join(R, 'd1/arms/lr0.0004/ckpt_1/adapter.pt'), D1_4M=os.path.join(R, 'd1/arms/lr0.0001/ckpt_4/adapter.pt'),
           A=os.path.join(R, 'd3/arms/A/ckpt_4M/adapter.pt'), K05=os.path.join(R, 'd3b/arms/K05/ckpt_4M/adapter.pt'),
           K10=os.path.join(R, 'd3b/arms/K10/ckpt_4M/adapter.pt'))
D3B_EVAL = dict(base='base', A='A_4M', K05='K05_4M', K10='K10_4M')
LAYERS = [6, 9, 12, 15, 19, 21]; CAND = [9, 15, 19, 21]
SCALE = 32 / 16
POS_LO, POS_HI, BIN, PER_GEN = 32, 512, 32, 48
N = 10


# ------------------------------------------------------------------ token-level definitions (pure python)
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


def load_gens(path):
    return json.load(open(path))


def d1b_prompts():
    import ft_lib as L
    sp = json.load(open(os.path.join(R, 'd1', 'split.json')))
    tr, te = L.load_wangchan()
    return [str(te.iloc[i].Instruction) for i in sp['q5_test_idx']], list(sp['q5_test_idx'])


def te_instr():
    import ft_lib as L
    tr, te = L.load_wangchan()
    return te.Instruction.tolist()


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


# ------------------------------------------------------------------ model + LoRA hooks
class Runner:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        torch.cuda.set_per_process_memory_fraction(0.92, 0)
        self.tok = AutoTokenizer.from_pretrained(BASE_DIR)
        self.m = AutoModelForCausalLM.from_pretrained(BASE_DIR, dtype=torch.bfloat16).cuda().eval()
        self.mods = dict(self.m.named_modules()); self.cur = {}; self.hooks = []

    def set_adapter(self, name):
        torch = self.torch
        for h in self.hooks: h.remove()
        self.hooks = []; self.cur = name
        if name is None or name == 'base': return
        sd = torch.load(ADP[name], map_location='cpu'); pairs = {}
        for k, v in sd.items():
            mod = k.replace('base_model.model.', '').split('.lora_')[0]; ab = 'A' if '.lora_A.' in k else 'B'
            pairs.setdefault(mod, {})[ab] = v.to('cuda', torch.bfloat16)
        for mod, ab in pairs.items():
            A, B = ab['A'], ab['B']
            def hook(module, inp, out, A=A, B=B):
                return out + SCALE * torch.nn.functional.linear(torch.nn.functional.linear(inp[0], A), B)
            self.hooks.append(self.mods[mod].register_forward_hook(hook))
        assert len(self.hooks) == 150, len(self.hooks)

    def prompt(self, instr):
        import ft_lib as L
        return L.prompt_ids(self.tok, instr)

    def forward(self, ids, hidden=True, logp_from=None):
        """ids: list[int]. returns (hidden_states tuple on GPU or None, logp of ids[t+1] for t >= logp_from-1 as numpy)"""
        torch = self.torch
        x = torch.tensor([ids], device='cuda')
        with torch.no_grad():
            o = self.m.model(input_ids=x, output_hidden_states=hidden)
            lp = None
            if logp_from is not None:
                h = o.last_hidden_state[0]; tgt = x[0, 1:]; res = []
                for s in range(logp_from - 1, len(ids) - 1, 256):
                    e = min(s + 256, len(ids) - 1)
                    lg = self.m.lm_head(h[s:e]).float().log_softmax(-1)
                    res.append(lg.gather(1, tgt[s:e, None])[:, 0])
                lp = torch.cat(res).cpu().numpy() if res else np.zeros(0, np.float32)
        return (o.hidden_states if hidden else None), lp


def extract_states(run, prompts, gens, sel, onset_pos, adapter, tag):
    """hidden states (fp16) at selected (gen, pos) for LAYERS; pos = generated-token index -> sequence index len(prompt)+pos."""
    torch = run.torch; run.set_adapter(adapter)
    by = {}
    for k, (gi, t, c) in enumerate(sel): by.setdefault(gi, []).append((k, t))
    for k, (gi, t) in enumerate(onset_pos): by.setdefault(gi, []).append((len(sel) + k, t))
    H = np.zeros((len(LAYERS), len(sel) + len(onset_pos), 1024), np.float16)
    for gi, lst in by.items():
        p = run.prompt(prompts[gi]); mx = max(t for _, t in lst)
        ids = p + gens[gi]['ids'][:mx + 1]
        hs, _ = run.forward(ids)
        rows = [k for k, _ in lst]; pos = torch.tensor([len(p) + t for _, t in lst], device='cuda')
        for li, l in enumerate(LAYERS):
            H[li, rows] = hs[l + 1][0, pos].float().cpu().numpy().astype(np.float16)
    return H


def step_dev():
    run = Runner(); rng = random.Random(0)
    pr_d1, idx_d1 = d1b_prompts()
    gens = load_gens(os.path.join(R, 'd1b/lr0.0004_0.5M_greedy.json'))['gens'] + load_gens(os.path.join(R, 'd1b/lr0.0004_0.5M_rp.json'))['gens']
    prompts = pr_d1 + pr_d1; pidx = idx_d1 + idx_d1; dec = ['greedy'] * 200 + ['rp'] * 200
    sel, onset_pos = class_positions(gens, rng)
    meta = dict(sel=sel, onset=onset_pos, pidx=pidx, dec=dec)
    out = {}
    for ad in ('DEV', 'base'):
        out[ad] = extract_states(run, prompts, gens, sel, onset_pos, ad, 'dev')
    np.savez(os.path.join(CACHE, 'dev_states.npz'), DEV=out['DEV'], base=out['base'])
    json.dump(meta, open(os.path.join(CACHE, 'dev_meta.json'), 'w'))
    # transfer set: A's D3b q5b generations
    TI = te_instr(); rng = random.Random(1)
    ga = load_gens(os.path.join(R, 'd3b/eval/A_4M/q5_greedy.json')); gr = load_gens(os.path.join(R, 'd3b/eval/A_4M/q5_rp.json'))
    gensA = ga['gens'] + gr['gens']; promptsA = [str(TI[i]) for i in ga['prompts_idx']] + [str(TI[i]) for i in gr['prompts_idx']]
    selA, onA = class_positions(gensA, rng)
    outA = {ad: extract_states(run, promptsA, gensA, selA, onA, ad, 'xfer') for ad in ('A', 'base')}
    np.savez(os.path.join(CACHE, 'xfer_states.npz'), A=outA['A'], base=outA['base'])
    json.dump(dict(sel=selA, onset=onA), open(os.path.join(CACHE, 'xfer_meta.json'), 'w'))


def step_act():
    run = Runner(); TI = te_instr()
    g = load_gens(os.path.join(R, 'd3b/eval/base/q5_rp.json')); prompts = [str(TI[i]) for i in g['prompts_idx']]
    res = {}
    for ad in ('base', 'A', 'K05', 'K10'):
        run.set_adapter(ad); M = np.zeros((len(LAYERS), len(g['gens']), 1024), np.float32)
        for gi, gg in enumerate(g['gens']):
            ids = gg['ids']; rep = repeat_mask(ids); pos = [t for t in range(POS_LO, min(POS_HI, len(ids))) if not rep[t]]
            if not pos: continue
            p = run.prompt(prompts[gi]); hs, _ = run.forward(p + ids[:max(pos) + 1])
            ix = run.torch.tensor([len(p) + t for t in pos], device='cuda')
            for li, l in enumerate(LAYERS): M[li, gi] = hs[l + 1][0, ix].float().mean(0).cpu().numpy()
        res[ad] = M
    np.savez(os.path.join(CACHE, 'act_means.npz'), **res)


def loop_traces():
    TI = te_instr(); rng = random.Random(0); tr = []
    for src in ('base', 'A', 'K05', 'K10'):
        for dec in ('greedy', 'rp'):
            g = load_gens(os.path.join(R, 'd3b/eval', D3B_EVAL[src], f'q5_{dec}.json'))
            L = [(i, gg) for i, gg in enumerate(g['gens']) if gg['loop']]
            if dec == 'greedy' and len(L) > 60: L = sorted(rng.sample(L, 60), key=lambda x: x[0])
            for i, gg in L:
                o, p = onset_period(gg['ids'])
                if o is None or not p: continue
                tr.append(dict(src=src, dec=dec, prompt_idx=g['prompts_idx'][i], instr=str(TI[g['prompts_idx'][i]]), ids=gg['ids'], onset=o, period=p))
    return tr


def step_tf():
    run = Runner(); tr = loop_traces(); res = {}
    for ad in ('base', 'A', 'K05', 'K10'):
        run.set_adapter(ad); L = []
        for t in tr:
            p = run.prompt(t['instr']); _, lp = run.forward(p + t['ids'], hidden=False, logp_from=len(p))
            L.append(lp.astype(np.float32))
        res[ad] = L
    np.savez(os.path.join(CACHE, 'tf_logp.npz'), **{f'{ad}_{k}': a for ad, L in res.items() for k, a in enumerate(L)})
    json.dump([{k: v for k, v in t.items() if k not in ('ids', 'instr')} | dict(n=len(t['ids'])) for t in tr], open(os.path.join(CACHE, 'tf_meta.json'), 'w'))


def step_think():
    run = Runner(); run.set_adapter('base')
    mp = glob.glob(os.path.join(HUB, 'datasets--HuggingFaceH4--MATH-500/snapshots/*/test.jsonl'))
    probs = {}
    if mp:
        for l in open(mp[0]): d = json.loads(l); probs[d['unique_id']] = d['problem']
    S = [json.loads(l) for l in open(os.path.join(THINK_DIR, 'eval/samples_base_math500.jsonl'))]
    rng = random.Random(0); X = {15: [], 19: []}; y = []; info = []
    for s in S:
        q = probs.get(s['id'])
        if q is None: info.append(dict(id=s['id'], skipped='no problem text')); continue
        msg = q + '\nPlease reason step by step, and put your final answer within \\boxed{}.'
        pt = run.tok.apply_chat_template([{'role': 'user', 'content': msg}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        p = run.tok(pt, add_special_tokens=False)['input_ids']; ids = run.tok(s['text'], add_special_tokens=False)['input_ids'][:8192]
        rep = repeat_mask(ids); n = len(ids); onset = None
        # onset = first window start w (step 64) such that every later 256-window has >= 90% repeat tokens
        wins = [(w, np.mean(rep[w:w + 256])) for w in range(0, max(n - 256, 1), 64)]
        for k, (w, f) in enumerate(wins):
            if all(ff >= 0.9 for _, ff in wins[k:]): onset = w; break
        loop_pos = [t for t in range(onset + 256, n) if rep[t]] if onset is not None else []
        prod_pos = [t for t in range(64, (onset if onset is not None else n)) if not rep[t]]
        loop_pos = rng.sample(loop_pos, min(64, len(loop_pos))); prod_pos = rng.sample(prod_pos, min(64, len(prod_pos)))
        if not loop_pos and not prod_pos: continue
        hs, _ = run.forward(p + ids)
        for cls, ps in ((1, loop_pos), (0, prod_pos)):
            if not ps: continue
            ix = run.torch.tensor([len(p) + t for t in ps], device='cuda')
            for l in (15, 19): X[l].append(hs[l + 1][0, ix].float().cpu().numpy())
            y += [cls] * len(ps)
        info.append(dict(id=s['id'], n_tok=n, onset=onset, n_loop=len(loop_pos), n_prod=len(prod_pos)))
        del hs; run.torch.cuda.empty_cache()
    np.savez(os.path.join(CACHE, 'think_states.npz'), L15=np.concatenate(X[15]), L19=np.concatenate(X[19]), y=np.array(y))
    json.dump(info, open(os.path.join(CACHE, 'think_meta.json'), 'w'), indent=0)


def step_ctrl():
    """POST-HOC control (Deviation 1): repeat tokens inside NON-looping EOS generations of DEV (copies that are not a loop), under DEV."""
    run = Runner(); pr_d1, idx_d1 = d1b_prompts()
    gens = load_gens(os.path.join(R, 'd1b/lr0.0004_0.5M_greedy.json'))['gens'] + load_gens(os.path.join(R, 'd1b/lr0.0004_0.5M_rp.json'))['gens']
    prompts = pr_d1 + pr_d1; sel = []
    for gi, g in enumerate(gens):
        if g['loop'] or g['hit_limit']: continue
        rep = repeat_mask(g['ids']); sel += [(gi, t, 3) for t in range(POS_LO, min(POS_HI, len(g['ids']))) if rep[t]]
    H = extract_states(run, prompts, gens, sel, [], 'DEV', 'ctrl')
    np.savez(os.path.join(CACHE, 'ctrl_states.npz'), DEV=H); json.dump(dict(sel=sel), open(os.path.join(CACHE, 'ctrl_meta.json'), 'w'))


# ------------------------------------------------------------------ CPU: weights
def step_weights():
    import torch
    from safetensors import safe_open
    fb = safe_open(glob.glob(os.path.join(BASE_DIR, 'model.safetensors*.safetensors'))[0], 'pt')
    ft = safe_open(glob.glob(os.path.join(THINK_DIR, 'model.safetensors*.safetensors'))[0], 'pt')
    out = dict(think={}, ship={})
    # which tensors differ (language model only)
    diff = []
    for k in fb.keys():
        if 'language_model' not in k or k not in ft.keys(): continue
        a, b = fb.get_tensor(k), ft.get_tensor(k)
        if a.shape != b.shape or not torch.equal(a, b): diff.append(k)
    out['think']['differing_tensors'] = diff
    U = {}
    for l in (15, 19):
        k = f'model.language_model.layers.{l}.mlp.down_proj.weight'
        d = ft.get_tensor(k).float() - fb.get_tensor(k).float()
        cols = int((d.abs().sum(0) > 0).sum()); u, s, vh = torch.linalg.svd(d, full_matrices=False)
        U[l] = u[:, 0].numpy()
        out['think'][str(l)] = dict(nonzero_cols=cols, top_sv=float(s[0]), sv_share_top=float(s[0] ** 2 / (s ** 2).sum()), sv_top5=[float(x) for x in s[:5]],
                                    delta_fro=float(d.norm()), rel_to_W=float(d.norm() / fb.get_tensor(k).float().norm()))
    np.savez(os.path.join(CACHE, 'u_think.npz'), L15=U[15], L19=U[19])
    # LoRA dW of residual writers, per layer (fp32), saved for the analysis
    dws = {}
    for name, path in ADP.items():
        sd = torch.load(path, map_location='cpu')
        for k in sd:
            if '.lora_A.' not in k: continue
            mod = k.replace('base_model.model.', '').split('.lora_')[0]
            if not (mod.endswith('mlp.down_proj') or mod.endswith('self_attn.o_proj') or mod.endswith('linear_attn.out_proj')): continue
            A = sd[k].float(); B = sd[k.replace('lora_A', 'lora_B')].float(); dws[f'{name}|{mod}'] = (SCALE * B @ A).numpy().astype(np.float32)
    np.savez(os.path.join(CACHE, 'lora_dw.npz'), **dws)
    # SHIP sanity: model_best - base vs K10 merged dW on residual writers of layers 15, 19
    fs = safe_open(os.path.join(R, 'd3b/model_best/model.safetensors'), 'pt')
    for l in (15, 19):
        for sub in ('mlp.down_proj', 'linear_attn.out_proj', 'self_attn.o_proj'):
            k = f'model.language_model.layers.{l}.{sub}.weight'
            if k not in fs.keys(): continue
            d = fs.get_tensor(k).float() - fb.get_tensor(k).float(); ref = dws.get(f'K10|model.layers.{l}.{sub}')
            if ref is None: continue
            ref = torch.from_numpy(ref)
            out['ship'][k] = dict(rel_err=float((d - ref).norm() / ref.norm()), cos=float((d * ref).sum() / d.norm() / ref.norm()))
    json.dump(out, open(os.path.join(OUT, 'weights.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1)[:3000])


if __name__ == '__main__' and sys.argv[1] != 'analyze':
    cmd = sys.argv[1]
    t0 = time.time()
    dict(dev=step_dev, ctrl=step_ctrl, act=step_act, tf=step_tf, think=step_think, weights=step_weights)[cmd]()
    print(f'{cmd} done {time.time()-t0:.1f}s', flush=True)


# ------------------------------------------------------------------ CPU: analysis
def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


def _unit(v): return v / (np.linalg.norm(v) + 1e-12)


def _boot_ci(vals_fn, n, B=2000, seed=0):
    rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        r = vals_fn(rng.integers(0, n, n))
        if r is not None and np.isfinite(r): bs.append(r)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else [None, None]


def step_analyze():
    res = dict(label='EXPLORATORY', gate='GATE_R1_STEP0.md')
    meta = json.load(open(os.path.join(CACHE, 'dev_meta.json'))); Z = np.load(os.path.join(CACHE, 'dev_states.npz'))
    sel = meta['sel']; ons = meta['onset']; pidx = meta['pidx']
    gi = np.array([s[0] for s in sel]); yy = np.array([s[2] for s in sel]); pr = np.array([pidx[g] for g in gi])
    ug = sorted(set(pidx)); perm = np.random.default_rng(0).permutation(len(ug)); nf, ns = len(ug) // 2, len(ug) // 4
    split = {ug[k]: ('fit' if r < nf else 'sel' if r < nf + ns else 'test') for r, k in enumerate(perm)}
    sp = np.array([split[p] for p in pr])
    on_gi = np.array([o[0] for o in ons]); on_sp = np.array([split[pidx[g]] for g in on_gi])
    nS = len(sel)
    U = {}; per_layer = {}
    for li, l in enumerate(LAYERS):
        X = Z['DEV'][li, :nS].astype(np.float32)
        f = sp == 'fit'; u = _unit(X[f & (yy == 1)].mean(0) - X[f & (yy == 0)].mean(0)); U[l] = u
        s = X @ u
        per_layer[l] = dict(auc_select=_auc(yy[sp == 'sel'], s[sp == 'sel']), auc_test=_auc(yy[sp == 'test'], s[sp == 'test']),
                            auc_fit=_auc(yy[f], s[f]))
    lstar = max(CAND, key=lambda l: per_layer[l]['auc_select'])
    li = LAYERS.index(lstar); X = Z['DEV'][li, :nS].astype(np.float32); s = X @ U[lstar]; t = sp == 'test'
    test_pr = np.array(sorted(set(pr[t]))); pos_of = {p: np.where(t & (pr == p))[0] for p in test_pr}
    def auc_boot(ix):
        rows = np.concatenate([pos_of[test_pr[k]] for k in ix]); return _auc(yy[rows], s[rows])
    auc_primary = _auc(yy[t], s[t]); auc_ci = _boot_ci(auc_boot, len(test_pr), B=1000)
    # logistic probe ceiling (standardised, fit on fit split)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    f = sp == 'fit'; sc = StandardScaler().fit(X[f]); lr = LogisticRegression(C=0.05, max_iter=2000).fit(sc.transform(X[f]), yy[f])
    probe_auc = _auc(yy[t], lr.decision_function(sc.transform(X[t])))
    # onset AUC: first-repeat window tokens (test prompts) vs test productive tokens
    Xo = Z['DEV'][li, nS:].astype(np.float32); so = Xo @ U[lstar]; ot = on_sp == 'test'
    onset_auc = _auc(np.r_[np.ones(ot.sum()), np.zeros((t & (yy == 0)).sum())], np.r_[so[ot], s[t & (yy == 0)]])
    # same tokens under base (direction fit under DEV)
    Xb = Z['base'][li, :nS].astype(np.float32); auc_base_states = _auc(yy[t], (Xb @ U[lstar])[t])
    # transfer to A's q5b generations
    xm = json.load(open(os.path.join(CACHE, 'xfer_meta.json'))); XZ = np.load(os.path.join(CACHE, 'xfer_states.npz'))
    ya = np.array([q[2] for q in xm['sel']]); nA = len(ya)
    xfer = {ad: _auc(ya, XZ[ad][li, :nA].astype(np.float32) @ U[lstar]) for ad in ('A', 'base')}
    uA = {l: _unit(XZ['A'][LAYERS.index(l), :nA][ya == 1].astype(np.float32).mean(0) - XZ['A'][LAYERS.index(l), :nA][ya == 0].astype(np.float32).mean(0)) for l in LAYERS}
    ctrl = None; cp = os.path.join(CACHE, 'ctrl_states.npz')
    if os.path.exists(cp):
        cm = json.load(open(os.path.join(CACHE, 'ctrl_meta.json'))); C = np.load(cp)['DEV'][li].astype(np.float32); cpr = np.array([pidx[q[0]] for q in cm['sel']])
        ct = np.array([split[p] == 'test' for p in cpr]); cpos = np.array([q[1] for q in cm['sel']])
        ctrl = dict(n_nonloop_repeat_tokens=int(len(C)), n_test=int(ct.sum()),
                    auc_inloop_vs_nonloop_repeat_test=_auc(np.r_[np.ones((t & (yy == 1)).sum()), np.zeros(ct.sum())], np.r_[s[t & (yy == 1)], (C @ U[lstar])[ct]]),
                    auc_nonloop_repeat_vs_productive_test=_auc(np.r_[np.ones(ct.sum()), np.zeros((t & (yy == 0)).sum())], np.r_[(C @ U[lstar])[ct], s[t & (yy == 0)]]),
                    median_pos_nonloop_repeat=float(np.median(cpos)) if len(cpos) else None)
    res['M1'] = dict(posthoc_copy_control=ctrl, n_tokens=int(nS), n_per_class=int((yy == 1).sum()), split_prompts={k: int(sum(1 for v in split.values() if v == k)) for k in ('fit', 'sel', 'test')},
                     per_layer={str(l): v for l, v in per_layer.items()}, l_star=lstar, AUC_primary=auc_primary, AUC_primary_ci95_prompt_boot=auc_ci,
                     probe_auc_test=probe_auc, onset_auc_test=onset_auc, auc_test_same_tokens_under_base=auc_base_states,
                     transfer_auc_A_q5b={'under_A': xfer['A'], 'under_base': xfer['base'], 'n_tokens': int(nA)},
                     cos_uDEV_uA={str(l): float(U[l] @ uA[l]) for l in LAYERS})
    # ---------------- M2
    UT = np.load(os.path.join(CACHE, 'u_think.npz')); ut = {15: UT['L15'], 19: UT['L19']}
    rng = np.random.default_rng(0); null = {15: [], 19: []}
    for l in (15, 19):
        Xl = Z['DEV'][LAYERS.index(l), :nS].astype(np.float32)[f]; yf = yy[f]
        for _ in range(200):
            yp = rng.permutation(yf); null[l].append(abs(float(_unit(Xl[yp == 1].mean(0) - Xl[yp == 0].mean(0)) @ ut[l])))
    m2 = dict(cos={str(l): float(U[l] @ ut[l]) for l in (15, 19)}, cos_lstar_vs_think15=float(U[lstar] @ ut[15]), cos_lstar_vs_think19=float(U[lstar] @ ut[19]),
              cos_uA={str(l): float(uA[l] @ ut[l]) for l in (15, 19)}, cos_think15_think19=float(ut[15] @ ut[19]),
              perm_null_abs_cos_p95={str(l): float(np.percentile(null[l], 95)) for l in (15, 19)}, isotropic_sd=1 / math.sqrt(1024))
    tp = os.path.join(CACHE, 'think_states.npz')
    if os.path.exists(tp):
        T = np.load(tp); yt = T['y']; tm = json.load(open(os.path.join(CACHE, 'think_meta.json')))
        md = {}
        for l in (15, 19):
            Xt = T[f'L{l}']
            if (yt == 1).sum() and (yt == 0).sum():
                um = _unit(Xt[yt == 1].mean(0) - Xt[yt == 0].mean(0))
                md[str(l)] = dict(cos_with_think_edit=float(um @ ut[l]), cos_with_uSFT=float(um @ U[l]), auc_in_sample=_auc(yt, Xt @ um),
                                  auc_of_think_edit_dir=_auc(yt, Xt @ ut[l]), auc_of_uSFT=_auc(yt, Xt @ U[l]))
        m2['thinking_trace_meandiff'] = dict(n_loop=int((yt == 1).sum()), n_prod=int((yt == 0).sum()), n_traces=len(tm),
                                             traces_with_onset=sum(1 for x in tm if x.get('onset') is not None), per_layer=md)
    else:
        m2['thinking_trace_meandiff'] = 'SKIPPED (step not run)'
    res['M2'] = m2
    # ---------------- M3
    W = json.load(open(os.path.join(OUT, 'weights.json'))); DW = np.load(os.path.join(CACHE, 'lora_dw.npz'))
    dirs = {'uSFT_l*': (U[lstar], lstar), 'uTHINK15': (ut[15], 15), 'uTHINK19': (ut[19], 19)}
    rvec = [_unit(np.random.default_rng(100 + k).standard_normal(1024)) for k in range(100)]
    m3 = {}
    for ad in ADP:
        m3[ad] = {}
        for dn, (u, L) in dirs.items():
            num_all = den_all = num_l = den_l = 0.0; rnull = np.zeros(len(rvec)); rden = 0.0
            for k in DW.files:
                a, mod = k.split('|')
                if a != ad: continue
                lay = int(mod.split('.')[2])
                if lay > L: continue
                d = DW[k]; pu = float(((u @ d) ** 2).sum()); fr = float((d ** 2).sum())
                num_all += pu; den_all += fr
                if lay == L: num_l += pu; den_l += fr
                for j, r in enumerate(rvec): rnull[j] += float(((r @ d) ** 2).sum())
                rden += fr
            m3[ad][dn] = dict(enrichment_layers_le_L=1024 * num_all / den_all, enrichment_layer_L_only=1024 * num_l / den_l if den_l else None,
                              abs_write_norm_le_L=math.sqrt(num_all), dW_fro_le_L=math.sqrt(den_all),
                              random_dir_enrichment_p5_p95=[float(np.percentile(1024 * rnull / rden, 5)), float(np.percentile(1024 * rnull / rden, 95))])
    AM = np.load(os.path.join(CACHE, 'act_means.npz')); ok = np.abs(AM['base'][0]).sum(1) > 0
    sep = {}
    for dn, (u, L) in dirs.items():
        l_use = L if L in LAYERS else lstar; lj = LAYERS.index(l_use); Xd = Z['DEV'][lj, :nS].astype(np.float32)
        sep[dn] = float((Xd[yy == 1] @ u).mean() - (Xd[yy == 0] @ u).mean())
    act = {}
    for dn, (u, L) in dirs.items():
        lj = LAYERS.index(L); proj = {ad: AM[ad][lj][ok] @ u for ad in ('base', 'A', 'K05', 'K10')}; n = int(ok.sum())
        act[dn] = dict(layer=L, loop_minus_prod_separation_DEV=sep[dn],
                       **{f'shift_{ad}_vs_base': float((proj[ad] - proj['base']).mean()) for ad in ('A', 'K05', 'K10')},
                       **{f'shift_{ad}_vs_base_ci': _boot_ci(lambda ix, ad=ad: float((proj[ad][ix] - proj['base'][ix]).mean()), n) for ad in ('A', 'K05', 'K10')},
                       A_minus_K10=float((proj['A'] - proj['K10']).mean()), A_minus_K10_ci=_boot_ci(lambda ix: float((proj['A'][ix] - proj['K10'][ix]).mean()), n), n_texts=n)
    res['M3'] = dict(weight_write_share=m3, activation_shift_on_base_rp_texts=act, ship_sanity=W.get('ship'), think_edit=W.get('think'))
    # ---------------- M4
    m4 = dict(entry_hazard_per_1k={}, tf={})
    for dec in ('rp', 'greedy'):
        H = {}
        for ad in ('base', 'A', 'K05', 'K10'):
            g = load_gens(os.path.join(R, 'd3b/eval', D3B_EVAL[ad], f'q5_{dec}.json')); ev, ex = [], []
            for gg in g['gens']:
                if gg['loop']:
                    o, _ = onset_period(gg['ids']); ev.append(1); ex.append(o if o is not None else len(gg['ids']))
                else:
                    ev.append(0); ex.append(len(gg['ids']))
            H[ad] = (np.array(ev), np.array(ex, float), g['prompts_idx'])
        assert all(H[a][2] == H['base'][2] for a in H)
        hz = lambda a, ix: 1000 * H[a][0][ix].sum() / max(H[a][1][ix].sum(), 1)
        n = len(H['base'][0]); allix = np.arange(n)
        m4['entry_hazard_per_1k'][dec] = dict(**{ad: float(hz(ad, allix)) for ad in H}, loops={ad: int(H[ad][0].sum()) for ad in H},
                                              A_minus_K10=float(hz('A', allix) - hz('K10', allix)), A_minus_K10_ci=_boot_ci(lambda ix: hz('A', ix) - hz('K10', ix), n),
                                              K05_minus_K10=float(hz('K05', allix) - hz('K10', allix)))
    tm = json.load(open(os.path.join(CACHE, 'tf_meta.json'))); TF = np.load(os.path.join(CACHE, 'tf_logp.npz'))
    ent = {ad: [] for ad in ('base', 'A', 'K05', 'K10')}; first = {ad: [] for ad in ent}; ex = {ad: [] for ad in ent}; pc = {ad: [] for ad in ent}; keep = []
    for k, t in enumerate(tm):
        o, p, n = t['onset'], t['period'], t['n']
        if o + p + 10 > n or o + 3 * p > n: continue
        keep.append(k)
        for ad in ent:
            lp = TF[f'{ad}_{k}']
            ent[ad].append(float(lp[o + p:o + p + 10].mean())); first[ad].append(float(lp[o:o + 10].mean()))
            w = [1 - math.exp(float(lp[s:s + p].sum())) for s in range(o + 2 * p, n - p + 1, p)]
            ex[ad].append(float(np.mean(w))); pc[ad].append(float(np.exp(lp[o + 2 * p:]).mean()))
    src = np.array([tm[k]['src'] for k in keep]); nk = len(keep)
    arr = lambda D: {ad: np.array(v) for ad, v in D.items()}
    ent, first, ex, pc = arr(ent), arr(first), arr(ex), arr(pc)
    def summ(D, mask=None):
        mk = np.ones(nk, bool) if mask is None else mask; nn = int(mk.sum()); ii = np.where(mk)[0]
        return dict(**{ad: float(D[ad][mk].mean()) for ad in D}, A_minus_K10=float((D['A'][mk] - D['K10'][mk]).mean()),
                    A_minus_K10_ci=_boot_ci(lambda ix: float((D['A'][ii[ix]] - D['K10'][ii[ix]]).mean()), nn), n=nn)
    m4['tf'] = dict(n_traces=nk, by_source={s_: int((src == s_).sum()) for s_ in sorted(set(src))},
                    entry_first_repeat_logp=summ(ent), first_occurrence_logp=summ(first), exit_hazard_per_cycle=summ(ex), p_continue=summ(pc),
                    exit_hazard_per_cycle_by_source={s_: summ(ex, src == s_) for s_ in sorted(set(src)) if (src == s_).sum() >= 5},
                    entry_first_repeat_logp_by_source={s_: summ(ent, src == s_) for s_ in sorted(set(src)) if (src == s_).sum() >= 5})
    res['M4'] = m4
    # ---------------- decision
    excl = lambda ci: ci[0] is not None and (ci[0] > 0 or ci[1] < 0)
    tests = {'entry_hazard_rp': m4['entry_hazard_per_1k']['rp']['A_minus_K10_ci'], 'entry_hazard_greedy': m4['entry_hazard_per_1k']['greedy']['A_minus_K10_ci'],
             'tf_entry_logp': m4['tf']['entry_first_repeat_logp']['A_minus_K10_ci'], 'tf_exit_hazard': m4['tf']['exit_hazard_per_cycle']['A_minus_K10_ci']}
    diff = {k: excl(v) for k, v in tests.items()}
    stop = (auc_primary < 0.75) and not any(diff.values())
    exci = m4['tf']['exit_hazard_per_cycle']['A_minus_K10_ci']
    t4_entry = any(m4['entry_hazard_per_1k'][d]['A_minus_K10_ci'][0] > 0 for d in ('rp', 'greedy'))
    t4_exit_same = exci[0] <= 0 <= exci[1]; t4_fail = (exci[1] < 0) or not t4_entry
    res['decision'] = dict(AUC_primary=auc_primary, l_star=lstar, measurable_difference=diff, any_difference=any(diff.values()),
                           verdict='STOP-R1' if stop else 'CONTINUE',
                           T3a_separable_auc_ge_0_85=auc_primary >= 0.85,
                           T3b_abs_cos_lt_0_3_both=all(abs(m2['cos'][str(l)]) < 0.3 for l in (15, 19)),
                           T3b_fail_abs_cos_gt_0_5=any(abs(m2['cos'][str(l)]) > 0.5 for l in (15, 19)),
                           T4_entry_lower_in_K10=t4_entry, T4_exit_unchanged=t4_exit_same,
                           T4_reading='HOLDS' if (t4_entry and t4_exit_same) else ('FAILS' if t4_fail else 'NEITHER'))
    json.dump(res, open(os.path.join(OUT, 'step0_results.json'), 'w'), indent=1)
    print(json.dumps(res['decision'], indent=1))


if __name__ == '__main__' and sys.argv[1] == 'analyze':
    step_analyze()
