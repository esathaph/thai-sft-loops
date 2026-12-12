"""LOCAL-FT R1 Step 1 runner (DRAFT): one bounded, resumable unit of work per call (queue_r1s1.sh holds the locks).
usage: python r1s1_run.py [--out DIR] [--ref D3DIR] [--ref3b D3BDIR] [--adapter-a P] [--adapter-k10 P] [--think-dir D] [--device cuda|cpu]
                          [--smoke] [--parse-only] CMD ...
  split [--preview]          CPU: fresh q5e (400, Random(10), disjoint from every earlier q5 set, train, SD pool, Step 0 traces) + LP fit/select split
  editthink [--preview]      CPU: THINK tensors (layers 15, 19) -> edits/think.safetensors, rank-1 report, random controls rand_think_s{1..4}
  lpfit                      GPU: A's q5b traces under A -> u(l), delta(l), PDHG LP per candidate layer, AHA layer rank on the SELECTION split,
                             edits/lp.safetensors + rand_lp_s{1..4}; edit sha256 logged before any q5e generation
  editcheck                  GPU: bit-identity of every overlay (apply/revert), THINK == checkpoint, A-path parity on D3b's first rp batch
  eval --arm ARM --part q5greedy|q5rp|gates     GPU: the frozen D3 eval path with the arm's adapter (unmerged) and edit overlay
  tfexit                     GPU: teacher-forced log P on pooled A q5e loop traces under every available arm (exit hazard)
  verdict                    CPU: verdict.json (contrasts, fractions, P5, entry/exit, gates, labels)
Arms: base, A, AT, AL, ART, ARL, K10, KT (+ ART2-4, ARL2-4 for chain 3). The frozen D3b runner (d3b_run.Runner3b <- d3_run.Runner) is
SUBCLASSED, not modified. --smoke = tiny random model on CPU for plumbing tests only, NEVER a result.
Exit: 0 ok, 1 uncaught exception, 2 usage, 3 precondition (missing input, sha256 mismatch, bit-identity failure)."""
import os, sys, json, time, glob, argparse, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d3b_run

CHAIN3_ARMS = ["ART2", "ART3", "ART4", "ARL2", "ARL3", "ARL4"]
ARM_NAMES = ["base", "A", "AT", "AL", "ART", "ARL", "K10", "KT"] + CHAIN3_ARMS
REUSED_GATES = ("base", "A", "K10")
PARTS = ["q5greedy", "q5rp", "gates"]
HUB = os.path.expanduser("~/.cache/huggingface/hub")


def build_parser():
    ap = argparse.ArgumentParser(prog="r1s1_run.py")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ref", default=None, help="D3 results dir (read-only; default results/d3)")
    ap.add_argument("--ref3b", default=None, help="D3b results dir (read-only; default results/d3b)")
    ap.add_argument("--adapter-a", default=None); ap.add_argument("--adapter-k10", default=None)
    ap.add_argument("--think-dir", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--parse-only", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split"); s.add_argument("--preview", action="store_true")
    s = sub.add_parser("editthink"); s.add_argument("--preview", action="store_true")
    sub.add_parser("lpfit")
    sub.add_parser("editcheck")
    s = sub.add_parser("eval"); s.add_argument("--arm", choices=ARM_NAMES, required=True); s.add_argument("--part", choices=PARTS, required=True)
    sub.add_parser("tfexit")
    sub.add_parser("verdict")
    return ap


def validate(a):
    if a.smoke and not (a.adapter_a and a.adapter_k10):
        return "--smoke needs --adapter-a and --adapter-k10 (tiny adapters)"
    if a.cmd == "eval":
        if a.part == "gates" and a.arm in REUSED_GATES:
            return f"{a.arm} q1/gates are reused read-only (D3/D3b files); gates are measured only for edited arms"
        if a.arm in CHAIN3_ARMS and a.part != "q5greedy":
            return "extra random seeds (chain 3) are decoded greedy only"
    return None


def main(argv=None):
    a = build_parser().parse_args(argv)
    err = validate(a)
    if err:
        print("usage error:", err, file=sys.stderr); return 2
    if a.parse_only:
        print("parse ok", a.cmd); return 0
    if a.device == "cpu" or a.smoke:
        os.environ["LOCALFT_CPU"] = "1"
    R = Runner1(a)
    return getattr(R, "cmd_" + a.cmd)()


Pre = d3b_run.Pre


class Runner1(d3b_run.Runner3b):
    def __init__(self, a):
        import r1s1_lib as S
        self.S = S
        if a.out is None:
            a.out = S.DEFAULT_OUT
        a.ref = a.ref or S.D3_OUT
        for k in ("model", "ckpt", "part"):
            if not hasattr(a, k):
                setattr(a, k, None)
        if a.cmd == "eval":
            a.model = a.arm; a.ckpt = None if a.arm == "base" else "4M"
        super().__init__(a)
        self.ref3b = a.ref3b or S.D3B_OUT
        rl = S.P1S["reuse"]
        self.adp = dict(A=a.adapter_a or os.path.join(S.LINE, rl["a_adapter"]), K10=a.adapter_k10 or os.path.join(S.LINE, rl["k10_adapter"]))
        self.think_dir = a.think_dir or (glob.glob(os.path.join(HUB, "models--RikiyaT--Qwen3.5-0.8B-weight-space-programming/snapshots/*")) or [None])[0]
        self.base_dir = (glob.glob(os.path.join(HUB, "models--Qwen--Qwen3.5-0.8B/snapshots/*")) or [None])[0]
        self.overlay_info = None
        self.smoke_layers = {15: 1, 19: 3}          # smoke: THINK layers mapped into the 4-layer tiny model
        self.min_rows = 50 if self.real else 5

    # ---------------------------------------------------------------- helpers
    def r3b(self, *x):
        return os.path.join(self.ref3b, *x)

    def e(self, *x):
        return self.p("edits", *x)

    def think_layers(self):
        L = self.S.EDITS["think"]["layers"]
        return L if self.real else [self.smoke_layers[l] for l in L]

    def adapter_path(self):
        arm = self.a.model
        which = self.S.ARMS["adapter"].get(arm) if arm else None
        return None if which is None else self.adp[which]

    def check_adapter(self, which):
        rl = self.S.P1S["reuse"]
        self.check_sha(self.adp[which], rl["a_adapter_sha256"] if which == "A" else rl["k10_adapter_sha256"])

    def load_edit(self, name):
        from safetensors.torch import load_file
        f = self.e(name + ".safetensors")
        if not os.path.exists(f):
            raise Pre("missing edit " + f)
        return {int(k): v for k, v in load_file(f).items()}

    def require_editcheck(self):
        ec = self.jmaybe(self.p("editcheck.json"))
        if not (ec and ec.get("ok")):
            raise Pre("editcheck.json missing or not ok: run editcheck first")
        return ec

    def new_model(self):
        """Inherited model build (memory cap 0.92, bf16 base, peft LoRA), then the arm's edit overlay on the base down_proj weights."""
        pm = super().new_model()
        arm = self.a.model if self.a.cmd == "eval" else None
        name = self.S.ARMS["edit"].get(arm) if arm else None
        if name:
            ec = self.require_editcheck()
            tensors = self.load_edit(name)
            info = self.S.Overlay(pm).apply(tensors, cast=not self.real)
            if not (info["edited_equal_stored"] and info["rest_unchanged"]):
                raise Pre("overlay bit-identity failed for " + name)
            exp = ec["edits"][name]["sha_edited"]
            if {str(k): v for k, v in info["sha_edited"].items()} != exp:
                raise Pre("edit tensors differ from the ones editcheck verified: " + name)
            self.overlay_info = dict(edit=name, **info)
        return pm

    def cmd_eval(self):
        a = self.a
        if a.model not in ("base",):
            self.check_adapter(self.S.ARMS["adapter"][a.model])
        rc = super().cmd_eval()           # Runner3b -> frozen d3_run.Runner.cmd_eval (q5rp, q5greedy, gates incl. q1), split.json from out/
        if rc == 0 and self.overlay_info:
            tag = "base" if a.model == "base" else f"{a.model}_{a.ckpt}"
            self.jdump(dict(self.overlay_info, part=a.part, time=time.strftime("%F %T")), self.p("eval", tag, f"overlay_{a.part}.json"))
        return rc

    def rp_tensors(self, path, keys):
        from safetensors import safe_open
        f = safe_open(path, "pt")
        return {k: f.get_tensor(k) for k in keys}

    # ---------------------------------------------------------------- split (CPU)
    def build_draws(self):
        L, D3, B, S, dt = self.L, self.D3, self.B, self.S, self.data
        import d3c_lib as C, d3_lock as K
        self.check_sha(self.rf("split.json"), B.P3B["reuse"]["d3_split_sha256"])
        self.check_sha(self.r3b("split.json"), S.P1S["reuse"]["d3b_split_sha256"])
        sp3, sp3b = self.jload(self.rf("split.json")), self.jload(self.r3b("split.json"))
        d1 = D3.d1_split()
        assert sp3["q1_test_idx"] == d1["q1_test_idx"] and sp3["alpaca_idx"] == d1["alpaca_idx"]
        sd_user = {D3.norm(L.user_text(dt["tr_I"][r], dt["tr_N"][r])) for r in sp3["sd_pool"]}
        prev3 = list(sp3["q5_d3_idx"]) + list(sp3b["q5_d3b_idx"]) + list(sp3b["q5_d3c_idx"])
        q5d, _ = C.make_q5d(dt["tr_I"], dt["te_I"], dt["te_N"], d1, prev3, sd_user, C.P3C["data"]["n_q5_d3d"], C.P3C["data"]["seed_q5_d3d"])
        if K.list_sha(q5d) != S.P1S["frozen_draws"]["q5d_idx_sorted_sha256_from_d3c"]:
            raise Pre("recomputed q5d differs from prereg_d3c's frozen sha256")
        prev = prev3 + list(q5d)
        d = S.P1S["data"]
        n = d["n_q5e"] if self.real else self.d["n_q5_d3"]
        q5e, nc = S.make_q5e(dt["tr_I"], dt["te_I"], dt["te_N"], d1, prev, sd_user, n, d["seed_q5e"])
        nb = len(sp3b["q5_d3b_idx"]) if self.real else 8
        fit, sel = S.lp_split(nb, d["lp_select_share"], d["lp_split_seed"])
        return dict(sp3=sp3, sp3b=sp3b, d1=d1, q5d=q5d, q5e=q5e, nc=nc, prev=prev, sd_user=sd_user, fit=fit, sel=sel)

    def math500_texts(self):
        mp = glob.glob(os.path.join(HUB, "datasets--HuggingFaceH4--MATH-500/snapshots/*/test.jsonl"))
        return {self.D3.norm(json.loads(l)["problem"]) for l in open(mp[0])} if mp else set()

    def cmd_split(self):
        D3, S, dt = self.D3, self.S, self.data
        import d3_lock as K
        if not self.a.preview and os.path.exists(self.r("split.json")):
            print("split already done"); return 0
        dr = self.build_draws(); q5e = dr["q5e"]; n = len(q5e)
        excl = set(dr["d1"]["q1_test_idx"]) | set(dr["d1"]["q5_test_idx"]) | set(dr["prev"])
        txt = [D3.norm(dt["te_I"][i]) for i in q5e]
        assert not set(q5e) & excl and len(set(txt)) == n
        assert not set(txt) & {D3.norm(dt["te_I"][i]) for i in excl}
        assert not set(txt) & {D3.norm(x) for x in dt["tr_I"]} and not set(txt) & dr["sd_user"]
        assert not set(txt) & self.math500_texts()                       # Step 0 thinking traces (English MATH-500)
        assert all(D3.q5_like(dt["te_I"][i], dt["te_N"][i]) for i in q5e)
        sha = K.list_sha(q5e)
        if self.a.preview:
            import collections
            from ft_lib import load_wangchan
            te = load_wangchan()[1]
            mix = collections.Counter(str(te.iloc[i].Task_type) for i in q5e)
            out = dict(label="PREVIEW (drafting / THRESHOLD-LOCK input; no model output exists on q5e)", n=n, n_candidates=dr["nc"], q5e_idx_sorted_sha256=sha,
                       task_mix=dict(mix.most_common()), lp_fit_n=len(dr["fit"]), lp_select_n=len(dr["sel"]), time=time.strftime("%F %T"))
            try:
                c = self.B.char3_max_cos([dt["te_I"][i] for i in q5e], list(dt["tr_I"]))
                out["near_dup_char3_cos_vs_train"] = dict(median=float(self.np.median(c)), p90=float(self.np.percentile(c, 90)),
                                                         n_ge_0_9=int((c >= 0.9).sum()), n_ge_0_8=int((c >= 0.8).sum()))
            except Exception as ex:                                           # preview statistics only
                out["near_dup_error"] = str(ex)[:200]
            f = os.path.join(S.LINE, "r1_step1", "preview_q5e.json") if self.real else self.p("preview_q5e.json")
            self.jdump(out, f); print(json.dumps(out)[:600]); return 0
        if self.real:
            fz = S.P1S["frozen_draws"]["q5e_idx_sorted_sha256"]
            if not fz:
                raise Pre("prereg_r1s1 frozen_draws.q5e_idx_sorted_sha256 is not set (DRAFT): run split --preview at THRESHOLD-LOCK")
            assert sha == fz, "q5e draw differs from the frozen sha256"
        self.jdump(dict(q1_test_idx=dr["sp3"]["q1_test_idx"], alpaca_idx=dr["sp3"]["alpaca_idx"], q5_d3_idx=q5e, q5e_idx=q5e,
                        q5_key_note="q5_d3_idx holds the R1S1 prompts (= q5e_idx) so the frozen d3_run cmd_eval is reused unchanged",
                        previous_q5_idx=dr["prev"], n_candidates=dr["nc"], q5e_sha256=sha, q5b_idx=dr["sp3b"]["q5_d3b_idx"],
                        lp_fit_pos=dr["fit"], lp_select_pos=dr["sel"]), self.r("split.json"))
        self.log("split done q5e", n, "candidates", dr["nc"], "lp fit/select", len(dr["fit"]), len(dr["sel"]))
        return 0

    # ---------------------------------------------------------------- THINK edit + its random controls (CPU)
    def base_think_tensors(self):
        """{layer: (W0 bf16, W_think bf16)}. Real: the two checkpoints' safetensors; smoke: the tiny model + a synthetic rank-1 edit."""
        torch, np = self.torch, self.np
        if self.real:
            fb = glob.glob(os.path.join(self.base_dir, "model.safetensors*.safetensors"))[0]
            ft = glob.glob(os.path.join(self.think_dir, "model.safetensors*.safetensors"))[0]
            keys = {l: f"model.language_model.layers.{l}.mlp.down_proj.weight" for l in self.think_layers()}
            tb, tt = self.rp_tensors(fb, keys.values()), self.rp_tensors(ft, keys.values())
            return {l: (tb[k], tt[k]) for l, k in keys.items()}
        pm = super().new_model(); out = {}
        for l in self.think_layers():
            W0 = self.S.find_down_proj(pm, l).detach().cpu().to(torch.bfloat16)
            rng = np.random.default_rng(l); u = self.S.unit(rng.standard_normal(W0.shape[0]))
            v = np.zeros(W0.shape[1]); cols = rng.choice(W0.shape[1], 4, replace=False); v[cols] = rng.standard_normal(4) * 0.5
            out[l] = (W0, self.S.edit_tensor(W0, u, v))
        return out

    def differing_tensors(self):
        from safetensors import safe_open
        fb = safe_open(glob.glob(os.path.join(self.base_dir, "model.safetensors*.safetensors"))[0], "pt")
        ft = safe_open(glob.glob(os.path.join(self.think_dir, "model.safetensors*.safetensors"))[0], "pt")
        diff = []
        for k in fb.keys():
            if "language_model" not in k:
                continue
            if k not in ft.keys():
                diff.append(k); continue
            a, b = fb.get_tensor(k), ft.get_tensor(k)
            if a.shape != b.shape or not self.torch.equal(a, b):
                diff.append(k)
        return diff

    def cmd_editthink(self):
        S, np = self.S, self.np
        from safetensors.torch import save_file
        if not self.a.preview and os.path.exists(self.e("think.json")):
            print("editthink already done"); return 0
        T = self.base_think_tensors()
        if self.real:
            diff = self.differing_tensors()
            want = [f"model.language_model.layers.{l}.mlp.down_proj.weight" for l in self.think_layers()]
            if sorted(diff) != sorted(want):
                raise Pre("THINK differs from base in other tensors than the two down_proj: " + str(diff[:6]))
        ck = {str(l): S.tensor_sha(wt) for l, (_, wt) in T.items()}
        if self.a.preview:
            out = dict(label="PREVIEW", think_tensor_sha256=ck, time=time.strftime("%F %T"))
            self.jdump(out, os.path.join(S.LINE, "r1_step1", "preview_think.json") if self.real else self.p("preview_think.json"))
            print(json.dumps(out)); return 0
        if self.real and S.P1S["reuse"]["think_tensor_sha256"] != ck:
            raise Pre("THINK tensors differ from the sha256 frozen in prereg_r1s1 reuse.think_tensor_sha256")
        os.makedirs(self.e(), exist_ok=True)
        info = dict(layers={}, random={}, checkpoint_sha256=ck)
        save_file({str(l): wt.contiguous() for l, (_, wt) in T.items()}, self.e("think.safetensors"))
        R = S.EDITS["random"]; seeds = [R["primary_seed"]] + list(R["chain3_seeds"])
        rank1 = {}
        for l, (w0, wt) in T.items():
            rep = S.rank1_report(wt.double().numpy() - w0.double().numpy())
            rank1[l] = rep
            info["layers"][str(l)] = dict(S.edit_info(w0, wt), sigma1=rep["sigma"], share=rep["share"], n_cols=int(len(rep["cols"])), cols=[int(c) for c in rep["cols"]])
        for s in seeds:
            tens, ri = {}, {}
            for l, (w0, wt) in T.items():
                rep = rank1[l]; q = S.random_orthogonal(rep["u"], s, l)
                w = S.edit_tensor(w0, q, rep["sigma"] * rep["v"]); tens[str(l)] = w.contiguous()
                ei = S.edit_info(w0, w); fro_t = info["layers"][str(l)]["delta_fro"]
                ri[str(l)] = dict(ei, cos_q_u=float(q @ rep["u"]), fro_ratio=ei["delta_fro"] / fro_t,
                                  fro_match=abs(ei["delta_fro"] / fro_t - 1) <= R["frobenius_match_tol"])
            save_file(tens, self.e(f"rand_think_s{s}.safetensors")); info["random"][f"rand_think_s{s}"] = ri
        np.savez(self.e("think_rank1.npz"), **{f"u{l}": r["u"] for l, r in rank1.items()}, **{f"v{l}": r["sigma"] * r["v"] for l, r in rank1.items()})
        if not all(x["fro_match"] for ri in info["random"].values() for x in ri.values()):
            raise Pre("random THINK control not Frobenius-matched within tolerance")
        info["time"] = time.strftime("%F %T")
        self.jdump(info, self.e("think.json")); self.log("editthink done", {l: v["sha256"][:12] for l, v in info["layers"].items()})
        return 0

    # ---------------------------------------------------------------- LP fit (GPU)
    def lp_traces(self):
        """[[greedy gen, rp gen] per q5b position] from D3b A_4M (sha-checked in real mode) and the instructions."""
        S, dt = self.S, self.data
        out = []
        for dec in ("greedy", "rp"):
            f = self.r3b("eval", "A_4M", f"q5_{dec}.json")
            self.check_sha(f, S.P1S["reuse"]["lp_traces_sha256"][f"A_4M/q5_{dec}.json"])
            out.append(self.jload(f))
        assert out[0]["prompts_idx"] == out[1]["prompts_idx"]
        sp = self.jload(self.r("split.json"))
        assert out[0]["prompts_idx"] == sp["q5b_idx"], "LP traces are not the q5b generations"
        idx = out[0]["prompts_idx"]
        if not self.real:
            idx = idx[:8]
        gens = [[out[0]["gens"][p], out[1]["gens"][p]] for p in range(len(idx))]
        if not self.real:     # smoke: truncate traces so the tiny CPU model stays fast
            gens = [[dict(g, ids=g["ids"][:160]) for g in gg] for gg in gens]
        return [str(dt["te_I"][i]) for i in idx], gens, sp

    def eff_down_proj(self, sd, layer, W0):
        """W0 + (alpha/r) B A for A's LoRA on layers.<l>.mlp.down_proj (fp32)."""
        torch = self.torch
        ka = [k for k in sd if k.endswith(f"layers.{layer}.mlp.down_proj.lora_A.weight")]
        if not ka:
            return W0.float()
        A_ = sd[ka[0]].float(); B_ = sd[ka[0].replace("lora_A", "lora_B")].float()
        return W0.float() + self.S.SCALE * (B_ @ A_)

    def cmd_lpfit(self):
        torch, np, S = self.torch, self.np, self.S
        from safetensors.torch import save_file
        if os.path.exists(self.e("lp_layers.json")):
            print("lpfit already done"); return 0
        if not os.path.exists(self.e("think.json")):
            raise Pre("run editthink first")
        self.check_adapter("A")
        instr, gens, sp = self.lp_traces()
        rows = S.lp_rows(gens, [p for p in sp["lp_fit_pos"] if p < len(gens)], [p for p in sp["lp_select_pos"] if p < len(gens)])
        cls = np.array([r[3] for r in rows]); split = np.array([r[4] for r in rows])
        pm = super().new_model(); sd = torch.load(self.adp["A"], map_location="cpu"); self.load_lora_sd(pm, sd)
        core = pm.base_model.model; core.eval()
        nl = core.config.num_hidden_layers
        cand = [l for l in S.EDITS["lp"]["candidate_layers"] if l < nl] if self.real else list(range(nl))
        by = {}
        for k, (p, dk, t, c, s) in enumerate(rows):
            by.setdefault((p, dk), []).append((k, t))
        t0 = time.time(); results, sols, reader = [], {}, {}
        for g0 in range(0, len(cand), 8):
            grp = cand[g0:g0 + 8]
            H = {l: np.zeros((len(rows), core.config.intermediate_size), np.float16) for l in grp}
            Rz = {l: np.zeros((len(rows), core.config.hidden_size), np.float16) for l in grp}
            store, hooks = {}, []
            for l in grp:
                m = [mm for n, mm in pm.named_modules() if n.endswith(f"layers.{l}.mlp.down_proj")][0]
                hooks.append(m.register_forward_pre_hook(lambda mod, inp, l=l: store.__setitem__(l, inp[0].detach())))
            try:
                for (p, dk), lst in by.items():
                    ids = self.L.prompt_ids(self.tok, instr[p]); off = len(ids)
                    mx = max(t for _, t in lst); x = torch.tensor([ids + gens[p][dk]["ids"][:mx + 1]], device=self.dev)
                    with torch.no_grad():
                        o = core.model(input_ids=x, output_hidden_states=True)
                    rr = [k for k, _ in lst]; pos = torch.tensor([off + t for _, t in lst], device=self.dev)
                    for l in grp:
                        H[l][rr] = store[l][0, pos].float().cpu().numpy().astype(np.float16)
                        Rz[l][rr] = o.hidden_states[l + 1][0, pos].float().cpu().numpy().astype(np.float16)
                    del o; store.clear()
            finally:
                for h in hooks:
                    h.remove()
            for l in grp:
                W0 = S.find_down_proj(pm, l).detach().float().cpu()
                row, u, v = self._lp_layer(H[l], Rz[l], cls, split, self.eff_down_proj(sd, l, W0).numpy(), dict(S.EDITS["lp"]), l, self.min_rows)
                results.append(row)
                if u is not None:
                    sols[l] = (u, v)
            for l in grp:          # Fable fix 9: THINK reader response under A (report only, fixed before q5e)
                if l in self.think_layers() and os.path.exists(self.e("think_rank1.npz")):
                    Zt = np.load(self.e("think_rank1.npz")); fitm = split == "fit"
                    ua = S.unit(Rz[l][(cls == 1) & fitm].astype(np.float32).mean(0) - Rz[l][(cls == 0) & fitm].astype(np.float32).mean(0))
                    reader[str(l)] = S.think_reader(H[l], cls, Zt[f"u{l}"], Zt[f"v{l}"], ua)
            del H, Rz
            self.log("lpfit layers", grp, f"{time.time() - t0:.0f}s")
        chosen, ranking = S.rank_layers(results)
        if len(chosen) < S.EDITS["lp"]["n_layers"]:
            raise Pre("fewer than n_layers usable LP layers: " + str(ranking))
        os.makedirs(self.e(), exist_ok=True)
        tens, info = {}, dict(rows=results, ranking=ranking, chosen=chosen, n_rows=dict(fit_loop=int(((cls == 1) & (split == "fit")).sum()),
                         fit_prod=int(((cls == 0) & (split == "fit")).sum()), sel_loop=int(((cls == 1) & (split == "select")).sum()),
                         sel_prod=int(((cls == 0) & (split == "select")).sum())), random={})
        W0s = {l: S.find_down_proj(pm, l).detach().cpu().to(torch.bfloat16) for l in chosen}
        info["layers"] = {}
        for l in chosen:
            u, v = sols[l]; w = S.edit_tensor(W0s[l], u, v); tens[str(l)] = w.contiguous(); info["layers"][str(l)] = S.edit_info(W0s[l], w)
        save_file(tens, self.e("lp.safetensors"))
        R = S.EDITS["random"]
        for s in [R["primary_seed"]] + list(R["chain3_seeds"]):
            rt, ri = {}, {}
            for l in chosen:
                u, v = sols[l]; q = S.random_orthogonal(u, s, l); w = S.edit_tensor(W0s[l], q, v); rt[str(l)] = w.contiguous()
                ei = S.edit_info(W0s[l], w); fr = ei["delta_fro"] / info["layers"][str(l)]["delta_fro"]
                ri[str(l)] = dict(ei, cos_q_u=float(q @ S.unit(u)), fro_ratio=fr, fro_match=abs(fr - 1) <= R["frobenius_match_tol"])
            save_file(rt, self.e(f"rand_lp_s{s}.safetensors")); info["random"][f"rand_lp_s{s}"] = ri
        np.savez(self.e("lp_solutions.npz"), **{f"u{l}": uv[0] for l, uv in sols.items()}, **{f"v{l}": uv[1] for l, uv in sols.items()})
        info["u_check_vs_step0"] = self.u_check(sols)
        info["think_overlap"] = self.think_overlap(sols)
        info["think_reader"] = reader
        info["lp_nonselective"] = {str(l): S.lp_nonselective(next(r for r in results if r["layer"] == l)) for l in chosen}
        info.update(seconds=time.time() - t0, time=time.strftime("%F %T"),
                    note="edit sha256 written here before any q5e generation (chain order: lpfit -> editcheck -> q5e evals)")
        if not all(x["fro_match"] for ri in info["random"].values() for x in ri.values()):
            raise Pre("random LP control not Frobenius-matched within tolerance")
        self.jdump(info, self.e("lp_layers.json")); self.log("lpfit done chosen", chosen, "ranking", ranking[:6])
        return 0

    def _lp_layer(self, h, resid, cls, split, W_eff, P, layer, min_rows):
        """Real mode: r1s1_lib.lp_layer unchanged. Smoke only: rows are replicated so the library's 50-row floor passes, PDHG 400 iters."""
        S, np = self.S, self.np
        if self.real:
            return S.lp_layer(h, resid, cls, split, W_eff, P, layer, device=self.dev)
        fitL, fitP = (cls == 1) & (split == "fit"), (cls == 0) & (split == "fit")
        if fitL.sum() < min_rows or fitP.sum() < min_rows:
            return dict(layer=int(layer), skipped="too few FIT rows"), None, None
        reps = int(np.ceil(50 / max(1, min(fitL.sum(), fitP.sum()))))
        h, resid, cls, split = (np.concatenate([x] * reps) for x in (h, resid, cls, split))
        return S.lp_layer(h, resid, cls, split, W_eff, dict(P, pdhg_iters=400), layer, device=self.dev)

    def u_check(self, sols):
        """cos(u_A(l), u_DEV(l)) with u_DEV the in-sample mean difference over ALL Step 0 DEV rows (r1_step0/cache, if on disk). Report only."""
        np = self.np
        f = os.path.join(self.S.LINE, "r1_step0", "cache", "dev_states.npz"); m = os.path.join(self.S.LINE, "r1_step0", "cache", "dev_meta.json")
        if not (self.real and os.path.exists(f) and os.path.exists(m)):
            return None
        Z = np.load(f); y = np.array([s[2] for s in json.load(open(m))["sel"]]); out = {}
        for li, l in enumerate([6, 9, 12, 15, 19, 21]):
            if l in sols:
                Hd = Z["DEV"][li, : len(y)].astype(np.float32)
                out[str(l)] = float(self.S.unit(Hd[y == 1].mean(0) - Hd[y == 0].mean(0)) @ self.S.unit(sols[l][0]))
        return out

    def think_overlap(self, sols):
        f = self.e("think_rank1.npz")
        if not os.path.exists(f):
            return None
        Z = self.np.load(f)
        return {str(l): float(self.S.unit(Z[f"u{l}"]) @ self.S.unit(sols[l][0])) for l in self.think_layers() if l in sols}

    # ---------------------------------------------------------------- editcheck (GPU)
    def edit_names(self):
        R = self.S.EDITS["random"]; seeds = [R["primary_seed"]] + list(R["chain3_seeds"])
        return ["think", "lp"] + [f"rand_think_s{s}" for s in seeds] + [f"rand_lp_s{s}" for s in seeds]

    def first_batch(self):
        """D3b's first rp generation batch of A_4M (same 25 q5b prompts and composition as d3_lib.generate's first batch)."""
        L, dt = self.L, self.data
        sp3b = self.jload(self.r3b("split.json")); ref = self.jload(self.r3b("eval", "A_4M", "q5_rp.json"))
        enc = [L.prompt_ids(self.tok, str(dt["te_I"][i])) for i in sp3b["q5_d3b_idx"]]
        order = sorted(range(len(enc)), key=lambda k: len(enc[k]))
        first = order[: self.q5_bs]
        return [enc[k] for k in first], [ref["gens"][k]["ids"] for k in first], first

    def cmd_editcheck(self):
        S, torch = self.S, self.torch
        if os.path.exists(self.p("editcheck.json")) and self.jload(self.p("editcheck.json")).get("ok"):
            print("editcheck already done"); return 0
        think = self.jload(self.e("think.json")); self.jload(self.e("lp_layers.json"))
        self.check_adapter("A")
        pm = super().new_model(); self.load_lora(pm, self.adp["A"]); core = pm.base_model.model
        t0 = time.time(); sha0 = S.params_sha(pm); res = dict(edits={})
        ok = True
        for name in self.edit_names():
            tens = self.load_edit(name); ov = S.Overlay(pm); info = ov.apply(tens, cast=not self.real); ov.revert()
            back = S.params_sha(pm) == sha0
            good = info["edited_equal_stored"] and info["rest_unchanged"] and back
            if name == "think":
                eq = {str(l): S.tensor_sha(t) for l, t in tens.items()} == think["checkpoint_sha256"]     # stored file == checkpoint tensors
                info["equals_checkpoint"] = eq; good = good and eq
            res["edits"][name] = dict(info, sha_edited={str(k): v for k, v in info["sha_edited"].items()}, revert_bitwise=back, ok=good)
            ok = ok and good
        enc, ref_ids, pos = self.first_batch()
        rp = self.g["q5_decodings"]["rp"]; cap = self.g["q5_cap"]
        g1 = self.D3.generate(core, self.tok, enc, cap, rp, len(enc), self.dev)
        ov = S.Overlay(pm); ov.apply(self.load_edit("think"), cast=not self.real)
        g2 = self.D3.generate(core, self.tok, enc, cap, rp, len(enc), self.dev)
        ov.revert()
        g3 = self.D3.generate(core, self.tok, enc, cap, rp, len(enc), self.dev)
        same_ref = [a["ids"] == b for a, b in zip(g1, ref_ids)]
        same_rev = [a["ids"] == b["ids"] for a, b in zip(g1, g3)]
        changed = [a["ids"] != b["ids"] for a, b in zip(g1, g2)]
        res.update(params_sha_before=sha0, params_sha_after=S.params_sha(pm), a_path_parity=dict(n=len(enc), n_same=int(sum(same_ref)), env_drift=not all(same_ref),
                   positions=pos, rule="flag only (as D3b envcheck)"), overlay_revert_generation=dict(n_same=int(sum(same_rev)), ok=all(same_rev)),
                   think_changes_outputs=int(sum(changed)), seconds=time.time() - t0)
        ok = ok and all(same_rev) and res["params_sha_after"] == sha0
        res["ok"] = bool(ok)
        self.jdump(res, self.p("editcheck.json"))
        self.log("editcheck", "OK" if ok else "FAILED", "parity", res["a_path_parity"]["n_same"], "/", len(enc), "think changes", res["think_changes_outputs"])
        if not ok:
            raise Pre("editcheck failed (see editcheck.json)")
        return 0

    # ---------------------------------------------------------------- teacher-forced exit hazard (GPU)
    def tf_traces(self):
        S, dt = self.S, self.data
        tr = []; rng = random.Random(0)
        for dec in ("greedy", "rp"):
            g = self.jload(self.p("eval", "A_4M", f"q5_{dec}.json"))
            Lp = [(i, gg) for i, gg in enumerate(g["gens"]) if gg["loop"]]
            if dec == "greedy" and len(Lp) > 60:
                Lp = sorted(rng.sample(Lp, 60), key=lambda x: x[0])
            for i, gg in Lp:
                o, p = S.onset_period(gg["ids"])
                if o is None or not p:
                    continue
                tr.append(dict(dec=dec, prompt_idx=g["prompts_idx"][i], instr=str(dt["te_I"][g["prompts_idx"][i]]), ids=gg["ids"], onset=o, period=p))
        return tr

    def tf_logp(self, core, tr):
        torch, np = self.torch, self.np
        out = []
        for t in tr:
            p = self.L.prompt_ids(self.tok, t["instr"]); ids = p + t["ids"]; x = torch.tensor([ids], device=self.dev)
            with torch.no_grad():
                h = core.model(input_ids=x).last_hidden_state[0]; tgt = x[0, 1:]; res = []
                for s in range(len(p) - 1, len(ids) - 1, 256):
                    e = min(s + 256, len(ids) - 1)
                    res.append(core.lm_head(h[s:e]).float().log_softmax(-1).gather(1, tgt[s:e, None])[:, 0])
            out.append(torch.cat(res).cpu().numpy().astype(np.float32))
        return out

    def cmd_tfexit(self):
        S, np = self.S, self.np
        if os.path.exists(self.p("tfexit_meta.json")):
            print("tfexit already done"); return 0
        self.require_editcheck(); tr = self.tf_traces()
        pm = super().new_model(); core = pm.base_model.model; core.eval(); res = {}; t0 = time.time()
        with pm.disable_adapter():
            res["base"] = self.tf_logp(core, tr)
        for which, arms in (("A", ["A", "AT", "AL", "ART", "ARL"]), ("K10", ["K10", "KT"])):
            self.check_adapter(which); self.load_lora(pm, self.adp[which])
            for arm in arms:
                name = S.ARMS["edit"][arm]
                if arm == "KT" and not os.path.exists(self.p("eval", "KT_4M", "q5_greedy.json")):
                    continue
                ov = S.Overlay(pm) if name else None
                if ov:
                    info = ov.apply(self.load_edit(name), cast=not self.real)
                    if not (info["edited_equal_stored"] and info["rest_unchanged"]):
                        raise Pre("overlay bit-identity failed in tfexit: " + name)
                res[arm] = self.tf_logp(core, tr)
                if ov:
                    ov.revert()
        np.savez(self.p("tfexit_logp.npz"), **{f"{m}_{k}": a for m, L in res.items() for k, a in enumerate(L)})
        self.jdump(dict(models=sorted(res), traces=[{k: v for k, v in t.items() if k not in ("ids", "instr")} | dict(n=len(t["ids"])) for t in tr],
                        seconds=time.time() - t0), self.p("tfexit_meta.json"))
        self.log("tfexit done", len(tr), "traces", sorted(res), f"{time.time() - t0:.0f}s")
        return 0

    # ---------------------------------------------------------------- verdict (CPU)
    def cmd_verdict(self):
        import r1s1_verdict as V
        out = V.verdict(self)
        self.jdump(out, self.p("verdict.json"))
        print("R1S1", {k: out["labels"][k]["label"] for k in out["labels"]}, "| status", out["label_status"])
        return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Pre as e:
        print("precondition:", e, file=sys.stderr); sys.exit(3)
