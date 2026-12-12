"""LOCAL-FT S3 runner: one bounded, resumable unit of work per call (queue_s3.sh holds the locks).
usage: python s3_run.py [--out DIR] [--device cuda|cpu] [--smoke] [--parse-only] CMD ...
  split [--preview]     CPU: fresh q5f (200) + dev (50) prompts, copy set (200 + 40 passages), freshness check against every earlier set
  axis                  GPU: base-owned lock-in axis u_base(l) from the BASE model's own loops on the four earlier base generation sets
                        (states under base), validity AUCs (DEV D1b and A q5b loops, states under base), onset direction u_onset, secondary
                        axis u_devbase (DEV texts, base states) -> axis.npz, axis.json
  eval --arm ARM --part q5greedy|q5rp|copy|q1     GPU: one arm (screen adapter, base, or A_4M + steering vector / R1S1 LP overlay)
  drift                 GPU: per-text mean residuals on base rp q5f texts under base and every screen adapter -> drift.npz, drift.json
  dose                  GPU: S3b dose selection on DEV with dev prompts; delta_A, delta_DEV; steering vectors -> steer.npz, steer.json
  verdict_a | verdict_b CPU: verdict_a.json (S3a label) | verdict_b.json (S3b labels; chain b2 trigger)
The frozen D3b runner (d3b_run.Runner3b <- d3_run.Runner) is SUBCLASSED for the model build (memory cap 0.92, bf16 base, peft LoRA),
adapter loading and json helpers; nothing frozen is modified. --smoke = tiny random model on CPU for plumbing tests only, NEVER a result.
Exit: 0 ok, 1 uncaught exception, 2 usage, 3 precondition (missing input, sha256 mismatch, gate not met for the chain)."""
import os, sys, json, time, glob, argparse, random, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d3b_run

PARTS = ["q5greedy", "q5rp", "copy", "q1"]
Pre = d3b_run.Pre


def arm_names():
    import s3_lib as S
    return ["base"] + S.SCREEN_TAGS + list(S.P3S["arms_b"])


def build_parser():
    ap = argparse.ArgumentParser(prog="s3_run.py")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--parse-only", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split"); s.add_argument("--preview", action="store_true")
    sub.add_parser("axis")
    s = sub.add_parser("eval"); s.add_argument("--arm", choices=arm_names(), required=True); s.add_argument("--part", choices=PARTS, required=True)
    sub.add_parser("drift")
    sub.add_parser("dose")
    sub.add_parser("copypilot")
    sub.add_parser("adccheck")
    sub.add_parser("verdict_a")
    sub.add_parser("verdict_b")
    return ap


def validate(a):
    import s3_lib as S
    if a.cmd == "eval":
        b = S.P3S["arms_b"]
        if a.arm in S.SCREEN_TAGS and a.part not in ("q5greedy", "q5rp"):
            return "screen adapters are decoded on q5f only (q1 is reused read-only)"
        if a.arm == "base" and a.part == "q1":
            return "base q1 is reused read-only (results/d3/eval/base/q1.json)"
        if a.arm in b and a.part not in b[a.arm]["parts"]:
            return f"{a.arm}: part {a.part} not pre-registered for this arm"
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
    R = Runner3S(a)
    return getattr(R, "cmd_" + a.cmd)()


class Runner3S(d3b_run.Runner3b):
    def __init__(self, a):
        import s3_lib as S
        self.S = S
        if a.out is None:
            a.out = S.DEFAULT_OUT
        a.ref = S.D3_OUT
        for k in ("model", "ckpt", "part", "ref3b"):
            if not hasattr(a, k):
                setattr(a, k, None)
        super().__init__(a)
        self.layers = S.AX["profile_layers"] if self.real else [0, 1, 2]
        self.L9 = S.AX["layer"] if self.real else 1
        if not self.real:
            self.g = dict(self.g, q5_cap=16)

    # ---------------------------------------------------------------- helpers
    def line(self, *x):
        return os.path.join(self.S.LINE, *x)

    def check(self, rel, which="reuse_sha256"):
        """sha256 check of a read-only input (relative to the line folder) against prereg_s3.json reuse.<which>."""
        sha = self.S.P3S["reuse"][which].get(rel)
        if self.real and sha is None:
            raise Pre("no frozen sha256 for " + rel)
        self.check_sha(self.line(rel), sha)
        return self.line(rel)

    def screen(self, tag):
        return next(x for x in self.S.SCREEN if x["tag"] == tag)

    def adapter_file(self, tag):
        rel = self.screen(tag)["path"]
        return self.check(rel, "adapter_sha256")

    def load_adapter(self, pm, tag):
        f = self.adapter_file(tag)
        if not self.real:        # smoke: tiny random adapters written by the test (env S3_SMOKE_ADAPTERS), never a result
            f = os.path.join(os.environ["S3_SMOKE_ADAPTERS"], tag + ".pt")
        self.load_lora(pm, f)

    def split(self):
        return self.jload(self.p("split.json"))

    def instr(self, i):
        return str(self.data["te_I"][i])

    def gens_file(self, rel):
        return self.jload(self.check(rel))

    def axis(self):
        f = self.p("axis.npz")
        if not os.path.exists(f):
            raise Pre("axis.npz missing: run axis first")
        return self.np.load(f), self.jload(self.p("axis.json"))

    def forward_means(self, core, items, layers):
        """items: [(prompt ids, generated ids, positions)] -> {layer: (n, d) mean residual over positions} (all-zero rows if no positions)."""
        torch, np = self.torch, self.np
        d = core.config.hidden_size
        M = {l: np.zeros((len(items), d), np.float32) for l in layers}
        for k, (p, ids, pos) in enumerate(items):
            if not pos:
                continue
            x = torch.tensor([p + ids[: max(pos) + 1]], device=self.dev)
            with torch.no_grad():
                hs = core.model(input_ids=x, output_hidden_states=True).hidden_states
            ix = torch.tensor([len(p) + t for t in pos], device=self.dev)
            for l in layers:
                M[l][k] = hs[l + 1][0, ix].float().mean(0).cpu().numpy()
            del hs
        return M

    def forward_rows(self, core, prompts, gens, sel, layers):
        """Step 0 extract_states: hidden states (fp32) at selected (gen index, pos) rows for `layers`."""
        torch, np = self.torch, self.np
        d = core.config.hidden_size; by = {}
        for k, s in enumerate(sel):
            by.setdefault(s[0], []).append((k, s[1]))
        H = {l: np.zeros((len(sel), d), np.float32) for l in layers}
        for gi, lst in by.items():
            p = self.L.prompt_ids(self.tok, prompts[gi]); mx = max(t for _, t in lst)
            x = torch.tensor([p + gens[gi]["ids"][: mx + 1]], device=self.dev)
            with torch.no_grad():
                hs = core.model(input_ids=x, output_hidden_states=True).hidden_states
            rows = [k for k, _ in lst]; pos = torch.tensor([len(p) + t for _, t in lst], device=self.dev)
            for l in layers:
                H[l][rows] = hs[l + 1][0, pos].float().cpu().numpy()
            del hs
        return H

    # ---------------------------------------------------------------- split (CPU)
    def previous_q5(self):
        """D3 q5, q5b, q5c (results/d3, results/d3b split.json, sha-checked) + q5d (prereg_d3c rule, recomputed) + q5e (prereg_r1s1 rule,
        recomputed and asserted against its frozen sha256). Same reconstruction as r1s1_run.build_draws."""
        L, D3, S, dt = self.L, self.D3, self.S, self.data
        import d3c_lib as C, r1s1_lib as R1
        sp3 = self.jload(self.check("results/d3/split.json")); sp3b = self.jload(self.check("results/d3b/split.json"))
        d1 = D3.d1_split()
        sd_user = {D3.norm(L.user_text(dt["tr_I"][r], dt["tr_N"][r])) for r in sp3["sd_pool"]}
        prev3 = list(sp3["q5_d3_idx"]) + list(sp3b["q5_d3b_idx"]) + list(sp3b["q5_d3c_idx"])
        q5d, _ = C.make_q5d(dt["tr_I"], dt["te_I"], dt["te_N"], d1, prev3, sd_user, C.P3C["data"]["n_q5_d3d"], C.P3C["data"]["seed_q5_d3d"])
        if self.real and S.list_sha(q5d) != S.P3S["frozen_draws"]["q5d_sha256_from_d3c"]:
            raise Pre("recomputed q5d differs from prereg_d3c's frozen sha256")
        d = R1.P1S["data"]
        q5e, _ = R1.make_q5e(dt["tr_I"], dt["te_I"], dt["te_N"], d1, prev3 + list(q5d), sd_user, d["n_q5e"], d["seed_q5e"])
        if self.real and S.list_sha(q5e) != S.P3S["frozen_draws"]["q5e_sha256_from_r1s1"]:
            raise Pre("recomputed q5e differs from prereg_r1s1's frozen sha256")
        return dict(d1=d1, sp3=sp3, prev=prev3 + list(q5d) + list(q5e), sd_user=sd_user, q5d=q5d, q5e=q5e)

    def build_draws(self):
        S, dt, D3 = self.S, self.data, self.D3
        pv = self.previous_q5(); dd = S.P3S["data"]
        n_t, n_d = (dd["n_q5f"], dd["n_dev"]) if self.real else (6, 4)
        q5f, dev, nc = S.make_q5f(dt["tr_I"], dt["te_I"], dt["te_N"], pv["d1"], pv["prev"], pv["sd_user"], n_t, n_d, dd["seed_q5f"])
        prev_scan = S.scan_previous_sets()
        prev_rows = set(pv["d1"]["q1_test_idx"]) | set(pv["d1"]["q5_test_idx"]) | set(pv["prev"]) | set(q5f) | set(dev)
        for v in prev_scan.values():
            prev_rows |= set(v)
        cp = S.P3S["copy"]
        trt = {D3.norm(x) for x in dt["tr_I"]} | {D3.norm(x) for x in dt["tr_O"]} | {D3.norm(x) for x in dt["te_I"]}
        blob = "\n".join(D3.norm(x) for x in dt["tr_O"])
        nt, nd, npl = (cp["n_test"], cp["n_dev"], cp["n_pilot"]) if self.real else (4, 3, 3)
        cands = {w["name"]: S.copy_candidates(dt["te_I"], dt["te_O"], prev_rows, trt, w["min_chars"], w["max_chars"], cp["min_thai"]) for w in cp["windows"]}
        common = sorted(set.intersection(*[set(c) for c in cands.values()]))
        pilot = sorted(random.Random(cp["pilot_seed"]).sample(common, npl))
        wins = {}
        for w in cp["windows"]:
            c = [i for i in cands[w["name"]] if i not in set(pilot)]
            t_, d_ = S.make_copy_set(c, nt, nd, cp["seed"], lambda i, w=w: S.passage_of(dt["te_O"][i], w["min_chars"], w["max_chars"]), blob)
            wins[w["name"]] = dict(test=t_, dev=d_)
        wides = cp["windows"][-1]
        ct, cd = wins[wides["name"]]["test"], wins[wides["name"]]["dev"]
        prev_all = dict(prev_scan); prev_all["recomputed:q5d"] = sorted(pv["q5d"]); prev_all["recomputed:q5e"] = sorted(pv["q5e"])
        prev_all["d1:q1_test_idx"] = sorted(pv["d1"]["q1_test_idx"]); prev_all["d1:q5_test_idx"] = sorted(pv["d1"]["q5_test_idx"])
        fc = S.fresh_check(dict(q5f=q5f, dev=dev), dt["te_I"], prev_all)
        cprev = set().union(*prev_all.values()) | set(q5f) | set(dev)
        dj, tx, sub = True, True, True
        for w in cp["windows"]:
            t_, d_ = wins[w["name"]]["test"], wins[w["name"]]["dev"]
            dj = dj and not ((set(t_) | set(d_) | set(pilot)) & cprev) and not (set(t_) & set(d_)) and not ((set(t_) | set(d_)) & set(pilot))
            ps = [S.passage_of(dt["te_O"][i], w["min_chars"], w["max_chars"]) for i in set(t_) | set(d_) | set(pilot)]
            tx = tx and not (set(ps) & trt)
            pt = [S.passage_of(dt["te_O"][i], w["min_chars"], w["max_chars"]) for i in set(t_) | set(d_)]
            sub = sub and not any(q in blob for q in pt)
        fc["copy_rows_disjoint"] = bool(dj); fc["copy_text_not_in_train_or_instructions"] = bool(tx)
        fc["copy_test_dev_not_substring_of_train_outputs"] = bool(sub)
        fc["ok"] = bool(fc["ok"] and dj and tx)
        copy = dict(pilot=pilot, windows=wins)
        return dict(q5f=q5f, dev=dev, nc=nc, copy=copy, copy_test=ct, copy_dev=cd, n_copy_cand={k: len(v) for k, v in cands.items()},
                    fresh=fc, d1=pv["d1"], sp3=pv["sp3"])

    def cmd_split(self):
        S, dt = self.S, self.data
        if not self.a.preview and os.path.exists(self.p("split.json")):
            print("split already done"); return 0
        dr = self.build_draws()
        if not dr["fresh"]["ok"]:
            self.jdump(dr["fresh"], self.p("fresh_check_FAILED.json")); raise Pre("freshness check failed")
        import hashlib
        sha = dict(q5f=S.list_sha(dr["q5f"]), dev=S.list_sha(dr["dev"]),
                   copy_draws=hashlib.sha256(json.dumps(dr["copy"], sort_keys=True).encode()).hexdigest())
        if self.a.preview:
            import collections
            from ft_lib import load_wangchan
            te = load_wangchan()[1]
            mix = collections.Counter(str(te.iloc[i].Task_type) for i in dr["q5f"])
            c = self.B.char3_max_cos([dt["te_I"][i] for i in dr["q5f"]], list(dt["tr_I"]))
            lens = {w["name"]: [len(S.passage_of(dt["te_O"][i], w["min_chars"], w["max_chars"])) for i in dr["copy"]["windows"][w["name"]]["test"]]
                    for w in S.P3S["copy"]["windows"]}
            out = dict(label="PREVIEW (THRESHOLD-LOCK input; no model output exists on q5f, dev or the copy set)", sha256=sha,
                       n_candidates_q5=dr["nc"], n_candidates_copy=dr["n_copy_cand"], task_mix_q5f=dict(mix.most_common()),
                       near_dup_char3_cos_vs_train=dict(median=float(self.np.median(c)), p90=float(self.np.percentile(c, 90)),
                                                        n_ge_0_9=int((c >= 0.9).sum()), n_ge_0_8=int((c >= 0.8).sum())),
                       copy_passage_chars={k: dict(median=float(self.np.median(v)), min=int(min(v)), max=int(max(v))) for k, v in lens.items()},
                       fresh_check={k: v for k, v in dr["fresh"].items()}, time=time.strftime("%F %T"))
            f = self.line("s3", "preview_split.json") if self.real else self.p("preview_split.json")
            self.jdump(out, f); print(json.dumps(out)[:900]); return 0
        if self.real:
            fz = S.P3S["frozen_draws"]
            for k in sha:
                if not fz.get(k + "_sha256"):
                    raise Pre("frozen_draws not set (DRAFT)")
                if sha[k] != fz[k + "_sha256"]:
                    raise Pre(f"{k} draw differs from the frozen sha256")
        self.jdump(dict(q1_test_idx=dr["sp3"]["q1_test_idx"], q5f_idx=dr["q5f"], dev_idx=dr["dev"], copy=dr["copy"],
                        sha256=sha, n_candidates=dr["nc"]), self.p("split.json"))
        self.jdump(dr["fresh"], self.p("fresh_check.json"))
        self.log("split done q5f", len(dr["q5f"]), "dev", len(dr["dev"]), "copy pilot", len(dr["copy"]["pilot"]), "fresh ok")
        return 0

    # ---------------------------------------------------------------- axis (GPU)
    def axis_sources(self):
        """[(name, prompts, gens)] for the base's own generations on the four earlier prompt sets (greedy and rp)."""
        S, dt = self.S, self.data
        out = []
        d1 = self.D3.d1_split()["q5_test_idx"]
        for name, rel, idx in S.AX["base_sources"]:
            g = self.gens_file(rel)
            pidx = g.get("prompts_idx") or (d1 if idx == "d1_q5" else None)
            if pidx is None or len(pidx) != len(g["gens"]):
                raise Pre("prompt indices unknown for " + rel)
            gens = g["gens"]
            if not self.real:
                gens, pidx = self.smoke_subset(gens, pidx)
            out.append((name, [self.instr(i) for i in pidx], gens))
        return out

    def smoke_subset(self, gens, pidx):
        """Smoke only: up to 3 looping + 3 non-looping EOS generations, ids cut to 300 tokens (keeps both token classes)."""
        k = [i for i, g in enumerate(gens) if g["loop"]][:3] + [i for i, g in enumerate(gens) if not g["loop"] and not g["hit_limit"]][:3]
        return [dict(gens[i], ids=gens[i]["ids"][:300]) for i in k], [pidx[i] for i in k]

    def rows_for(self, gens, seed):
        sel, _ = self.S.R.class_positions(gens, random.Random(seed))
        return sel

    def cmd_axis(self):
        S, np = self.S, self.np
        if os.path.exists(self.p("axis.json")):
            print("axis already done"); return 0
        pm = self.new_model(); core = pm.base_model.model; core.eval(); t0 = time.time()
        Xs, ys, grp = {l: [] for l in self.layers}, [], []
        with pm.disable_adapter():
            for name, prompts, gens in self.axis_sources():
                sel = self.rows_for(gens, 0)
                if not sel:
                    continue
                H = self.forward_rows(core, prompts, gens, sel, self.layers)
                for l in self.layers:
                    Xs[l].append(H[l])
                ys += [c for _, _, c in sel]; grp += [name.split("_")[0]] * len(sel)
            y = np.array(ys); grp = np.array(grp)
            X = {l: np.concatenate(Xs[l]) for l in self.layers}
            U = {l: S.mean_diff(X[l], y) for l in self.layers}; sep = {l: S.separation(X[l], y, U[l]) for l in self.layers}
            fit = np.isin(grp, S.AX["heldout_fit_groups"])
            held, half = {}, {}
            for l in self.layers:
                okf = (fit & (y == 1)).any() and (fit & (y == 0)).any(); okt = (~fit & (y == 1)).any() and (~fit & (y == 0)).any()
                uf = S.mean_diff(X[l][fit], y[fit]) if okf else None
                held[str(l)] = S.auc(y[~fit], X[l][~fit] @ uf) if (uf is not None and okt) else None
                half[str(l)] = float(uf @ S.mean_diff(X[l][~fit], y[~fit])) if (okf and okt) else None
            u_pc = S.top_pc_orthogonal(X[self.L9][y == 0], U[self.L9])
            # transfer validity: SFT loops (DEV D1b, A q5b), states under BASE
            val = {}; dev_items = None
            for vname, rels, pidx_key in S.AX["validity_sources"]:
                gens, prompts = [], []
                for rel in rels:
                    g = self.gens_file(rel); pidx = g.get("prompts_idx") or self.D3.d1_split()["q5_test_idx"]
                    gg, pp = (g["gens"], pidx) if self.real else self.smoke_subset(g["gens"], pidx)
                    gens += gg; prompts += [self.instr(i) for i in pp]
                sel = self.rows_for(gens, 0)
                H = self.forward_rows(core, prompts, gens, sel, self.layers)
                yv = np.array([c for _, _, c in sel])
                val[vname] = {str(l): S.auc(yv, H[l] @ U[l]) for l in self.layers}
                if vname == "DEV_D1b":
                    dev_items = (prompts, gens, sel, H, yv)
            prompts, gens, sel, H, yv = dev_items
            on, n_on_loops = S.onset_window_positions(gens)
            Ho = self.forward_rows(core, prompts, gens, [(gi, t, 2) for gi, t in on], [self.L9])[self.L9]
            Hp = H[self.L9][yv == 0]
            u_on = S.unit(Ho.mean(0) - Hp.mean(0)) if len(Ho) and len(Hp) else S.unit(np.ones(core.config.hidden_size))
            u_db = {l: S.mean_diff(H[l], yv) for l in self.layers}
        l9 = str(self.L9); thr = S.AX["validity_min_auc"]
        valid = all(val[v][l9] is not None and val[v][l9] >= thr for v in val)
        np.savez(self.p("axis.npz"), **{f"u{l}": U[l] for l in self.layers}, **{f"udb{l}": u_db[l] for l in self.layers}, u_onset=u_on, u_pc=u_pc)
        info = dict(n_rows=int(len(y)), n_loop=int((y == 1).sum()), n_onset_tokens=int(len(Ho)), n_onset_loops=int(n_on_loops),
                    split_half_cos_by_set=half, cos_u_pc_u_base=float(u_pc @ U[self.L9]), separation={str(l): sep[l] for l in self.layers},
                    heldout_auc_by_set=held, validity_auc=val, axis_valid=bool(valid), validity_rule=f"AUC(u_base(l={self.L9})) >= {thr} on every validity source",
                    cos_u_onset_u_base=float(u_on @ U[self.L9]), cos_u_devbase_u_base={str(l): float(u_db[l] @ U[l]) for l in self.layers},
                    seconds=time.time() - t0, time=time.strftime("%F %T"))
        self.jdump(info, self.p("axis.json")); self.log("axis done valid", valid, "n_loop", info["n_loop"], f"{info['seconds']:.0f}s")
        return 0

    # ---------------------------------------------------------------- eval (GPU)
    def steer_vec(self, arm):
        f = self.p("steer.npz")
        if not os.path.exists(f):
            raise Pre("steer.npz missing: run dose first")
        Z = self.np.load(f)
        if arm not in Z.files:
            raise Pre(f"no steering vector for {arm} (dose step chose none admissible?)")
        return Z[arm]

    def build_arm(self, arm):
        """-> (pm, core, ctx, cleanup). base: adapter disabled. screen tag: that adapter. arms_b: A_4M + steering hook / LP overlay."""
        S = self.S
        pm = self.new_model(); core = pm.base_model.model; core.eval(); ctx = contextlib.nullcontext(); undo = []
        if arm == "base":
            ctx = pm.disable_adapter()
        elif arm in S.SCREEN_TAGS:
            self.load_adapter(pm, arm)
        else:
            spec = S.P3S["arms_b"][arm]
            self.load_adapter(pm, spec["adapter"])
            if spec.get("steer"):
                st = S.Steer(core, self.L9, self.steer_vec(spec["steer"])); undo.append(st.remove)
            if spec.get("overlay") == "r1s1_lp":
                undo.append(self.apply_r1s1_lp(pm))
        return pm, core, ctx, undo

    def apply_r1s1_lp(self, pm):
        """Optional reference arm AL: R1S1's LP edit tensors (results/r1s1/edits/lp.safetensors, read-only, sha256-checked) as an overlay on
        A's frozen bf16 down_proj weights (r1s1_lib.Overlay, bit-identity asserted against R1S1's editcheck.json)."""
        import r1s1_lib as R1
        from safetensors.torch import load_file
        if not self.real:
            raise Pre("AL is not available in smoke mode")
        f = self.check("results/r1s1/edits/lp.safetensors"); ec = self.jload(self.check("results/r1s1/editcheck.json"))
        tens = {int(k): v for k, v in load_file(f).items()}
        ov = R1.Overlay(pm); info = ov.apply(tens, cast=False)
        if not (info["edited_equal_stored"] and info["rest_unchanged"]) or {str(k): v for k, v in info["sha_edited"].items()} != ec["edits"]["lp"]["sha_edited"]:
            raise Pre("R1S1 LP overlay bit-identity failed")
        return ov.revert

    def cmd_eval(self):
        S, L, D3, dt = self.S, self.L, self.D3, self.data
        a = self.a; ed = self.p("eval", a.arm); f = os.path.join(ed, a.part + ".json")
        if os.path.exists(f):
            print("eval already done", a.arm, a.part); return 0
        sp = self.split(); t0 = time.time()
        pm, core, ctx, undo = self.build_arm(a.arm)
        try:
            with ctx:
                if a.part in ("q5greedy", "q5rp"):
                    rp = self.g["q5_decodings"]["rp" if a.part == "q5rp" else "greedy"]
                    enc = [L.prompt_ids(self.tok, self.instr(i)) for i in sp["q5f_idx"]]
                    gens = D3.generate(core, self.tok, enc, self.g["q5_cap"], rp, self.q5_bs, self.dev)
                    r = dict(max_new=self.g["q5_cap"], rep_penalty=rp, prompts_idx=sp["q5f_idx"], gens=gens, summary=D3.summarize(gens))
                elif a.part == "copy":
                    r = self.copy_eval(core, self.copy_rows("test"))
                else:
                    q1 = sp["q1_test_idx"][: self.n_q1_use] if self.n_q1_use else sp["q1_test_idx"]
                    r = L.eval_nll(core, self.tok, [(dt["te_I"][i], dt["te_N"][i], dt["te_O"][i]) for i in q1], self.dev, self.d["eval_maxlen"])
                    r["q1"] = L.q1_scalar(r)
        finally:
            for u in undo:
                u()
        r["_seconds"] = time.time() - t0; r["arm"] = a.arm
        self.jdump(r, f); self.log("eval", a.arm, a.part, f"{r['_seconds']:.0f}s")
        return 0

    def copy_window(self):
        cw = self.jmaybe(self.p("copy_window.json"))
        if not cw:
            raise Pre("copy_window.json missing: run copypilot first")
        return cw["window"]

    def copy_rows(self, part):
        """part 'test' / 'dev': the copy rows of the window chosen by copypilot."""
        return self.split()["copy"]["windows"][self.copy_window()][part]

    def copy_eval(self, core, rows, win=None):
        S, dt = self.S, self.data
        w = S.window(win or self.copy_window()); cp = S.P3S["copy"]
        passages = [S.passage_of(dt["te_O"][i], w["min_chars"], w["max_chars"]) for i in rows]
        enc = [self.L.prompt_ids(self.tok, S.copy_prompt(p)) for p in passages]
        gens = self.D3.generate(core, self.tok, enc, cp["cap"] if self.real else 16, 1.0, self.q5_bs, self.dev)
        sc = [S.copy_score(g["text"], p) for g, p in zip(gens, passages)]
        return dict(rows=rows, window=w["name"], gens=gens, scores=sc, ok_rate=float(self.np.mean([s["ok"] for s in sc])),
                    exact_rate=float(self.np.mean([s["exact"] for s in sc])), mean_sim=float(self.np.mean([s["sim"] for s in sc])))

    def cmd_copypilot(self):
        """Fable must-fix 7c, run as a frozen rule (no GPU before the freeze): the BASE copies the pilot passages (disjoint from every copy
        draw) cut to each pre-declared window; copy.choose rule picks the window; copy evals and the dose step then use its draws."""
        S = self.S
        if os.path.exists(self.p("copy_window.json")):
            print("copypilot already done"); return 0
        va = self.jmaybe(self.p("verdict_a.json"))
        if not va or va.get("label") != "PASS-PREDICTOR":
            raise Pre("S3b needs verdict_a label PASS-PREDICTOR")
        pilot = self.split()["copy"]["pilot"]; t0 = time.time()
        pm = self.new_model(); core = pm.base_model.model; core.eval(); res = {}
        with pm.disable_adapter():
            for w in S.P3S["copy"]["windows"]:
                res[w["name"]] = self.copy_eval(core, pilot, w["name"])
        rates = {k: v["ok_rate"] for k, v in res.items()}
        win, why = S.choose_copy_window(rates)
        self.jdump(dict(pilot={k: dict(ok_rate=v["ok_rate"], exact_rate=v["exact_rate"], mean_sim=v["mean_sim"]) for k, v in res.items()},
                        window=win, rule_branch=why, seconds=time.time() - t0, time=time.strftime("%F %T")), self.p("copy_window.json"))
        self.jdump(res, self.p("copypilot", "pilot_gens.json"))
        self.log("copypilot window", win, why, rates); return 0

    # ---------------------------------------------------------------- drift (GPU)
    def base_rp_items(self, gens_json):
        sp = self.split()
        assert gens_json["prompts_idx"] == sp["q5f_idx"] or not self.real
        items = []
        for i, g in zip(gens_json["prompts_idx"], gens_json["gens"]):
            items.append((self.L.prompt_ids(self.tok, self.instr(i)), g["ids"], self.S.productive_positions(g)))
        return items

    def cmd_drift(self):
        S, np = self.S, self.np
        if os.path.exists(self.p("drift.json")):
            print("drift already done"); return 0
        Z, ax = self.axis()
        g = self.jload(self.p("eval", "base", "q5rp.json")); items = self.base_rp_items(g)
        pm = self.new_model(); core = pm.base_model.model; core.eval(); t0 = time.time(); M = {}
        with pm.disable_adapter():
            M["base"] = self.forward_means(core, items, self.layers)
        for tag in S.SCREEN_TAGS:
            self.load_adapter(pm, tag); M[tag] = self.forward_means(core, items, self.layers)
        np.savez(self.p("drift.npz"), **{f"{t}|{l}": M[t][l] for t in M for l in self.layers})
        out = dict(adapters={}, layers=self.layers, primary_layer=self.L9, n_texts=len(items), seconds=time.time() - t0)
        for tag in S.SCREEN_TAGS:
            out["adapters"][tag] = {str(l): dict(axis=S.drift_stats(M[tag][l], M["base"][l], Z[f"u{l}"], ax["separation"][str(l)]),
                                                 devbase=S.drift_stats(M[tag][l], M["base"][l], Z[f"udb{l}"], 1.0)) for l in self.layers}
        self.jdump(out, self.p("drift.json")); self.log("drift done", len(S.SCREEN_TAGS), "adapters", f"{out['seconds']:.0f}s")
        return 0

    # ---------------------------------------------------------------- dose (GPU, S3b chain b1)
    def cmd_dose(self):
        """Fable must-fix 2: the dose is in ABSOLUTE units, v_c = -c sep(9) u_base, the same vector on DEV (dev prompts, dev copy passages)
        and on A. ADC stays at exactly -delta_A u_base with delta_A from the S3a drift on q5f (should-fix 2; the dev-text value is
        reported); ADC is not run if delta_A's text-bootstrap CI lo <= 0 (NO-DRIFT). AFC = the full mean-shift cancel at layer 9 (q5f
        base texts, must-fix 4). Vectors are written before any steered q5f output."""
        S, np, L, D3, dt = self.S, self.np, self.L, self.D3, self.data
        if os.path.exists(self.p("steer.json")):
            print("dose already done"); return 0
        va = self.jmaybe(self.p("verdict_a.json"))
        if not va or va.get("label") != "PASS-PREDICTOR":
            raise Pre("S3b needs verdict_a label PASS-PREDICTOR")
        Z, ax = self.axis(); u = Z[f"u{self.L9}"]; sp = self.split(); t0 = time.time(); l9 = str(self.L9)
        dr = self.jload(self.p("drift.json")); DZ = np.load(self.p("drift.npz"))
        D = S.ST["dose"]; dev_tag, a_tag = S.ST["dev_adapter"], S.ST["a_adapter"]
        sepv = ax["separation"][l9]
        dA = dr["adapters"][a_tag][l9]["axis"]; delta_A = dA["raw"]; ci_raw_lo = dA["ci_norm"][0] * sepv
        adc_run = bool(delta_A > 0 and ci_raw_lo > 0)
        Mb, MA = DZ[f"base|{self.L9}"], DZ[f"{a_tag}|{self.L9}"]; ok = np.abs(Mb).sum(1) > 0
        mean_shift = (MA[ok].astype(np.float64) - Mb[ok].astype(np.float64)).mean(0)
        enc = [L.prompt_ids(self.tok, self.instr(i)) for i in sp["dev_idx"]]; crow = self.copy_rows("dev")
        cap = self.g["q5_cap"]; gr, rp = self.g["q5_decodings"]["greedy"], self.g["q5_decodings"]["rp"]
        q1 = sp["q1_test_idx"][: self.n_q1_use] if self.n_q1_use else sp["q1_test_idx"]
        q1rows = [(dt["te_I"][i], dt["te_N"][i], dt["te_O"][i]) for i in q1]
        q1v = lambda core: L.q1_scalar(L.eval_nll(core, self.tok, q1rows, self.dev, self.d["eval_maxlen"]))
        pm = self.new_model(); core = pm.base_model.model; core.eval(); out = dict(rows={})
        gen = lambda r: D3.generate(core, self.tok, enc, cap, r, self.q5_bs, self.dev)
        with pm.disable_adapter():
            base_rp, base_gr = gen(rp), gen(gr); base_copy = self.copy_eval(core, crow); base_q1 = q1v(core)
            items = [(e, g["ids"], S.productive_positions(g)) for e, g in zip(enc, base_rp)]
            Mbd = self.forward_means(core, items, [self.L9])[self.L9]
        delta_dev = {}
        for tag in (dev_tag, a_tag):
            self.load_adapter(pm, tag)
            delta_dev[tag] = S.drift_stats(self.forward_means(core, items, [self.L9])[self.L9], Mbd, u, sepv)
        self.load_adapter(pm, dev_tag)
        dev_gr = gen(gr); dev_copy = self.copy_eval(core, crow); dev_gain = base_q1 - q1v(core)
        for c in D["grid"]:
            st = S.Steer(core, self.L9, -c * sepv * u)
            try:
                g_c = gen(gr); c_c = self.copy_eval(core, crow); q_c = q1v(core)
            finally:
                st.remove()
            gd = S.guards(dev_gr, g_c); fr = S.fraction(dev_gr, g_c, base_gr)
            out["rows"][str(c)] = dict(f=fr["point"], f_ci=[fr["lo"], fr["hi"]], loops=int(S.flags(g_c).sum()), copy_ok=c_c["ok_rate"],
                                       copy_drop=100 * (dev_copy["ok_rate"] - c_c["ok_rate"]), short=gd["short"], ramble=gd["ramble"],
                                       short_rise=gd["short_rise"], retained=S.retained(base_q1 - q_c, dev_gain))
        rows = {float(k): v for k, v in out["rows"].items()}
        c_star, why = S.choose_dose(rows, [float(x) for x in D["grid"]])
        vec = S.steer_vectors(u, Z["u_onset"], Z["u_pc"], delta_A, mean_shift, c_star, sepv, self.L9, S.ST["random_seeds"], adc_run)
        np.savez(self.p("steer.npz"), **vec)
        out.update(c_star=c_star, c_rule_branch=why, adc_run=adc_run, adc_reason=None if adc_run else "NO-DRIFT (delta_A CI lo <= 0)",
                   delta_A_q5f=dA, delta_dev_texts=delta_dev, c_star_over_delta_A=(c_star * sepv / delta_A) if (c_star and delta_A) else None,
                   mean_shift_norm=float(np.linalg.norm(mean_shift)), axis_share_of_mean_shift=float(abs(mean_shift @ u) / (np.linalg.norm(mean_shift) + 1e-30)),
                   base_dev=dict(loops_greedy=int(S.flags(base_gr).sum()), loops_rp=int(S.flags(base_rp).sum()), copy_ok=base_copy["ok_rate"], q1=base_q1),
                   dev_unsteered=dict(loops=int(S.flags(dev_gr).sum()), copy_ok=dev_copy["ok_rate"], gain=dev_gain),
                   norms={k: float(np.linalg.norm(v)) for k, v in vec.items()}, separation_l9=sepv, seconds=time.time() - t0, time=time.strftime("%F %T"),
                   note="dev prompts and dev copy passages only; vectors written before any steered q5f generation")
        self.jdump(dict(base_rp=base_rp, base_greedy=base_gr, dev_greedy=dev_gr), self.p("dose", "dev_gens.json"))
        self.jdump(out, self.p("steer.json")); self.log("dose done c*", c_star, why, "adc_run", adc_run, f"{out['seconds']:.0f}s")
        return 0

    # ---------------------------------------------------------------- realised-cancellation check (GPU, teacher forcing; must-fix 3)
    def capture_means(self, core, items, layers):
        """Per-item mean of each layer's OUTPUT captured by forward hooks registered AFTER any Steer hook (so they see the steered output)."""
        torch, np = self.torch, self.np
        d = core.config.hidden_size; M = {l: np.zeros((len(items), d), np.float32) for l in layers}; cur = {}
        hs = [self.S.find_layer(core, l).register_forward_hook(lambda m, i, o, l=l: cur.__setitem__(l, (o[0] if isinstance(o, tuple) else o).detach()))
              for l in layers]
        try:
            for k, (p, ids, pos) in enumerate(items):
                if not pos:
                    continue
                x = torch.tensor([p + ids[: max(pos) + 1]], device=self.dev)
                with torch.no_grad():
                    core.model(input_ids=x)
                ix = torch.tensor([len(p) + t for t in pos], device=self.dev)
                for l in layers:
                    M[l][k] = cur[l][0, ix].float().mean(0).cpu().numpy()
        finally:
            for h in hs:
                h.remove()
        return M

    def cmd_adccheck(self):
        S, np = self.S, self.np
        if os.path.exists(self.p("adccheck.json")):
            print("adccheck already done"); return 0
        st = self.jload(self.p("steer.json"))
        if not st.get("adc_run"):
            self.jdump(dict(skipped=st.get("adc_reason")), self.p("adccheck.json")); return 0
        Z, ax = self.axis(); u = Z[f"u{self.L9}"]; a_tag = S.ST["a_adapter"]; t0 = time.time()
        Ls = sorted(set([self.L9] + [l for l in S.AX["check_layers"] if l < 24]) if self.real else {self.L9, self.L9 + 1})
        Ls = [l for l in Ls if l in self.layers] or [self.L9]
        base_items = self.base_rp_items(self.jload(self.p("eval", "base", "q5rp.json")))
        ga = self.jload(self.p("eval", a_tag, "q5greedy.json"))
        own_items = [(self.L.prompt_ids(self.tok, self.instr(i)), g["ids"], S.productive_positions(g)) for i, g in zip(ga["prompts_idx"], ga["gens"])]
        pm = self.new_model(); core = pm.base_model.model; core.eval(); res = {}
        with pm.disable_adapter():
            res["base_on_base"] = self.capture_means(core, base_items, Ls); res["base_on_own"] = self.capture_means(core, own_items, Ls)
        self.load_adapter(pm, a_tag)
        res["A_on_base"] = self.capture_means(core, base_items, Ls); res["A_on_own"] = self.capture_means(core, own_items, Ls)
        hs_ok = None
        x = self.torch.tensor([base_items[0][0] + base_items[0][1][:64]], device=self.dev)
        with self.torch.no_grad():
            h0 = core.model(input_ids=x, output_hidden_states=True).hidden_states
        stg = S.Steer(core, self.L9, self.steer_vec("ADC"))
        try:
            res["ADC_on_base"] = self.capture_means(core, base_items, Ls); res["ADC_on_own"] = self.capture_means(core, own_items, Ls)
            cap = {}
            hk = S.find_layer(core, self.L9).register_forward_hook(lambda m, i, o: cap.__setitem__("o", (o[0] if isinstance(o, tuple) else o).detach()))
            with self.torch.no_grad():
                h1 = core.model(input_ids=x, output_hidden_states=True).hidden_states
            hk.remove()
            v = self.torch.as_tensor(self.steer_vec("ADC"), dtype=self.torch.float32, device=self.dev)
            moved = float(((cap["o"][0].float() - h0[self.L9 + 1][0].float()) @ v / (v @ v)).mean())
            hs_ok = dict(input_of_layer_unchanged=bool(self.torch.equal(h0[self.L9][0], h1[self.L9][0])), output_moved_by_v_fraction=moved)
        finally:
            stg.remove()
        out = dict(layers=Ls, hidden_state_check=hs_ok, seconds=None)
        for src in ("base", "own"):
            out[src] = {}
            for l in Ls:
                ul = Z[f"u{l}"]
                dA = S.drift_stats(res[f"A_on_{src}"][l], res[f"base_on_{src}"][l], ul, ax["separation"][str(l)], B=200)
                dC = S.drift_stats(res[f"ADC_on_{src}"][l], res[f"base_on_{src}"][l], ul, ax["separation"][str(l)], B=200)
                out[src][str(l)] = dict(drift_A=dA["raw"], drift_ADC=dC["raw"], remaining_share=(dC["raw"] / dA["raw"]) if dA["raw"] else None)
        d9 = out["base"][str(self.L9)]
        realised = (d9["drift_A"] - d9["drift_ADC"]) / st["delta_A_q5f"]["raw"] if st["delta_A_q5f"]["raw"] else None
        lo, hi = S.RB["cancel_window"]
        out.update(realised_cancellation_l9=realised, cancel_ok=bool(realised is not None and lo <= realised <= hi and hs_ok and hs_ok["input_of_layer_unchanged"]),
                   seconds=time.time() - t0, time=time.strftime("%F %T"))
        self.jdump(out, self.p("adccheck.json")); self.log("adccheck realised", realised, "ok", out["cancel_ok"]); return 0

    # ---------------------------------------------------------------- verdicts (CPU)
    def cmd_verdict_a(self):
        import s3_verdict as V
        out = V.verdict_a(self); self.jdump(out, self.p("verdict_a.json")); print("S3a", out["label"]); return 0

    def cmd_verdict_b(self):
        import s3_verdict as V
        out = V.verdict_b(self); self.jdump(out, self.p("verdict_b.json"))
        print("S3b", {k: v["label"] for k, v in out["labels"].items()}, "| b2 required", out["chain_b2_required"]); return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Pre as e:
        print("precondition:", e, file=sys.stderr); sys.exit(3)
