"""LOCAL-FT D3b runner: one bounded, resumable unit of work per call (the driver queue_d3b.sh holds the locks).
usage: python d3b_run.py [--out DIR] [--ref D3DIR] [--device cuda|cpu] [--smoke] [--parse-only] CMD ...
  split3b                                  CPU: fresh q5b + q5c prompts (sha256-frozen) + 30 blind positions, disjointness asserts
  memprobe                                 GPU: peak memory of the KL step on the 8 largest plan_A micro-batches, chunk 256 then 128
                                           (exit 5 if neither passes); memprobe.json chosen_chunk is what training uses
  train --arm K10|K05 --until 1M|2M|4M     GPU: D3 Arm A recipe + lambda KL(p_base||p_theta) on plan_A (resume from state.pt);
                                           exit 6 on a training OOM at chunk 256 (one pre-authorised resume at chunk 128)
  eval --model base|A|K10|K05 [--ckpt 1M|2M|4M] --part q5rp|q5greedy|q5c|gates|q1|klbase|klgen|envcheck     GPU
  verdict                                  CPU: verdict.json (labels, tiers, factor zones, kill lines, human-gate eligibility, deliverable)
  ship                                     GPU: inherited d3_run cmd_ship (only on deliverable PASS)
The frozen D3 runner (d3_run.Runner) is SUBCLASSED, not modified: q5/q1/gates evals run through its cmd_eval unchanged, so the eval
code is identical to D3. D3 references are read-only under --ref (default results/d3): split.json, plan_A.json, the Arm A 4M adapter,
base and A_4M q1/gates files (sha256-checked against prereg_d3b.json reuse in real mode). Base and A_4M q1/gates are never re-run.
--smoke = tiny random model on CPU for plumbing tests only (needs --ref = a d3_run --smoke results dir), NEVER a result.
Exit: 0 ok, 1 uncaught exception, 2 usage, 3 precondition (missing input or sha256 mismatch), 4 ship export check failed, 5 memprobe,
6 training OOM at chunk 256 (marker written; the driver re-runs the step once, which resumes at chunk 128)."""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d3_run

CKPTS = ["1M", "2M", "4M"]
PARTS = ["q5rp", "q5greedy", "q5c", "gates", "q1", "klbase", "klgen", "envcheck"]
KL_ARMS = ("K10", "K05")
ACC = ["belebele_th", "xcopa_th", "xnli_th", "belebele_en", "mmlu_1000"]
REF_EVAL_FILES = [f"{t}/{n}.json" for t in ("base", "A_4M") for n in ["q1", "alpaca"] + ACC]


def build_parser():
    ap = argparse.ArgumentParser(prog="d3b_run.py")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ref", default=None, help="D3 results dir with the read-only references (default results/d3)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--parse-only", action="store_true", help="validate the command line and exit 0 (CLI tests)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("split3b")
    sub.add_parser("memprobe")
    s = sub.add_parser("train"); s.add_argument("--arm", choices=KL_ARMS, required=True); s.add_argument("--until", choices=CKPTS, required=True)
    s = sub.add_parser("eval"); s.add_argument("--model", choices=["base", "A"] + list(KL_ARMS), required=True)
    s.add_argument("--ckpt", choices=CKPTS); s.add_argument("--part", choices=PARTS, required=True)
    sub.add_parser("verdict")
    sub.add_parser("ship")
    return ap


def validate(a):
    """Semantic checks argparse cannot express. Returns an error string or None."""
    if a.smoke and not a.ref:
        return "--smoke needs --ref (a d3_run --smoke results dir)"
    if a.cmd != "eval":
        return None
    if a.model == "base":
        if a.ckpt:
            return "base takes no --ckpt"
        if a.part not in ("q5rp", "q5greedy", "q5c", "envcheck"):
            return "base q1/gates are reused from D3; base parts: q5rp, q5greedy, q5c, envcheck"
        return None
    if not a.ckpt:
        return "--ckpt required"
    if a.part == "envcheck":
        return "envcheck is a base-only part"
    if a.model == "A":
        if a.ckpt != "4M" or a.part not in ("q5rp", "q5greedy", "klbase", "klgen"):
            return "A = the reused D3 A_4M adapter: q5rp, q5greedy, klbase, klgen at 4M only (q1/gates reused from D3)"
        return None
    if a.part != "q1" and a.ckpt != "4M":
        return "KL arms: gates, q5, q5c, klbase and klgen only at 4M (q1 at 1M/2M/4M)"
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
    R = Runner3b(a)
    return getattr(R, "cmd_" + a.cmd)()


Pre = d3_run.Pre


class Runner3b(d3_run.Runner):
    def __init__(self, a):
        import d3b_lib as B
        a.seed2 = False
        if a.out is None:
            a.out = B.DEFAULT_OUT
        super().__init__(a)
        self.B = B
        self.ref = a.ref or B.D3_OUT
        self.real = not a.smoke
        self.n_blind = B.P3B["data"]["n_blind"] if self.real else 3

    # ---------------------------------------------------------------- reference helpers (read-only)
    def rf(self, *x):
        return os.path.join(self.ref, *x)

    def check_sha(self, path, expect):
        import d3_lock as K
        if not os.path.exists(path):
            raise Pre("missing reference " + path)
        if self.real and K.sha_file(path) != expect:
            raise Pre("sha256 mismatch (a frozen D3 reference changed): " + path)

    def plan_a(self):
        f = self.rf("plan_A.json")
        self.check_sha(f, self.B.P3B["reuse"]["d3_plan_A_sha256"])
        return self.jload(f)

    def adapter_path(self):
        a = self.a
        if a.model == "base":
            return None
        if a.model == "A":
            return self.rf("arms", "A", "ckpt_4M", "adapter.pt")       # read-only D3 Arm A 4M
        return self.p("arms", a.model, f"ckpt_{a.ckpt}", "adapter.pt")

    def enc_w(self, i, lens):
        dt = self.data
        e = self.D3.enc_hyg(self.tok, dt["tr_I"][i], dt["tr_N"][i], dt["tr_O"][i], self.d["train_maxlen"])
        assert e is not None and len(e[0]) == lens[i], ("plan/encoding mismatch", i)
        return e

    # ---------------------------------------------------------------- split (CPU)
    def cmd_split3b(self):
        L, D3, B, dt = self.L, self.D3, self.B, self.data
        if os.path.exists(self.r("split.json")):
            print("split3b already done"); return 0
        import d3_lock as K
        self.check_sha(self.rf("split.json"), B.P3B["reuse"]["d3_split_sha256"])
        sp3 = self.jload(self.rf("split.json"))
        d1 = D3.d1_split()
        assert sp3["q1_test_idx"] == d1["q1_test_idx"] and sp3["alpaca_idx"] == d1["alpaca_idx"], "D3 split does not match D1 q1/alpaca"
        d = B.P3B["data"]
        n = d["n_q5_d3b"] if self.real else self.d["n_q5_d3"]
        sd_user = {D3.norm(L.user_text(dt["tr_I"][r], dt["tr_N"][r])) for r in sp3["sd_pool"]}
        q5b, ncand = B.make_q5_d3b(dt["tr_I"], dt["te_I"], dt["te_N"], d1, sp3["q5_d3_idx"], sd_user, n, d["seed_q5_d3b"])
        bp = B.blind_positions(n, self.n_blind, d["seed_blind_positions"])
        q5c, ncand_c = B.make_q5_d3b(dt["tr_I"], dt["te_I"], dt["te_N"], d1, list(sp3["q5_d3_idx"]) + q5b, sd_user, n, d["seed_q5_d3c"])
        if self.real:   # the previewed draws are the frozen ones
            fd = B.P3B["frozen_draws"]
            assert K.list_sha(q5b) == fd["q5_d3b_idx_sorted_sha256"], "q5b draw differs from the frozen sha256"
            assert K.list_sha(bp) == fd["blind_positions_sha256"], "blind positions differ from the frozen sha256"
            assert K.list_sha(q5c) == fd["q5_d3c_idx_sorted_sha256"], "q5c draw differs from the frozen sha256"
        # ---- disjointness asserts (also unit-tested on the real data)
        excl = set(d1["q1_test_idx"]) | set(d1["q5_test_idx"]) | set(sp3["q5_d3_idx"])
        txt = [D3.norm(dt["te_I"][i]) for i in q5b]
        assert not set(q5b) & excl and len(set(txt)) == n
        assert not set(txt) & {D3.norm(dt["te_I"][i]) for i in excl}
        assert not set(txt) & {D3.norm(x) for x in dt["tr_I"]}
        assert not set(txt) & sd_user
        assert all(D3.q5_like(dt["te_I"][i], dt["te_N"][i]) for i in q5b)
        txc = [D3.norm(dt["te_I"][i]) for i in q5c]
        assert not set(q5c) & (excl | set(q5b)) and len(set(txc)) == n and not set(txc) & set(txt)
        assert not set(txc) & {D3.norm(dt["te_I"][i]) for i in excl} and not set(txc) & {D3.norm(x) for x in dt["tr_I"]} and not set(txc) & sd_user
        self.jdump(dict(q1_test_idx=sp3["q1_test_idx"], alpaca_idx=sp3["alpaca_idx"], q5_d3b_idx=q5b, q5_d3_idx=q5b,
                        q5_key_note="q5_d3_idx holds the D3b prompts (= q5_d3b_idx) so the frozen d3_run cmd_eval is reused unchanged",
                        q5_d3c_idx=q5c, d3_q5_idx=sp3["q5_d3_idx"], d1_q5_test_idx=d1["q5_test_idx"], blind_positions=bp, n_candidates=ncand,
                        n_candidates_q5c=ncand_c, q5_d3b_sha256=K.list_sha(q5b), q5_d3c_sha256=K.list_sha(q5c), blind_sha256=K.list_sha(bp)),
                   self.r("split.json"))
        self.log("split3b done q5b", len(q5b), "candidates", ncand, "blind", len(bp))
        return 0

    # ---------------------------------------------------------------- one KL optimizer step (train + memprobe)
    def kl_step(self, pm, core, opt, params, encs, lam, lr, chunk):
        L, D3, B, torch = self.L, self.D3, self.B, self.torch
        dev, w_eos = self.dev, self.T["eos_weight"]
        wtot = D3.step_weight_total(encs, w_eos)
        nsup = sum(len(e[0]) - e[1] for mb in encs for e in mb)
        for gq in opt.param_groups:
            gq["lr"] = lr
        tl = tk = tn = 0.0
        for mb in encs:
            ids, att, lab, _ = L.collate(mb, self.tok.pad_token_id, dev)
            Wm = D3.weight_matrix(mb, ids.shape[1], w_eos)
            with torch.autocast(device_type="cuda" if "cuda" in dev else "cpu", dtype=torch.bfloat16, enabled="cuda" in dev):
                v, kl, wv = B.weighted_nll_kl(pm, core, ids, att, lab, Wm, grad=True, chunk=chunk)
            (((v + lam * kl) * wv).sum() / wtot).backward()
            tl += float((v.detach() * wv).sum()) / wtot; tk += float((kl.detach() * wv).sum()) / wtot; tn += float(v.detach().sum()) / nsup
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step(); opt.zero_grad(set_to_none=True)
        return tl, tk, tn, gn, nsup

    # ---------------------------------------------------------------- memory probe (GPU)
    def cmd_memprobe(self):
        """Fable fix 4: try KL chunk 256, then (only if over the limit or OOM) 128 in a fresh model; chosen_chunk = first passing."""
        import gc
        torch, B, D3, T = self.torch, self.B, self.D3, self.T
        f = self.p("memprobe.json")
        if os.path.exists(f) and self.jload(f).get("ok"):
            print("memprobe already passed"); return 0
        M = B.P3B["memory"]; MP = M["memprobe"]
        pl = self.plan_a(); lens = {int(k): v for k, v in pl["lengths"].items()}
        mbs = B.probe_microbatches(pl["plan"], lens, MP["n_microbatches"] if self.real else 2)
        mpb = T["micro_batches_per_step"]
        steps = [mbs[i:i + mpb] for i in range(0, len(mbs), mpb)]
        cuda = "cuda" in self.dev
        lam = max(B.ARMS.values()); attempts = []
        for chunk in (D3.P3["training"]["loss_chunk_tokens"], M["kl_chunk_fallback"]):
            if attempts and B.memprobe_choice(attempts, MP["limit_gib"]) is not None:
                break
            if cuda:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            secs, oom, err = [], False, None
            pm = self.new_model(); core = pm.base_model.model
            params = [q for q in pm.parameters() if q.requires_grad]
            opt = torch.optim.AdamW(params, lr=T["peak_lr"], betas=(0.9, 0.999), weight_decay=0.0)
            pm.train()
            try:
                if self.a.smoke and os.environ.get("D3B_FAKE_PROBE_OOM") == "1" and chunk == 256:   # test hook, smoke only
                    raise torch.cuda.OutOfMemoryError("fake probe OOM (test hook)")
                for grp in steps:
                    encs = [[self.enc_w(i, lens) for i in mb] for mb in grp]
                    if cuda:
                        torch.cuda.synchronize()
                    t0 = time.time()
                    self.kl_step(pm, core, opt, params, encs, lam, T["peak_lr"], chunk)
                    if cuda:
                        torch.cuda.synchronize()
                    secs.append(time.time() - t0)
            except torch.cuda.OutOfMemoryError as e:
                oom, err = True, str(e)[:400]
            alloc = torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0.0
            resv = torch.cuda.max_memory_reserved() / 2 ** 30 if cuda else 0.0
            attempts.append(dict(chunk=chunk, oom=oom, error=err, peak_gib=alloc, reserved_gib=resv, sec_per_step=secs,
                                 projected_train_s_upper=(max(secs) * B.P3B["training"]["steps"]["total"]) if secs else None))
            del pm, core, params, opt
            gc.collect()
        chosen = B.memprobe_choice(attempts, MP["limit_gib"])
        est = B.peak_estimate_gib(M["measured_ce_peak_gib"], D3.P3["training"]["loss_chunk_tokens"], M["vocab"])
        info = dict(ok=chosen is not None, chosen_chunk=chosen, limit_gib=MP["limit_gib"], attempts=attempts, estimate=est, lam=lam,
                    peak_gib=attempts[-1]["peak_gib"], micro_batches=[dict(rows=len(mb), max_len=max(lens[i] for i in mb), real=sum(lens[i] for i in mb)) for mb in mbs],
                    note="largest micro-batches of plan_A; seconds per step are an upper bound; nothing saved; the cap acts on reserved memory")
        self.jdump(info, f)
        self.log("memprobe", "OK chunk %s" % chosen if chosen else "OVER-LIMIT", [(a["chunk"], a["oom"], round(a["peak_gib"], 2), round(a["reserved_gib"], 2)) for a in attempts])
        return 0 if chosen else 5

    # ---------------------------------------------------------------- training (GPU)
    def cmd_train(self):
        torch, np, D3, B, T = self.torch, self.np, self.D3, self.B, self.T
        arm = self.a.arm; lam = B.ARMS[arm]
        ad = self.p("arms", arm); os.makedirs(ad, exist_ok=True)
        until = CKPTS.index(self.a.until)
        if os.path.exists(os.path.join(ad, f"ckpt_{self.a.until}", "meta.json")):
            print("checkpoint already done", arm, self.a.until); return 0
        mp = self.jmaybe(self.p("memprobe.json"))
        if not (mp and mp.get("ok")):
            raise Pre("memprobe.json missing or not ok: run memprobe first")
        marker_p = os.path.join(ad, "chunk128_resume.json")
        marker = self.jmaybe(marker_p)
        chunk = B.P3B["memory"]["kl_chunk_fallback"] if marker else mp["chosen_chunk"]
        pl = self.plan_a(); plan = pl["plan"]; lens = {int(k): v for k, v in pl["lengths"].items()}
        steps, cum = D3.plan_steps(plan, lambda i: lens[i], T["micro_batches_per_step"])
        cks = D3.ckpt_steps(cum, T["checkpoints_M_tokens"]); total = cks[-1]
        if self.real:
            S = B.P3B["training"]["steps"]
            assert (total, cks) == (S["total"], [S["ckpt_1M"], S["ckpt_2M"], S["ckpt_4M"]]), ("plan steps differ from D3 Arm A", total, cks)
        cache = {}

        def enc(i):
            if i not in cache:
                cache[i] = self.enc_w(i, lens)
            return cache[i]

        pm = self.new_model(); core = pm.base_model.model      # LoRA init seed = prereg_d3 data.seed_lora_init (0), as Arm A
        params = [q for q in pm.parameters() if q.requires_grad]
        opt = torch.optim.AdamW(params, lr=T["peak_lr"], betas=(0.9, 0.999), weight_decay=0.0)
        state_p = os.path.join(ad, "state.pt")
        step, cum_tok, sup_cum, tsec, next_k = 0, 0, 0, 0.0, 0
        if os.path.exists(state_p):
            s = torch.load(state_p, map_location="cpu")
            assert s["lam"] == lam, "state.pt belongs to another lambda"
            self.load_lora_sd(pm, s["lora"]); opt.load_state_dict(s["opt"])
            step, cum_tok, sup_cum, tsec, next_k = s["step"], s["cum"], s["sup"], s["tsec"], s["next_k"]
            self.log(arm, "resumed at step", step, "tokens", cum_tok)

        def save_state():
            torch.save(dict(lora=self.lora_sd(pm), opt=opt.state_dict(), step=step, cum=cum_tok, sup=sup_cum, tsec=tsec, next_k=next_k, lam=lam),
                       state_p + ".tmp")
            os.replace(state_p + ".tmp", state_p)

        every = T["state_save_every_steps"]; hist = dict(wl=[], kl=[], nll=[], gn=[])
        cuda = "cuda" in self.dev
        pm.train()
        while next_k <= until:
            grp = steps[step]
            encs = [[enc(i) for i in mb] for mb in grp]
            cur_lr = D3.lr_at(step, T["peak_lr"], T["warmup_steps"], total)
            if cuda:
                torch.cuda.synchronize()
            t0 = time.time()
            try:
                if self.a.smoke and os.environ.get("D3B_FAKE_OOM_STEP") == str(step) and chunk != 128:   # test hook, smoke only
                    raise torch.cuda.OutOfMemoryError("fake training OOM (test hook)")
                tl, tk, tn, gn, nsup = self.kl_step(pm, core, opt, params, encs, lam, cur_lr, chunk)
            except torch.cuda.OutOfMemoryError as e:
                if chunk == B.P3B["memory"]["kl_chunk_fallback"] or marker:
                    raise
                st_saved = torch.load(state_p, map_location="cpu")["step"] if os.path.exists(state_p) else 0
                self.jdump(dict(arm=arm, oom_at_step=step, last_state_step=st_saved, chunk_before=chunk, error=str(e)[:400],
                                time=time.strftime("%F %T"), rule="prereg_d3b memory.training_oom_rule (pre-authorised, one resume at chunk 128)"), marker_p)
                self.log(arm, "TRAINING OOM at step", step, "chunk", chunk, "-> marker written; exit 6 (one resume at chunk 128)")
                return 6
            if cuda:
                torch.cuda.synchronize()
            tsec += time.time() - t0
            step += 1; cum_tok += sum(len(e[0]) for mb in encs for e in mb); sup_cum += nsup
            for k_, v_ in (("wl", tl), ("kl", tk), ("nll", tn), ("gn", gn)):
                hist[k_].append(v_)
            m20 = {k_: float(np.mean(v_[-20:])) for k_, v_ in hist.items()}
            if step % 20 == 0:
                self.log(arm, "step", step, "tok", cum_tok, f"wce {m20['wl']:.4f}", f"wkl {m20['kl']:.4f}", f"total {m20['wl'] + lam * m20['kl']:.4f}",
                         f"gnorm {m20['gn']:.3f}", f"lr {cur_lr:.2e}", f"train_s {tsec:.0f}")
            is_ck = False
            while next_k < len(cks) and step == cks[next_k]:
                name = CKPTS[next_k]; cd = os.path.join(ad, f"ckpt_{name}"); os.makedirs(cd, exist_ok=True)
                torch.save(self.lora_sd(pm), os.path.join(cd, "adapter.pt"))
                peak = torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0.0
                self.jdump(dict(arm=arm, lam=lam, chunk=chunk, chunk128_resume=marker, nominal=name, step=step, total_steps=total, real_tokens=cum_tok, supervised_tokens=sup_cum,
                                train_seconds=tsec, lr_last=cur_lr, mean_wloss_last20=m20["wl"], mean_wkl_last20=m20["kl"],
                                mean_total_last20=m20["wl"] + lam * m20["kl"], mean_nll_last20=m20["nll"], mean_gnorm_last20=m20["gn"],
                                peak_gib=peak), os.path.join(cd, "meta.json"))
                next_k += 1; is_ck = True
                self.log(arm, f"CKPT {name} real {cum_tok} step {step}/{total} train_s {tsec:.0f} peak {peak:.1f}GiB wkl {m20['kl']:.4f}")
            if is_ck or step % every == 0:
                save_state()
        return 0

    # ---------------------------------------------------------------- evals (GPU)
    def cmd_eval(self):
        a = self.a
        if a.model == "A":
            self.check_sha(self.adapter_path(), self.B.P3B["reuse"]["d3_A_4M_adapter_sha256"])
        if a.part == "klbase":
            return self.eval_klbase()
        if a.part == "envcheck":
            return self.eval_envcheck()
        if a.part == "klgen":
            return self.eval_klgen()
        if a.part == "q5c":
            return self.eval_q5c()
        return super().cmd_eval()        # frozen D3 eval path (q5rp, q5greedy, gates, q1), split.json from results/d3b

    def eval_klbase(self):
        dt = self.data; a = self.a
        tag = f"{a.model}_{a.ckpt}"
        f = self.p("eval", tag, "klbase.json")
        if os.path.exists(f):
            print("klbase already done", tag); return 0
        adp = self.adapter_path()
        if not os.path.exists(adp):
            raise Pre("missing adapter " + adp)
        sp = self.jload(self.r("split.json"))
        q1_idx = sp["q1_test_idx"][: self.n_q1_use] if self.n_q1_use else sp["q1_test_idx"]
        pm = self.new_model(); self.load_lora(pm, adp); core = pm.base_model.model
        t0 = time.time()
        r = self.B.eval_klbase(pm, core, self.tok, [(dt["te_I"][i], dt["te_N"][i], dt["te_O"][i]) for i in q1_idx], self.dev, self.d["eval_maxlen"])
        r["_seconds"] = time.time() - t0
        self.jdump(r, f); self.log("eval", tag, "klbase", f"{r['_seconds']:.0f}s", f"mean KL {r['mean_kl_per_token']:.4f}")
        return 0

    def eval_klgen(self):
        """Fable should-fix: KL(p_base||p_model) on rows (q5b prompt, no input, the model's own rp output on q5b). No rule."""
        dt = self.data; a = self.a
        tag = f"{a.model}_{a.ckpt}"
        f = self.p("eval", tag, "klgen.json")
        if os.path.exists(f):
            print("klgen already done", tag); return 0
        q = self.jload(self.p("eval", tag, "q5_rp.json"))
        adp = self.adapter_path()
        if not os.path.exists(adp):
            raise Pre("missing adapter " + adp)
        rows = [(dt["te_I"][i], None, g["text"]) for i, g in zip(q["prompts_idx"], q["gens"])]
        pm = self.new_model(); self.load_lora(pm, adp); core = pm.base_model.model
        t0 = time.time()
        r = self.B.eval_klbase(pm, core, self.tok, rows, self.dev, self.d["eval_maxlen"])
        r["prompts_idx"] = q["prompts_idx"]; r["_seconds"] = time.time() - t0
        self.jdump(r, f); self.log("eval", tag, "klgen", f"{r['_seconds']:.0f}s", f"mean KL {r['mean_kl_per_token']:.4f}")
        return 0

    def eval_q5c(self):
        """Replicate decoding on q5c (rp only): the same d3_lib.generate call and file structure as the frozen q5 eval."""
        L, D3, dt, a = self.L, self.D3, self.data, self.a
        tag = "base" if a.model == "base" else f"{a.model}_{a.ckpt}"
        f = self.p("eval", tag, "q5c_rp.json")
        if os.path.exists(f):
            print("q5c already done", tag); return 0
        sp = self.jload(self.r("split.json")); adp = self.adapter_path()
        if adp and not os.path.exists(adp):
            raise Pre("missing adapter " + adp)
        import contextlib
        pm = self.new_model()
        if adp:
            self.load_lora(pm, adp)
        core = pm.base_model.model
        rp = self.g["q5_decodings"]["rp"]; t0 = time.time()
        with (pm.disable_adapter() if adp is None else contextlib.nullcontext()):
            enc = [L.prompt_ids(self.tok, str(dt["te_I"][i])) for i in sp["q5_d3c_idx"]]
            gens = D3.generate(core, self.tok, enc, self.g["q5_cap"], rp, self.q5_bs, self.dev)
        r = dict(max_new=self.g["q5_cap"], rep_penalty=rp, prompts_idx=sp["q5_d3c_idx"], gens=gens, summary=D3.summarize(gens), _seconds=time.time() - t0)
        self.jdump(r, f); self.log("eval", tag, "q5c_rp", f"{r['_seconds']:.0f}s")
        return 0

    def eval_envcheck(self):
        """Base rp regeneration of D3's first q5 generation batch (same 25 prompts, same composition); token ids compared."""
        L, D3, dt = self.L, self.D3, self.data
        f = self.r("eval", "base", "envcheck.json")
        if os.path.exists(f):
            print("envcheck already done"); return 0
        sp3 = self.jload(self.rf("split.json")); ref = self.jload(self.rf("eval", "base", "q5_rp.json"))
        tok = self.tok
        enc = [L.prompt_ids(tok, str(dt["te_I"][i])) for i in sp3["q5_d3_idx"]]
        order = sorted(range(len(enc)), key=lambda k: len(enc[k]))      # = d3_lib.generate's batch order
        first = order[: self.q5_bs]
        pm = self.new_model(); core = pm.base_model.model; t0 = time.time()
        with pm.disable_adapter():
            gens = D3.generate(core, tok, [enc[k] for k in first], self.g["q5_cap"], self.g["q5_decodings"]["rp"], len(first), self.dev)
        same = [g["ids"] == ref["gens"][k]["ids"] for g, k in zip(gens, first)]
        import transformers, subprocess
        try:
            drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            drv = None
        r = dict(n=len(first), n_same=int(sum(same)), drift=not all(same), positions=first, _seconds=time.time() - t0,
                 versions=dict(torch=self.torch.__version__, transformers=transformers.__version__, torch_cuda=self.torch.version.cuda, nvidia_driver=drv))
        self.jdump(r, f); self.log("envcheck", r["n_same"], "/", r["n"], "identical")
        return 0

    # ---------------------------------------------------------------- verdict (CPU)
    def cmd_verdict(self):
        L, D3, B, np = self.L, self.D3, self.B, self.np
        import d3_lock as K
        P3B = B.P3B
        pre = os.environ.get("D3B_PREREG", os.path.join(D3.LINE, "prereg_d3b.json"))
        out = dict(status="computed from files under " + self.out + "; D3 references read-only under " + self.ref,
                   prereg_status=P3B["status"], prereg_sha256=K.sha_file(pre))
        bad = []
        if self.real:
            for rel in REF_EVAL_FILES:
                p = self.rf("eval", rel)
                if os.path.exists(p) and K.sha_file(p) != P3B["reuse"]["d3_eval_sha256"][rel]:
                    bad.append(rel)
        out["reference_integrity"] = dict(ok=not bad, mismatched=bad, note="a mismatched reference is treated as missing (-> INCOMPLETE)")

        def ref(tag, name):
            return None if f"{tag}/{name}.json" in bad else self.jmaybe(self.rf("eval", tag, name + ".json"))

        def own(tag, name):
            return self.jmaybe(self.p("eval", tag, name + ".json"))

        env = own("base", "envcheck")
        out["env_drift"] = dict(flag=bool(env and env["drift"]), checked=env is not None, detail=env and {k: env[k] for k in ("n", "n_same")},
                                note="if flagged, reused D3 files are 'reused under possible drift'")
        base_q1 = ref("base", "q1"); base_rp = own("base", "q5_rp"); base_gr = own("base", "q5_greedy")
        bq = D3.P3["bootstrap"]["q1"]
        bidx = L.boot_idx(len(base_q1["ok"]), bq["B"], bq["seed"]) if base_q1 else None
        lo = lambda x: float(np.percentile(x, 2.5)); hi = lambda x: float(np.percentile(x, 97.5))

        def gate_vec(load, tag):
            v = {}
            for a_ in ACC:
                r = load(tag, a_)
                if r is None:
                    return None
                v[a_] = r["acc"]
            r = load(tag, "alpaca")
            if r is None:
                return None
            v["alpaca_nll"] = L.q1_scalar(r)
            return v

        def gate_intervals(load, tag):
            res = {}
            for a_ in ACC:
                x, b = load(tag, a_), ref("base", a_)
                if x and b:
                    c1, c0 = np.array(x["correct"], float), np.array(b["correct"], float)
                    idx = np.random.default_rng(0).integers(0, len(c1), size=(2000, len(c1)))
                    d = (c1[idx].mean(1) - c0[idx].mean(1)) * 100
                    res[a_] = dict(point=float((c1.mean() - c0.mean()) * 100), ci=[lo(d), hi(d)])
            x, b = load(tag, "alpaca"), ref("base", "alpaca")
            if x and b:
                bi = L.boot_idx(len(b["ok"]), 2000, 0); d = L.q1_boot(x, bi) - L.q1_boot(b, bi)
                res["alpaca_nll_rise"] = dict(point=L.q1_scalar(x) - L.q1_scalar(b), ci=[lo(d), hi(d)])
            return res

        base_gv = gate_vec(ref, "base")
        if base_q1:
            out["base_q1"] = L.q1_scalar(base_q1)
        out["base_rp"] = base_rp and base_rp["summary"]; out["base_greedy"] = base_gr and base_gr["summary"]

        def build(tag, load_acc, q5src):
            c = {}
            q1 = load_acc(tag, "q1")
            if q1 and base_q1:
                gb = L.q1_boot(base_q1, bidx) - L.q1_boot(q1, bidx)
                c.update(q1=L.q1_scalar(q1), gain=out["base_q1"] - L.q1_scalar(q1), gain_ci=[lo(gb), hi(gb)], _gb=gb)
            gv = gate_vec(load_acc, tag)
            if gv and base_gv:
                c["gates"] = gv; c["gate_pass"] = D3.gate_check_non_q5(gv, base_gv); c["gate_intervals"] = gate_intervals(load_acc, tag)
            rp, gr = q5src(tag, "q5_rp"), q5src(tag, "q5_greedy")
            if rp and base_rp:
                assert rp["prompts_idx"] == base_rp["prompts_idx"], "q5 prompt lists differ"
                c["q5_gate"] = D3.q5_gate(rp["gens"], base_rp["gens"]); c["tier"] = c["q5_gate"]["tier"]; c["_rp"] = rp["gens"]
            if gr:
                c["greedy"] = gr["summary"]; c["_gr"] = gr["gens"]
                if base_gr:
                    c["greedy_vs_base_loop"] = D3.paired_count_diff([g["loop"] for g in gr["gens"]], [g["loop"] for g in base_gr["gens"]])
            kb, kg = own(tag, "klbase"), own(tag, "klgen")
            if kb:
                c["klbase"] = kb["mean_kl_per_token"]; c["_kb"] = kb
            if kg:
                c["klgen"] = kg["mean_kl_per_token"]; c["_kg"] = kg
            meta = self.p("arms", tag.split("_")[0], f"ckpt_{tag.split('_')[1]}", "meta.json")
            if os.path.exists(meta):
                c["meta"] = self.jload(meta)
            if "q5_gate" in c and "gate_pass" in c and "gain_ci" in c:
                c["status"] = D3.arm_status(c["q5_gate"], c["gate_pass"], c["gain_ci"][0])
            return c

        cells = {"A_4M": build("A_4M", ref, own)}
        for k in KL_ARMS:
            for ck in CKPTS:
                cells[f"{k}_{ck}"] = build(f"{k}_{ck}", own, own)
        cA = cells["A_4M"]
        a_loops = cA.get("q5_gate", {}).get("arm", {}).get("loop")
        # ---- q5c replicate for PASS-POINT cells (Fable fix 2)
        base_c = own("base", "q5c_rp"); rep_need = {}
        for k in KL_ARMS:
            t = f"{k}_4M"; c = cells[t]
            if c.get("status") == "PASS" and c.get("tier") != "PASS-CONFIRMED":
                cc = own(t, "q5c_rp")
                if cc and base_c:
                    assert cc["prompts_idx"] == base_c["prompts_idx"], "q5c prompt lists differ"
                    c["replicate"] = B.replicate_pass(c["_rp"], base_rp["gens"], cc["gens"], base_c["gens"])
                else:
                    c["replicate"] = {"pass": None, "needed": True}
                    rep_need[t] = cc is None
        out["rep_need_base"] = bool(rep_need) and base_c is None
        for k in KL_ARMS:
            out[f"rep_need_{k}_4M"] = bool(rep_need.get(f"{k}_4M"))
        st = {k: cells[f"{k}_4M"].get("status") for k in KL_ARMS}
        base_invalid = bool(base_rp and base_rp["summary"]["loop"] > D3.G3["base_invalid_rp_loops"])
        g10 = None if base_invalid else B.grade(cells["K10_4M"])          # an INVALID-BASE never triggers K05
        req = B.required_arms(g10)
        out["k05_triggered"] = B.k05_triggered(g10); out["required_arms"] = req
        need = [base_q1, base_gv, base_rp] + [cA.get(x) for x in ("q5_gate", "gate_pass", "gain_ci", "klbase")]
        for k in req:
            c = cells[f"{k}_4M"]
            need += [c.get(x) for x in ("q5_gate", "gate_pass", "gain_ci", "klbase")]
            if B.grade(c) == "PENDING":
                need.append(None)                                  # a PASS-POINT cell needs its replicate before the label is final
        complete = all(x is not None for x in need) and not bad
        anchors, zones, fpoints, fz_all, fzg_all, costs, kept, ratios = {}, {}, {}, {}, {}, {}, {}, {}
        for k in KL_ARMS:
            c = cells[f"{k}_4M"]
            if "klbase" in c and "klbase" in cA:
                anchors[k] = B.anchor_ok(c["klbase"], cA["klbase"])
                ratios[f"klbase_{k}_over_A"] = B.ratio_boot(c["_kb"], cA["_kb"])
            if "klgen" in c and "klgen" in cA:
                ratios[f"klgen_{k}_over_A"] = B.ratio_boot(c["_kg"], cA["_kg"])
            if c.get("_rp") and cA.get("_rp"):
                fz_all[k] = B.factor_zone_kl(cA["_rp"], c["_rp"]); zones[k] = fz_all[k]["zone"]; fpoints[k] = fz_all[k]["point"]
            if c.get("_gr") and cA.get("_gr"):
                fzg_all[k] = B.factor_zone_kl(cA["_gr"], c["_gr"])
            if "_gb" in c and "_gb" in cA:
                costs[k] = B.kl_cost(c["_gb"], cA["_gb"], c["gain"], cA["gain"])
                kept[k] = B.retained_fraction(c["_gb"], cA["_gb"], c["gain"], cA["gain"])
        label = B.outcome_label(base_rp["summary"]["loop"] if base_rp else None, complete,
                                {k: anchors.get(k) for k in req}, {k: st[k] for k in req}, cA.get("status"),
                                {k: zones.get(k) for k in req}, {k: fpoints.get(k) for k in req})
        label_k10 = None
        if req == ["K10", "K05"] and "status" not in cells["K05_4M"]:   # K05 triggered but not (yet) run: K10-only reading, reported, no rule
            c10_ = cells["K10_4M"]
            lk = B.outcome_label(base_rp["summary"]["loop"] if base_rp else None, all(x is not None for x in need[:7] + [c10_.get(x) for x in ("q5_gate", "gate_pass", "gain_ci", "klbase")]) and not bad,
                                 {"K10": anchors.get("K10")}, {"K10": st["K10"]}, cA.get("status"), {"K10": zones.get("K10")}, {"K10": fpoints.get("K10")})
            label_k10 = B.label_suffix(lk, B.grade(c10_), costs.get("K10", {}).get("zone") == "FIRES")
        out["label_k10_only"] = label_k10
        if label == "NO-EFFECT" and any(zones.get(k) == "A-BETTER" for k in req):
            out["sub_flag"] = "KL-WORSE"
        hres = self.jmaybe(self.p("human", "human_result.json"))
        pub = {t: {k_: v for k_, v in c.items() if not k_.startswith("_")} for t, c in cells.items()}
        if label == "INVALID-BASE":
            dv = dict(verdict="NO-VERDICT (INVALID-BASE)", route=None, best=None, tier=None, provisional=False, missing=[], human_cell=None,
                      grades={}, label="NO-VERDICT (INVALID-BASE)")
        else:
            dv = B.deliverable(pub, req, hres, a_loops)
        passing = [f"{k}_4M" for k in req if st[k] == "PASS"]
        lead = dv["best"] if (dv["best"] and dv["route"] == "primary") else (passing[0] if passing else None)
        costly = bool(lead and costs.get(lead.split("_")[0], {}).get("zone") == "FIRES")
        label = B.label_suffix(label, B.grade(pub[lead]) if lead else None, costly)
        out.update(outcome=label, reading=B.reading(label, {k: fz_all[k] for k in req if k in fz_all}),
                   counts_as_kl_evidence=B.counts_as_kl_evidence(label), anchors=anchors, kl_ratios=ratios, factor_test=fz_all,
                   factor_greedy=fzg_all, kl_cost=costs, retained_q1_fraction=kept, status_A_4M_q5b=cA.get("status"), tier_A_4M_q5b=cA.get("tier"),
                   status_kl_4M={k: st[k] for k in KL_ARMS}, tier_kl_4M={k: cells[f"{k}_4M"].get("tier") for k in KL_ARMS},
                   grade_kl_4M={k: B.grade(pub[f"{k}_4M"]) for k in KL_ARMS})
        out.update(deliverable_verdict=dv["verdict"], deliverable_label=dv["label"], deliverable_route=dv["route"], deliverable_best=dv["best"],
                   deliverable_tier=dv["tier"], deliverable_provisional=dv["provisional"], deliverable_missing=dv["missing"], human_cell=dv.get("human_cell"),
                   human_eligible={t: B.human_eligible(pub[t], a_loops) for t in (f"{k}_4M" for k in KL_ARMS)}, human_result=hres,
                   false_pass_note=B.P3B["replicate"]["false_pass_note"] if dv["verdict"] == "PASS" and dv["provisional"] else None,
                   park_decision=None if label == "INVALID-BASE" else B.park_decision(dv["verdict"]))
        # ---- secondary contrasts (reported, no rule)
        sec = {}
        if cells["K05_4M"].get("_rp") and cells["K10_4M"].get("_rp"):
            sec["dose_rp_loop_K05_minus_K10"] = D3.paired_count_diff([g["loop"] for g in cells["K05_4M"]["_rp"]], [g["loop"] for g in cells["K10_4M"]["_rp"]])
        if cells["K05_4M"].get("_gr") and cells["K10_4M"].get("_gr"):
            sec["dose_greedy_loop_K05_minus_K10"] = D3.paired_count_diff([g["loop"] for g in cells["K05_4M"]["_gr"]], [g["loop"] for g in cells["K10_4M"]["_gr"]])
        for k in KL_ARMS:
            c = cells[f"{k}_4M"]
            if c.get("_rp") and cA.get("_rp"):
                sec[f"rp_hit_A_minus_{k}"] = D3.paired_count_diff([g["hit_limit"] for g in cA["_rp"]], [g["hit_limit"] for g in c["_rp"]])
            if "_gb" in c and "_gb" in cA:
                dd = cA["_gb"] - c["_gb"]; sec[f"q1_gain_A_minus_{k}"] = dict(point=cA["gain"] - c["gain"], ci=[lo(dd), hi(dd)])
        out["secondary_no_rule"] = sec
        v3 = self.jmaybe(self.rf("verdict.json"))
        out["context_d3"] = dict(note="A_4M on the D3 q5 prompts vs on q5b (different prompt sets; context only)",
                                 A_4M_rp_loop_d3=v3 and v3["cells"]["A_4M"]["q5_gate"]["arm"]["loop"], A_4M_rp_loop_q5b=a_loops,
                                 base_rp_loop_d3=v3 and v3["base_rp"]["loop"], base_rp_loop_q5b=base_rp and base_rp["summary"]["loop"])
        # ---- predictions (ours) vs observed
        pr = {}
        c10, c5 = cells["K10_4M"], cells["K05_4M"]
        if st["K10"] is not None: pr["P1"] = st["K10"] == "PASS"
        if dv["verdict"] in ("PASS", "FAIL"): pr["P2"] = dv["verdict"] == "PASS" and dv["route"] == "primary"
        if cA.get("q5_gate"): pr["P3"] = not cA["q5_gate"]["point_pass"]
        if "K10" in fzg_all: pr["P4"] = fzg_all["K10"]["zone"] == "KL-BETTER"
        if "gain" in c10 and "gain" in cA: pr["P5"] = c10["gain"] >= 0.75 * cA["gain"]
        if "klbase" in c10 and "klbase" in cA: pr["P6"] = c10["klbase"] <= 0.7 * cA["klbase"]
        if c5.get("q5_gate") and c10.get("q5_gate"): pr["P7"] = c5["q5_gate"]["arm"]["loop"] >= c10["q5_gate"]["arm"]["loop"]
        if base_rp: pr["P8"] = base_rp["summary"]["loop"] <= 3
        if "klgen_K10_over_A" in ratios and "klbase_K10_over_A" in ratios:
            pr["P9"] = ratios["klgen_K10_over_A"]["point"] > ratios["klbase_K10_over_A"]["point"]
        out["predictions_observed"] = pr
        out["cells"] = pub
        self.jdump(out, self.p("verdict.json"))
        print("D3b outcome", label, "| K", out["status_kl_4M"], out["tier_kl_4M"], out["grade_kl_4M"], "| A(q5b)", cA.get("status"), cA.get("tier"),
              "| factor rp", {k: v["zone"] for k, v in fz_all.items()}, "| deliverable", dv["label"], dv["best"] or dv.get("human_cell"),
              "| k05_triggered", out["k05_triggered"], "| rep_need", {k: v for k, v in out.items() if k.startswith("rep_need") and v})
        return 0

    # ---------------------------------------------------------------- ship (GPU): inherited, then annotated
    def cmd_ship(self):
        rc = super().cmd_ship()
        f = self.p("ship.json")
        if os.path.exists(f):
            sj, v = self.jload(f), self.jload(self.p("verdict.json"))
            if "d3b" not in sj:
                best = v["deliverable_best"]; arm = best.split("_")[0] if best else None
                sj["d3b"] = dict(deliverable_label=v["deliverable_label"], route=v["deliverable_route"], grade=v["grade_kl_4M"].get(arm),
                                 retained_q1_fraction=v["retained_q1_fraction"].get(arm), kl_cost=v["kl_cost"].get(arm, {}).get("zone"),
                                 false_pass_note=v.get("false_pass_note"), outcome=v["outcome"])
                self.jdump(sj, f)
        return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Pre as e:
        print("precondition:", e, file=sys.stderr); sys.exit(3)
