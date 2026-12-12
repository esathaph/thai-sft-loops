"""LOCAL-FT D3c runner: seed-2 replication of D3b (Arm A vs K10), one bounded resumable unit of work per call (queue_d3c.sh holds the locks).
usage: python d3c_run.py [--out DIR] [--ref D3DIR] [--ref3b D3BDIR] [--device cuda|cpu] [--smoke] [--parse-only] CMD ...
  split3c                                  CPU: fresh q5d prompts (sha256-frozen) + the seed-2 plan (D3 chain-3 design), disjointness asserts
  memprobe                                 GPU: inherited D3b memprobe on the seed-2 plan (chunk 256, then 128; exit 5 if neither passes)
  train --arm A2|K2 --until 1M|2M|4M       GPU: A2 = D3 Arm A loss (lambda 0, no base forward); K2 = D3b K10 loss (lambda 1.0); seed-2 plan,
                                           LoRA init seed 1; exit 6 on a training OOM at chunk 256 (one pre-authorised resume at chunk 128)
  eval --model base|A2|K2 [--ckpt 4M] --part q5rp|q5greedy|gates|klbase|klgen|envcheck     GPU (q5/gates through the frozen D3 path)
  verdict                                  CPU: verdict.json (status, tiers, seed-2 factor, pooled seed-1+2 factor, label)
The frozen D3b runner (d3b_run.Runner3b, itself a subclass of the frozen d3_run.Runner) is SUBCLASSED, not modified. D3 references
(split, plan_A target, base q1/gates) and D3b references (split with q5b/q5c, seed-1 A_4M and K10_4M rp q5b files) are read-only and
sha256-checked in real mode. --smoke = tiny random model on CPU for plumbing tests only (needs --ref and --ref3b smoke dirs), NEVER a result.
Exit: 0 ok, 1 uncaught exception, 2 usage, 3 precondition (missing input or sha256 mismatch), 5 memprobe, 6 training OOM at chunk 256."""
import os, sys, json, time, argparse, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d3b_run

CKPTS = ["1M", "2M", "4M"]
PARTS = ["q5rp", "q5greedy", "gates", "klbase", "klgen", "envcheck"]
ARM_NAMES = ("A2", "K2")
ACC = d3b_run.ACC
Pre = d3b_run.Pre


def build_parser():
    ap = argparse.ArgumentParser(prog="d3c_run.py")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ref", default=None, help="D3 results dir (read-only; default results/d3)")
    ap.add_argument("--ref3b", default=None, help="D3b results dir (read-only; default results/d3b)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--parse-only", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("split3c")
    sub.add_parser("memprobe")
    s = sub.add_parser("train"); s.add_argument("--arm", choices=ARM_NAMES, required=True); s.add_argument("--until", choices=CKPTS, required=True)
    s = sub.add_parser("eval"); s.add_argument("--model", choices=["base"] + list(ARM_NAMES), required=True)
    s.add_argument("--ckpt", choices=CKPTS); s.add_argument("--part", choices=PARTS, required=True)
    sub.add_parser("verdict")
    return ap


def validate(a):
    if a.smoke and not (a.ref and a.ref3b):
        return "--smoke needs --ref and --ref3b (smoke results dirs)"
    if a.cmd != "eval":
        return None
    if a.model == "base":
        if a.ckpt:
            return "base takes no --ckpt"
        if a.part not in ("q5rp", "q5greedy", "envcheck"):
            return "base q1/gates are reused from D3; base parts: q5rp, q5greedy, envcheck"
        return None
    if a.ckpt != "4M":
        return "A2/K2 are evaluated at 4M only"
    if a.part == "envcheck":
        return "envcheck is a base-only part"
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
    R = Runner3c(a)
    return getattr(R, "cmd_" + a.cmd)()


class Runner3c(d3b_run.Runner3b):
    def __init__(self, a):
        import d3c_lib as C
        if a.out is None:
            a.out = C.DEFAULT_OUT
        super().__init__(a)
        self.C = C
        self.d["seed_lora_init"] = C.P3C["arms"]["seed_lora_init"]        # 1 (D3 chain-3 design); read by the inherited new_model
        self.ref3b = a.ref3b or C.D3B_OUT

    def r3b(self, *x):
        return os.path.join(self.ref3b, *x)

    def adapter_path(self):
        a = self.a
        return None if a.model == "base" else self.p("arms", a.model, f"ckpt_{a.ckpt}", "adapter.pt")

    def plan_a(self):
        """The seed-2 plan (memprobe and training read it through this hook)."""
        pl = self.jload(self.p("plan_s2.json"))
        if self.real and self.C.plan_sha(pl["plan"]) != self.C.P3C["frozen_draws"]["plan_s2_sha256"]:
            raise Pre("seed-2 plan differs from the frozen sha256")
        return pl

    # ---------------------------------------------------------------- draws (CPU)
    def build_draws(self):
        L, D3, B, C, dt, T = self.L, self.D3, self.B, self.C, self.data, self.T
        self.check_sha(self.rf("split.json"), B.P3B["reuse"]["d3_split_sha256"])
        self.check_sha(self.rf("plan_A.json"), B.P3B["reuse"]["d3_plan_A_sha256"])
        self.check_sha(self.r3b("split.json"), C.P3C["reuse"]["d3b_split_sha256"])
        sp3, sp3b, pa = self.jload(self.rf("split.json")), self.jload(self.r3b("split.json")), self.jload(self.rf("plan_A.json"))
        d1 = D3.d1_split()
        assert sp3["q1_test_idx"] == d1["q1_test_idx"] and sp3["alpaca_idx"] == d1["alpaca_idx"]
        sd_user = {D3.norm(L.user_text(dt["tr_I"][r], dt["tr_N"][r])) for r in sp3["sd_pool"]}
        d = C.P3C["data"]
        n = d["n_q5_d3d"] if self.real else self.d["n_q5_d3"]
        prev = list(sp3["q5_d3_idx"]) + list(sp3b["q5_d3b_idx"]) + list(sp3b["q5_d3c_idx"])
        q5d, nc = C.make_q5d(dt["tr_I"], dt["te_I"], dt["te_N"], d1, prev, sd_user, n, d["seed_q5_d3d"])
        head = list(sp3["train_order_head"]); random.Random(d["seed_train_s2"]).shuffle(head)     # D3 chain-3 design (cmd_plans2, plan A)
        w, lens, stats = self.hygienic_rows(head, pa["target"])
        plan = L.build_batches(lambda r: lens[r], w, T["micro_budget_padded_tokens"], T["chunk_rows"], d["seed_train_s2"], pa["target"])
        steps, cum = D3.plan_steps(plan, lambda i: lens[i], T["micro_batches_per_step"])
        cks = D3.ckpt_steps(cum, T["checkpoints_M_tokens"])
        return dict(sp3=sp3, sp3b=sp3b, d1=d1, q5d=q5d, n_candidates=nc, prev=prev, sd_user=sd_user, w=w, lens=lens, stats=stats,
                    plan=plan, cks=cks, target=pa["target"], seed1_plan=pa["plan"])

    def cmd_split3c(self):
        D3, C, dt = self.D3, self.C, self.data
        if os.path.exists(self.r("split.json")) and os.path.exists(self.p("plan_s2.json")):
            print("split3c already done"); return 0
        import d3_lock as K
        dr = self.build_draws(); q5d = dr["q5d"]; n = len(q5d)
        if self.real:
            fd = C.P3C["frozen_draws"]; S = C.P3C["training"]["steps"]
            assert K.list_sha(q5d) == fd["q5_d3d_idx_sorted_sha256"], "q5d draw differs from the frozen sha256"
            assert C.plan_sha(dr["plan"]) == fd["plan_s2_sha256"], "seed-2 plan differs from the frozen sha256"
            assert dr["cks"] == [S["ckpt_1M"], S["ckpt_2M"], S["ckpt_4M"]], ("seed-2 checkpoint steps", dr["cks"])
        excl = set(dr["d1"]["q1_test_idx"]) | set(dr["d1"]["q5_test_idx"]) | set(dr["prev"])
        txt = [D3.norm(dt["te_I"][i]) for i in q5d]
        assert not set(q5d) & excl and len(set(txt)) == n
        assert not set(txt) & {D3.norm(dt["te_I"][i]) for i in excl}
        assert not set(txt) & {D3.norm(x) for x in dt["tr_I"]} and not set(txt) & dr["sd_user"]
        assert all(D3.q5_like(dt["te_I"][i], dt["te_N"][i]) for i in q5d)
        used = {r for mb in dr["plan"] for r in mb}
        assert not used & set(dr["sp3"]["sd_pool"]) and used <= set(dr["sp3"]["train_order_head"])
        assert dr["plan"] != dr["seed1_plan"]
        self.jdump(dict(q1_test_idx=dr["sp3"]["q1_test_idx"], alpaca_idx=dr["sp3"]["alpaca_idx"], q5_d3d_idx=q5d, q5_d3_idx=q5d,
                        q5_key_note="q5_d3_idx holds the D3c prompts (= q5_d3d_idx) so the frozen d3_run cmd_eval is reused unchanged",
                        previous_q5_idx=dr["prev"], n_candidates=dr["n_candidates"], q5_d3d_sha256=K.list_sha(q5d)), self.r("split.json"))
        self.jdump(dict(w_order=dr["w"], lengths={str(k): v for k, v in dr["lens"].items()}, plan=dr["plan"], target=dr["target"], stats=dr["stats"],
                        seed=C.P3C["data"]["seed_train_s2"], ckpt_steps=dr["cks"], plan_sha256=C.plan_sha(dr["plan"])), self.p("plan_s2.json"))
        self.log("split3c done q5d", n, "candidates", dr["n_candidates"], "seed-2 plan steps", dr["cks"], dr["stats"])
        return 0

    # ---------------------------------------------------------------- one optimizer step: A2 uses the exact D3 Arm A loss
    def kl_step(self, pm, core, opt, params, encs, lam, lr, chunk):
        if lam != 0.0:
            return super().kl_step(pm, core, opt, params, encs, lam, lr, chunk)
        L, D3, torch = self.L, self.D3, self.torch
        dev, w_eos = self.dev, self.T["eos_weight"]
        wtot = D3.step_weight_total(encs, w_eos)
        nsup = sum(len(e[0]) - e[1] for mb in encs for e in mb)
        for gq in opt.param_groups:
            gq["lr"] = lr
        tl = tn = 0.0
        for mb in encs:
            ids, att, lab, _ = L.collate(mb, self.tok.pad_token_id, dev)
            Wm = D3.weight_matrix(mb, ids.shape[1], w_eos)
            with torch.autocast(device_type="cuda" if "cuda" in dev else "cpu", dtype=torch.bfloat16, enabled="cuda" in dev):
                v, wv = D3.weighted_nll(core, ids, att, lab, Wm, grad=True, chunk=chunk)
            ((v * wv).sum() / wtot).backward()
            tl += float((v.detach() * wv).sum()) / wtot; tn += float(v.detach().sum()) / nsup
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step(); opt.zero_grad(set_to_none=True)
        return tl, 0.0, tn, gn, nsup

    # ---------------------------------------------------------------- training (GPU)
    def cmd_train(self):
        torch, np, D3, B, C, T = self.torch, self.np, self.D3, self.B, self.C, self.T
        arm = self.a.arm; lam = C.ARMS[arm]
        ad = self.p("arms", arm); os.makedirs(ad, exist_ok=True)
        until = CKPTS.index(self.a.until)
        if os.path.exists(os.path.join(ad, f"ckpt_{self.a.until}", "meta.json")):
            print("checkpoint already done", arm, self.a.until); return 0
        mp = self.jmaybe(self.p("memprobe.json"))
        if not (mp and mp.get("ok")):
            raise Pre("memprobe.json missing or not ok: run memprobe first")
        marker_p = os.path.join(ad, "chunk128_resume.json"); marker = self.jmaybe(marker_p)
        fb = B.P3B["memory"]["kl_chunk_fallback"]
        chunk = fb if marker else mp["chosen_chunk"]
        pl = self.plan_a(); plan = pl["plan"]; lens = {int(k): v for k, v in pl["lengths"].items()}
        steps, cum = D3.plan_steps(plan, lambda i: lens[i], T["micro_batches_per_step"])
        cks = D3.ckpt_steps(cum, T["checkpoints_M_tokens"]); total = cks[-1]
        if self.real:
            S = C.P3C["training"]["steps"]
            assert (total, cks) == (S["total"], [S["ckpt_1M"], S["ckpt_2M"], S["ckpt_4M"]]), ("seed-2 plan steps", total, cks)
        cache = {}

        def enc(i):
            if i not in cache:
                cache[i] = self.enc_w(i, lens)
            return cache[i]

        pm = self.new_model(); core = pm.base_model.model          # LoRA init seed 1 (self.d["seed_lora_init"])
        params = [q for q in pm.parameters() if q.requires_grad]
        opt = torch.optim.AdamW(params, lr=T["peak_lr"], betas=(0.9, 0.999), weight_decay=0.0)
        state_p = os.path.join(ad, "state.pt")
        step, cum_tok, sup_cum, tsec, next_k = 0, 0, 0, 0.0, 0
        if os.path.exists(state_p):
            s = torch.load(state_p, map_location="cpu")
            assert s["lam"] == lam, "state.pt belongs to another arm"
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
                if self.a.smoke and os.environ.get("D3C_FAKE_OOM_STEP") == str(step) and chunk != fb:   # test hook, smoke only
                    raise torch.cuda.OutOfMemoryError("fake training OOM (test hook)")
                tl, tk, tn, gn, nsup = self.kl_step(pm, core, opt, params, encs, lam, cur_lr, chunk)
            except torch.cuda.OutOfMemoryError as e:
                if chunk == fb or marker:
                    raise
                st_saved = torch.load(state_p, map_location="cpu")["step"] if os.path.exists(state_p) else 0
                self.jdump(dict(arm=arm, oom_at_step=step, last_state_step=st_saved, chunk_before=chunk, error=str(e)[:400],
                                time=time.strftime("%F %T"), rule="prereg_d3c memory (= D3b training_oom_rule, pre-authorised, one resume at chunk 128)"), marker_p)
                self.log(arm, "TRAINING OOM at step", step, "chunk", chunk, "-> marker written; exit 6")
                return 6
            if cuda:
                torch.cuda.synchronize()
            tsec += time.time() - t0
            step += 1; cum_tok += sum(len(e[0]) for mb in encs for e in mb); sup_cum += nsup
            for k_, v_ in (("wl", tl), ("kl", tk), ("nll", tn), ("gn", gn)):
                hist[k_].append(v_)
            m20 = {k_: float(np.mean(v_[-20:])) for k_, v_ in hist.items()}
            if step % 20 == 0:
                self.log(arm, "step", step, "tok", cum_tok, f"wce {m20['wl']:.4f}", f"wkl {m20['kl']:.4f}", f"gnorm {m20['gn']:.3f}",
                         f"lr {cur_lr:.2e}", f"train_s {tsec:.0f}")
            is_ck = False
            while next_k < len(cks) and step == cks[next_k]:
                name = CKPTS[next_k]; cd = os.path.join(ad, f"ckpt_{name}"); os.makedirs(cd, exist_ok=True)
                torch.save(self.lora_sd(pm), os.path.join(cd, "adapter.pt"))
                peak = torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0.0
                self.jdump(dict(arm=arm, lam=lam, seed_train=C.P3C["data"]["seed_train_s2"], seed_lora_init=self.d["seed_lora_init"], chunk=chunk,
                                chunk128_resume=marker, nominal=name, step=step, total_steps=total, real_tokens=cum_tok, supervised_tokens=sup_cum,
                                train_seconds=tsec, lr_last=cur_lr, mean_wloss_last20=m20["wl"], mean_wkl_last20=m20["kl"],
                                mean_nll_last20=m20["nll"], mean_gnorm_last20=m20["gn"], peak_gib=peak), os.path.join(cd, "meta.json"))
                next_k += 1; is_ck = True
                self.log(arm, f"CKPT {name} real {cum_tok} step {step}/{total} train_s {tsec:.0f} peak {peak:.1f}GiB")
            if is_ck or step % every == 0:
                save_state()
        return 0

    # ---------------------------------------------------------------- verdict (CPU)
    def cmd_verdict(self):
        L, D3, B, C, np = self.L, self.D3, self.B, self.C, self.np
        import d3_lock as K
        pre = os.environ.get("D3C_PREREG", os.path.join(D3.LINE, "prereg_d3c.json"))
        out = dict(status="computed from files under " + self.out + "; D3 references under " + self.ref + "; D3b references under " + self.ref3b,
                   prereg_status=C.P3C["status"], prereg_sha256=K.sha_file(pre))
        bad = []
        if self.real:
            for rel in [f"base/{n}.json" for n in ["q1", "alpaca"] + ACC]:
                p = self.rf("eval", rel)
                if os.path.exists(p) and K.sha_file(p) != B.P3B["reuse"]["d3_eval_sha256"][rel]:
                    bad.append("d3/" + rel)
            for rel, h in C.P3C["reuse"]["d3b_eval_sha256"].items():
                p = self.r3b("eval", rel)
                if os.path.exists(p) and K.sha_file(p) != h:
                    bad.append("d3b/" + rel)
        out["reference_integrity"] = dict(ok=not bad, mismatched=bad, note="a mismatched reference is treated as missing (-> INCOMPLETE)")

        def ref(tag, name):
            return None if f"d3/{tag}/{name}.json" in bad else self.jmaybe(self.rf("eval", tag, name + ".json"))

        def ref3b(tag, name):
            return None if f"d3b/{tag}/{name}.json" in bad else self.jmaybe(self.r3b("eval", tag, name + ".json"))

        def own(tag, name):
            return self.jmaybe(self.p("eval", tag, name + ".json"))

        env = own("base", "envcheck")
        out["env_drift"] = dict(flag=bool(env and env["drift"]), checked=env is not None, detail=env and {k: env.get(k) for k in ("n", "n_same", "versions")})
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

        base_gv = gate_vec(ref, "base")
        if base_q1:
            out["base_q1"] = L.q1_scalar(base_q1)
        out["base_rp"] = base_rp and base_rp["summary"]; out["base_greedy"] = base_gr and base_gr["summary"]
        cells = {}
        for arm in ARM_NAMES:
            tag = f"{arm}_4M"; c = {}
            q1 = own(tag, "q1")
            if q1 and base_q1:
                gb = L.q1_boot(base_q1, bidx) - L.q1_boot(q1, bidx)
                c.update(q1=L.q1_scalar(q1), gain=out["base_q1"] - L.q1_scalar(q1), gain_ci=[lo(gb), hi(gb)], _gb=gb)
            gv = gate_vec(own, tag)
            if gv and base_gv:
                c["gates"] = gv; c["gate_pass"] = D3.gate_check_non_q5(gv, base_gv)
            rp, gr = own(tag, "q5_rp"), own(tag, "q5_greedy")
            if rp and base_rp:
                assert rp["prompts_idx"] == base_rp["prompts_idx"], "q5 prompt lists differ"
                c["q5_gate"] = D3.q5_gate(rp["gens"], base_rp["gens"]); c["tier"] = c["q5_gate"]["tier"]; c["_rp"] = rp["gens"]
            if gr:
                c["greedy"] = gr["summary"]; c["_gr"] = gr["gens"]
            for nm in ("klbase", "klgen"):
                x = own(tag, nm)
                if x:
                    c[nm] = x["mean_kl_per_token"]
            meta = self.p("arms", arm, "ckpt_4M", "meta.json")
            if os.path.exists(meta):
                c["meta"] = self.jload(meta)
            if "q5_gate" in c and "gate_pass" in c and "gain_ci" in c:
                c["status"] = D3.arm_status(c["q5_gate"], c["gate_pass"], c["gain_ci"][0])
            cells[tag] = c
        cA, cK = cells["A2_4M"], cells["K2_4M"]
        a1, k1 = ref3b("A_4M", "q5_rp"), ref3b("K10_4M", "q5_rp")
        f2 = B.factor_zone_kl(cA["_rp"], cK["_rp"]) if cA.get("_rp") and cK.get("_rp") else None
        f1 = B.factor_zone_kl(a1["gens"], k1["gens"]) if a1 and k1 else None
        pooled = None
        if f2 and f1:
            pooled = C.pooled_factor([g["loop"] for g in a1["gens"]], [g["loop"] for g in k1["gens"]],
                                     [g["loop"] for g in cA["_rp"]], [g["loop"] for g in cK["_rp"]])
        f2g = B.factor_zone_kl(cA["_gr"], cK["_gr"]) if cA.get("_gr") and cK.get("_gr") else None
        need = [base_q1, base_gv, base_rp, a1, k1] + [c.get(x) for c in (cA, cK) for x in ("q5_gate", "gate_pass", "gain_ci")]
        complete = all(x is not None for x in need) and not bad
        label = C.outcome_label(base_rp["summary"]["loop"] if base_rp else None, complete, cK.get("status"), f2 or {}, pooled or {})
        cost = kept = None
        if "_gb" in cA and "_gb" in cK:
            cost = B.kl_cost(cK["_gb"], cA["_gb"], cK["gain"], cA["gain"]); kept = B.retained_fraction(cK["_gb"], cA["_gb"], cK["gain"], cA["gain"])
        flags = []
        if cA.get("status") == "PASS":
            flags.append("A2-ALSO-PASSES")
        if cK.get("status") == "PASS" and cK.get("tier") != "PASS-CONFIRMED":
            flags.append("K2-PASS-POINT")
        if cost and cost["zone"] == "FIRES":
            flags.append("COSTLY")
        v3b = self.jmaybe(self.r3b("verdict.json"))
        out.update(outcome=label, counts_as_replication=C.counts_as_replication(label), label_after=C.label_after(label), flags=flags,
                   status_A2_4M=cA.get("status"), tier_A2_4M=cA.get("tier"), status_K2_4M=cK.get("status"), tier_K2_4M=cK.get("tier"),
                   factor_seed2=f2, factor_seed1_recomputed=f1, factor_pooled=pooled, factor_greedy_seed2=f2g, kl_cost=cost, retained_q1_fraction=kept,
                   seed1_from_d3b=v3b and dict(outcome=v3b.get("outcome"), factor=v3b.get("factor_test", {}).get("K10"),
                                                K10_loop_vs_base=v3b["cells"]["K10_4M"]["q5_gate"]["loop"], A_loop_vs_base=v3b["cells"]["A_4M"]["q5_gate"]["loop"]))
        pr = {}
        if cK.get("status") is not None: pr["P1"] = cK["status"] == "PASS"
        if f2: pr["P2"] = f2["zone"] == "KL-BETTER"
        if cA.get("q5_gate"): pr["P3"] = not cA["q5_gate"]["point_pass"]
        if pooled: pr["P4"] = pooled["lo"] > 0
        if kept: pr["P5"] = kept["point"] >= 0.7
        if base_rp: pr["P6"] = base_rp["summary"]["loop"] <= 3
        out["predictions_observed"] = pr
        out["cells"] = {t: {k_: v for k_, v in c.items() if not k_.startswith("_")} for t, c in cells.items()}
        self.jdump(out, self.p("verdict.json"))
        print("D3c outcome", label, "| K2", cK.get("status"), cK.get("tier"), "| A2", cA.get("status"), cA.get("tier"),
              "| F2", f2 and (f2["point"], f2["lo"], f2["hi"], f2["zone"]), "| pooled", pooled and (pooled["point"], pooled["lo"], pooled["hi"]), "| flags", flags)
        return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Pre as e:
        print("precondition:", e, file=sys.stderr); sys.exit(3)
