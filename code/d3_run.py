"""LOCAL-FT D3 runner: one bounded, resumable unit of work per call (the driver queue_d3.sh holds the locks).
usage: python d3_run.py [--out DIR] [--device cuda|cpu] [--smoke] [--seed2] [--parse-only] CMD ...
  split                                   CPU: q1/alpaca rows (D1), fresh q5_d3 prompts, SD prompt pool (sha256-frozen), Arm A plan, disjointness asserts
  sdgen --shard K                         GPU: base answers for pool shard K (rp 1.1, explicit EOS), filters, stop rule -> sd/sd.done
  planb                                   CPU: Arm B plan (interleave Wangchan + kept SD rows at frac_eff = min(0.25, kept/target))
  plans2                                  CPU, chain 3: seed-2 plans A and B (data-order seed 2) under OUT/seed2
  train --arm A|B --until 1M|2M|4M        GPU: train (resume from state.pt, saved every 100 steps and at checkpoints) until that checkpoint
  eval --model base|A|B|d1ref [--ckpt 1M|2M|4M] --part gates|q1|q5rp|q5greedy     GPU
  verdict                                 CPU: verdict.json (labels, tiers, factor zones, kill lines, predictions, deliverable, seed2 trigger)
  verdict2                                CPU, chain 3: verdict_seed2.json (replication rule)
  ship                                    GPU: only if verdict says deliverable PASS: merged model + generation_config (EOS fix) + bare-generate check
--seed2 (chain 3): plans/arms/arm evals live under OUT/seed2, LoRA init seed 1; split, SD rows and base evals are read from OUT.
Every output file is its own done-marker (atomic rename) and is skipped on re-run. --smoke = tiny random model + tiny sizes, CPU,
for plumbing tests only, NEVER a result. Exit: 0 ok, 1 uncaught exception, 2 usage, 3 precondition (missing input), 4 ship export check failed."""
import os, sys, json, time, argparse

CKPT_NAMES = {"1M": 1.0, "2M": 2.0, "4M": 4.0}
PARTS = ["gates", "q1", "q5rp", "q5greedy"]


def build_parser():
    ap = argparse.ArgumentParser(prog="d3_run.py")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed2", action="store_true", help="chain 3: data-order seed 2, LoRA init seed 1, outputs under OUT/seed2")
    ap.add_argument("--parse-only", action="store_true", help="validate the command line and exit 0 (CLI tests)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("split")
    s = sub.add_parser("sdgen"); s.add_argument("--shard", type=int, required=True)
    sub.add_parser("planb")
    sub.add_parser("plans2")
    s = sub.add_parser("train"); s.add_argument("--arm", choices=["A", "B"], required=True); s.add_argument("--until", choices=list(CKPT_NAMES), required=True)
    s = sub.add_parser("eval"); s.add_argument("--model", choices=["base", "A", "B", "d1ref"], required=True)
    s.add_argument("--ckpt", choices=list(CKPT_NAMES)); s.add_argument("--part", choices=PARTS, required=True)
    sub.add_parser("verdict")
    sub.add_parser("verdict2")
    sub.add_parser("ship")
    return ap


def validate(a, max_shards=10):
    """Semantic checks that argparse cannot express. Returns an error string or None."""
    if a.cmd == "sdgen" and not (0 <= a.shard < max_shards):
        return f"shard must be in [0, {max_shards})"
    if a.seed2 and a.cmd not in ("plans2", "train", "eval", "verdict2"):
        return "--seed2 only with plans2, train, eval, verdict2"
    if a.cmd in ("plans2", "verdict2") and not a.seed2:
        return a.cmd + " needs --seed2"
    if a.cmd == "eval":
        if a.model == "base" and a.ckpt:
            return "base takes no --ckpt"
        if a.model != "base" and not a.ckpt:
            return "--ckpt required"
        if a.model == "d1ref" and (a.ckpt != "4M" or a.part not in ("q5rp", "q5greedy")):
            return "d1ref = D1 lr1e-4 4M adapter, q5 parts only"
        if a.model in ("A", "B") and a.part != "q1" and a.ckpt not in ("1M", "4M"):
            return "gates/q5 only at the gate checkpoints 1M, 4M"
        if a.seed2 and (a.model not in ("A", "B") or a.ckpt != "4M" or a.part not in ("q1", "q5rp")):
            return "seed 2 evaluates A/B at 4M, q1 and q5rp only"
    return None


# =====================================================================================================================
def main(argv=None):
    a = build_parser().parse_args(argv)
    err = validate(a)
    if err:
        print("usage error:", err, file=sys.stderr); return 2
    if a.parse_only:
        print("parse ok", a.cmd); return 0
    if a.device == "cpu" or a.smoke:
        os.environ["LOCALFT_CPU"] = "1"
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    R = Runner(a)
    return getattr(R, "cmd_" + a.cmd)()


class Pre(Exception):
    pass


class Runner:
    NAMES = ["1M", "2M", "4M"]

    def __init__(self, a):
        import numpy as np, torch
        import ft_lib as L
        import d3_lib as D3
        self.np, self.torch, self.L, self.D3, self.a = np, torch, L, D3, a
        self.root = a.out or D3.DEFAULT_OUT
        self.out = os.path.join(self.root, "seed2") if a.seed2 else self.root
        self.dev = "cpu" if a.smoke else a.device
        P3 = D3.P3
        d, T, sd, g = dict(P3["data"]), dict(P3["training"]), dict(P3["self_distillation"]), dict(P3["generation"])
        if a.seed2:
            d.update(seed_train=2, seed_lora_init=1)
        self.n_q1_use, self.n_alp_use, self.n_gate_items = None, None, None
        self.sd_bs, self.q5_bs = sd["batch_size"], g["q5_batch_size"]
        if a.smoke:  # tiny plumbing configuration, never a result
            d.update(n_q5_d3=6, n_sd_pool=8, sd_shard_size=4, sd_max_shards=2, train_maxlen=512, eval_maxlen=512)
            T.update(checkpoints_M_tokens=[0.0005, 0.001, 0.0015], warmup_steps=2, micro_budget_padded_tokens=512, micro_batches_per_step=1,
                     state_save_every_steps=2)
            sd.update(target_kept_real_tokens=10 ** 9)
            g.update(q5_cap=16)
            self.n_q1_use, self.n_alp_use, self.n_gate_items = 12, 6, 8
            self.sd_bs, self.q5_bs = 4, 3
        self.d, self.T, self.sd, self.g = d, T, sd, g
        os.makedirs(self.out, exist_ok=True)
        self._tok = None; self._data = None

    # ---------------------------------------------------------------- utils
    def p(self, *x):    # seed-specific outputs (plans, arms, arm evals)
        return os.path.join(self.out, *x)

    def r(self, *x):    # shared outputs (split, SD rows, base and d1ref evals, seed-1 verdict)
        return os.path.join(self.root, *x)

    def jdump(self, obj, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(obj, f, ensure_ascii=False)
        os.replace(tmp, path)

    def jload(self, path):
        if not os.path.exists(path):
            raise Pre("missing input " + path)
        with open(path) as f:
            return json.load(f)

    def jmaybe(self, path):
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return json.load(f)

    def log(self, *x):
        s = time.strftime("%F %T ") + " ".join(str(v) for v in x)
        print(s, flush=True)
        with open(self.p("run.log"), "a") as f:
            f.write(s + "\n")

    @property
    def tok(self):
        if self._tok is None:
            self._tok = self.L.load_tok(self.L.PREREG["base"]); self.D3.check_tok(self._tok)
        return self._tok

    @property
    def data(self):
        if self._data is None:
            tr, te = self.L.load_wangchan()
            self._data = dict(tr_I=tr.Instruction.tolist(), tr_N=tr.Input.tolist(), tr_O=tr.Output.tolist(),
                              te_I=te.Instruction.tolist(), te_N=te.Input.tolist(), te_O=te.Output.tolist())
        return self._data

    def new_model(self):
        torch = self.torch
        from transformers import AutoModelForCausalLM, AutoConfig
        from peft import LoraConfig, get_peft_model
        torch.manual_seed(self.d["seed_lora_init"])
        self.D3.cap_cuda_memory(self.dev)   # deviation D3: every GPU process (sdgen, train, eval, ship) builds its model here
        if self.a.smoke:
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
            cfg = AutoConfig.from_pretrained(self.L.PREREG["base"]).text_config
            cfg.hidden_size = 64; cfg.intermediate_size = 128; cfg.num_hidden_layers = 4
            cfg.layer_types = ["linear_attention"] * 3 + ["full_attention"]; cfg.num_attention_heads = 2; cfg.num_key_value_heads = 1
            cfg.head_dim = 32; cfg.linear_num_key_heads = 2; cfg.linear_num_value_heads = 2; cfg.linear_key_head_dim = 16; cfg.linear_value_head_dim = 16
            m = Qwen3_5ForCausalLM(cfg).float()
        else:
            m = AutoModelForCausalLM.from_pretrained(self.L.PREREG["base"], dtype=torch.bfloat16 if "cuda" in self.dev else torch.float32)
        m = m.to(self.dev)
        pm = get_peft_model(m, LoraConfig(r=self.T["rank"], lora_alpha=self.T["alpha"], lora_dropout=self.T["dropout"],
                                          target_modules=self.T["target_modules"], bias="none"))
        for n, q in pm.named_parameters():
            if q.requires_grad:
                q.data = q.data.float()
        return pm

    def load_lora(self, pm, path):
        self.load_lora_sd(pm, self.torch.load(path, map_location="cpu"))

    def load_lora_sd(self, pm, sd):
        with self.torch.no_grad():
            for n, q in pm.named_parameters():
                if q.requires_grad:
                    q.copy_(sd[n].to(q.device))

    def lora_sd(self, pm):
        return {n: q.detach().cpu().clone() for n, q in pm.named_parameters() if q.requires_grad}

    def hygienic_rows(self, rows, target=None):
        """Encode Wangchan rows in the given order with the hygiene rule; stop once target (+ margin) tokens are held."""
        L, dt, tok, ml = self.L, self.data, self.tok, self.d["train_maxlen"]
        w, lens, scanned, n_over, n_trunc, tot = [], {}, 0, 0, 0, 0
        for r in rows:
            scanned += 1
            p = L.prompt_ids(tok, L.user_text(dt["tr_I"][r], dt["tr_N"][r]))
            o = len(tok(str(dt["tr_O"][r]), add_special_tokens=False)["input_ids"]) + 1
            if len(p) >= ml:
                n_over += 1; continue
            if len(p) + o > ml:
                n_trunc += 1; continue
            w.append(r); lens[r] = len(p) + o; tot += len(p) + o
            if target is not None and tot >= target * 1.05 + 128 * ml:
                break
        return w, lens, dict(scanned_positions=scanned, dropped_prompt_overflow=n_over, dropped_truncated=n_trunc, hygienic_rows=len(w), hygienic_tokens=tot)

    # ---------------------------------------------------------------- split (CPU)
    def cmd_split(self):
        L, D3, d, dt = self.L, self.D3, self.d, self.data
        if os.path.exists(self.r("split.json")) and os.path.exists(self.r("plan_A.json")):
            print("split already done"); return 0
        import d3_lock as K
        d1 = D3.d1_split()
        ref = os.path.join(D3.D1_RESULTS, "split.json")
        if os.path.exists(ref):  # read-only reproducibility check against the frozen D1 split
            with open(ref) as f:
                rr = json.load(f)
            assert all(rr[k] == d1[k] for k in ("train_order", "q1_test_idx", "q5_test_idx", "alpaca_idx")), "D1 split not reproduced"
        q5 = D3.make_q5_d3(dt["tr_I"], dt["te_I"], dt["te_N"], d1, d["n_q5_d3"], d["seed_q5_d3"])
        start = d["pool_start_position"]; tok = self.tok
        plen = lambda r: len(L.prompt_ids(tok, L.user_text(dt["tr_I"][r], dt["tr_N"][r])))
        pool = D3.make_sd_pool(plen, dt["tr_I"], dt["tr_N"], dt["te_I"], d1["train_order"], start, d["sd_max_prompt_tokens"],
                               d["n_sd_pool"], d["seed_sd_pool"])
        assert len(pool) == d["n_sd_pool"], "SD pool too small"
        if not self.a.smoke:  # Fable fix 9: the previewed draws are frozen by sha256
            fd = D3.P3["frozen_draws"]
            assert K.list_sha(sorted(q5)) == fd["q5_d3_idx_sorted_sha256"], "q5_d3 draw differs from the frozen sha256"
            assert K.list_sha(pool) == fd["sd_pool_in_pool_order_sha256"], "SD pool differs from the frozen sha256"
        target = max(self.T["checkpoints_M_tokens"]) * 1e6 + 20000
        w, lens, stats = self.hygienic_rows(d1["train_order"][:start], target)
        assert stats["hygienic_tokens"] >= target, "positions < pool_start do not hold enough hygienic tokens"
        plan = L.build_batches(lambda r: lens[r], w, self.T["micro_budget_padded_tokens"], self.T["chunk_rows"], d["seed_train"], target)
        used = {r for mb in plan for r in mb}
        # ---- disjointness asserts (also unit-tested)
        te_q5_txt = {D3.norm(dt["te_I"][i]) for i in q5}
        assert not set(q5) & (set(d1["q1_test_idx"]) | set(d1["q5_test_idx"]))
        assert not te_q5_txt & {D3.norm(dt["te_I"][i]) for i in d1["q5_test_idx"] + d1["q1_test_idx"]}
        assert not te_q5_txt & {D3.norm(x) for x in dt["tr_I"]}
        assert not set(pool) & set(d1["train_order"][:start]) and not set(pool) & used
        assert not {D3.norm(dt["tr_I"][r]) for r in pool} & {D3.norm(x) for x in dt["te_I"]}
        self.jdump(dict(q1_test_idx=d1["q1_test_idx"], alpaca_idx=d1["alpaca_idx"], d1_q5_test_idx=d1["q5_test_idx"], q5_d3_idx=q5,
                        sd_pool=pool, pool_start=start, train_order_head=d1["train_order"][:start],
                        q5_d3_sha256=K.list_sha(sorted(q5)), sd_pool_sha256=K.list_sha(pool)), self.r("split.json"))
        stats.update(plan_rows=len(used), plan_real_tokens=sum(lens[r] for r in used))
        self.jdump(dict(w_order=w, lengths={str(k): v for k, v in lens.items()}, plan=plan, target=target, stats=stats), self.r("plan_A.json"))
        self.log("split done q5_d3", len(q5), "pool", len(pool), "A plan rows", len(used), stats)
        return 0

    # ---------------------------------------------------------------- self-distillation (GPU)
    def cmd_sdgen(self):
        L, D3, d, sd, dt = self.L, self.D3, self.d, self.sd, self.data
        sdd = self.r("sd"); os.makedirs(sdd, exist_ok=True)
        if os.path.exists(os.path.join(sdd, "sd.done")):
            print("sd already done"); return 0
        if self.a.shard >= d["sd_max_shards"]:
            print("shard beyond max"); return 2
        sp = self.jload(self.r("split.json"))
        k = self.a.shard
        for j in range(k):  # shards are sequential
            if not os.path.exists(os.path.join(sdd, f"shard_{j}.json")):
                raise Pre(f"shard {j} missing before shard {k}")
        f = os.path.join(sdd, f"shard_{k}.json")
        tok = self.tok
        if not os.path.exists(f):
            rows = sp["sd_pool"][k * d["sd_shard_size"]:(k + 1) * d["sd_shard_size"]]
            enc = [L.prompt_ids(tok, L.user_text(dt["tr_I"][r], dt["tr_N"][r])) for r in rows]
            pm = self.new_model(); t0 = time.time()
            cap = D3.sd_cap_fn(d["train_maxlen"])
            if self.a.smoke:
                cap = (lambda c: (lambda lp: min(16, c(lp))))(cap)
            with pm.disable_adapter():
                gens = D3.generate(pm.base_model.model, tok, enc, None, self.g["q5_decodings"]["rp"], self.sd_bs, self.dev, cap_fn=cap)
            sec = time.time() - t0
            for r, e, gg in zip(rows, enc, gens):
                ol = len(tok(gg["text"], add_special_tokens=False)["input_ids"]) if gg["text"] else None
                gg["row"] = r; gg["prompt_len"] = len(e)
                gg["filter"] = D3.sd_filter(gg, dt["tr_O"][r], len(e), ol, d["train_maxlen"])
                gg["real_tokens"] = None if gg["filter"] else len(e) + ol + 1
                del gg["ids"]
            self.jdump(dict(shard=k, rows=rows, seconds=sec, gens=gens), f)
            self.log("sdgen shard", k, f"{sec:.0f}s", "kept", sum(g["filter"] is None for g in gens), "/", len(gens))
        kept, stats, total = [], {}, 0
        for j in range(k + 1):
            for gg in self.jload(os.path.join(sdd, f"shard_{j}.json"))["gens"]:
                stats[gg["filter"] or "kept"] = stats.get(gg["filter"] or "kept", 0) + 1
                if gg["filter"] is None:
                    kept.append(dict(row=gg["row"], output=gg["text"], real_tokens=gg["real_tokens"])); total += gg["real_tokens"]
        if total >= sd["target_kept_real_tokens"] or k == d["sd_max_shards"] - 1:
            self.jdump(dict(rows=kept, kept_real_tokens=total, shards=k + 1, filter_counts=stats,
                            reached_target=total >= sd["target_kept_real_tokens"]), os.path.join(sdd, "sd_rows.json"))
            open(os.path.join(sdd, "sd.done"), "w").write(time.strftime("%F %T") + f" shards={k + 1} kept_tokens={total}\n")
            self.log("sd done shards", k + 1, "kept rows", len(kept), "kept tokens", total, stats)
        return 0

    # ---------------------------------------------------------------- plans (CPU)
    def sd_rows(self):
        return self.jload(self.r("sd", "sd_rows.json"))["rows"]

    def sd_ids_lens(self):
        D3, dt, tok = self.D3, self.data, self.tok
        s_ids, lens = [], {}
        for j, row in enumerate(self.sd_rows()):
            e = D3.enc_hyg(tok, dt["tr_I"][row["row"]], dt["tr_N"][row["row"]], row["output"], self.d["train_maxlen"])
            if e is not None:
                s_ids.append(D3.SD_OFF + j); lens[D3.SD_OFF + j] = len(e[0])
        return s_ids, lens

    def make_plan_b(self, w_order, lens, s_ids, target, seed):
        L, D3, T = self.L, self.D3, self.T
        kept = sum(lens[i] for i in s_ids)
        fe = D3.frac_eff(kept, target)
        order = D3.interleave(w_order, s_ids, lambda i: lens[i], fe)
        plan = L.build_batches(lambda i: lens[i], order, T["micro_budget_padded_tokens"], T["chunk_rows"], seed, target)
        steps, cum = D3.plan_steps(plan, lambda i: lens[i], T["micro_batches_per_step"])
        cks = D3.ckpt_steps(cum, T["checkpoints_M_tokens"])
        share = {}
        for name, s in zip(self.NAMES, cks):
            ids = [i for st in steps[:s] for mb in st for i in mb]
            share[name] = sum(lens[i] for i in ids if i >= D3.SD_OFF) / sum(lens[i] for i in ids)
        return plan, dict(frac_eff=fe, kept_sd_tokens=kept, sd_share_at_ckpt=share, ckpt_steps=cks, total_steps=cks[-1],
                          n_sd_rows_available=len(s_ids), n_sd_rows_used=sum(1 for mb in plan for i in mb if i >= D3.SD_OFF))

    def cmd_planb(self):
        D3 = self.D3
        if os.path.exists(self.p("plan_B.json")):
            print("plan B already done"); return 0
        if not os.path.exists(self.r("sd", "sd.done")):
            raise Pre("sd.done missing")
        pa, sp = self.jload(self.r("plan_A.json")), self.jload(self.r("split.json"))
        lens = {int(k): v for k, v in pa["lengths"].items()}
        s_ids, sl = self.sd_ids_lens(); lens.update(sl)
        plan, info = self.make_plan_b(pa["w_order"], lens, s_ids, pa["target"], self.d["seed_train"])
        used_w = {i for mb in plan for i in mb if i < D3.SD_OFF}
        assert used_w <= set(pa["w_order"]), "B uses a Wangchan row outside A's hygienic order"
        assert not used_w & set(sp["sd_pool"])
        self.jdump(dict(plan=plan, lengths={str(k): v for k, v in lens.items()}, n_w_rows_used=len(used_w), target=pa["target"], **info),
                   self.p("plan_B.json"))
        self.log("plan B", info)
        return 0

    def cmd_plans2(self):
        """Chain 3: data-order seed 2 over the same population (hygienic rows at positions < pool_start), same SD rows re-ordered."""
        import random
        D3, L = self.D3, self.L
        if os.path.exists(self.p("plan_A.json")) and os.path.exists(self.p("plan_B.json")):
            print("seed-2 plans already done"); return 0
        if not os.path.exists(self.r("sd", "sd.done")):
            raise Pre("sd.done missing")
        sp, pa1 = self.jload(self.r("split.json")), self.jload(self.r("plan_A.json"))
        head = list(sp["train_order_head"]); random.Random(2).shuffle(head)
        target = pa1["target"]
        w, lens, stats = self.hygienic_rows(head, target)
        plan_a = L.build_batches(lambda r: lens[r], w, self.T["micro_budget_padded_tokens"], self.T["chunk_rows"], 2, target)
        self.jdump(dict(w_order=w, lengths={str(k): v for k, v in lens.items()}, plan=plan_a, target=target, stats=stats, seed=2), self.p("plan_A.json"))
        s_ids, sl = self.sd_ids_lens(); random.Random(2).shuffle(s_ids)
        lb = dict(lens); lb.update(sl)
        plan_b, info = self.make_plan_b(w, lb, s_ids, target, 2)
        assert not {i for mb in plan_a + plan_b for i in mb if i < D3.SD_OFF} & set(sp["sd_pool"])
        self.jdump(dict(plan=plan_b, lengths={str(k): v for k, v in lb.items()}, target=target, seed=2, **info), self.p("plan_B.json"))
        self.log("seed-2 plans", stats, info)
        return 0

    # ---------------------------------------------------------------- training (GPU)
    def cmd_train(self):
        L, D3, torch, np, dt = self.L, self.D3, self.torch, self.np, self.data
        arm = self.a.arm; ad = self.p("arms", arm); os.makedirs(ad, exist_ok=True)
        until = self.NAMES.index(self.a.until)
        if os.path.exists(os.path.join(ad, f"ckpt_{self.a.until}", "meta.json")):
            print("checkpoint already done", arm, self.a.until); return 0
        plan_f = self.p(f"plan_{arm}.json") if (self.a.seed2 or arm == "B") else self.r("plan_A.json")
        pl = self.jload(plan_f)
        plan = pl["plan"]; lens = {int(k): v for k, v in pl["lengths"].items()}
        sdr = self.sd_rows() if arm == "B" else []
        tok, dev, T = self.tok, self.dev, self.T
        cache = {}

        def enc(i):
            if i not in cache:
                if i >= D3.SD_OFF:
                    rw = sdr[i - D3.SD_OFF]; e = D3.enc_hyg(tok, dt["tr_I"][rw["row"]], dt["tr_N"][rw["row"]], rw["output"], self.d["train_maxlen"])
                else:
                    e = D3.enc_hyg(tok, dt["tr_I"][i], dt["tr_N"][i], dt["tr_O"][i], self.d["train_maxlen"])
                assert e is not None and len(e[0]) == lens[i], ("plan/encoding mismatch", i)
                cache[i] = e
            return cache[i]

        steps, cum = D3.plan_steps(plan, lambda i: lens[i], T["micro_batches_per_step"])
        cks = D3.ckpt_steps(cum, T["checkpoints_M_tokens"]); total = cks[-1]
        pm = self.new_model(); core = pm.base_model.model
        params = [q for q in pm.parameters() if q.requires_grad]
        opt = torch.optim.AdamW(params, lr=T["peak_lr"], betas=(0.9, 0.999), weight_decay=0.0)
        state_p = os.path.join(ad, "state.pt")
        step, cum_tok, sup_cum, sd_cum, tsec, next_k = 0, 0, 0, 0, 0.0, 0
        if os.path.exists(state_p):
            s = torch.load(state_p, map_location="cpu")
            self.load_lora_sd(pm, s["lora"]); opt.load_state_dict(s["opt"])
            step, cum_tok, sup_cum, sd_cum, tsec, next_k = s["step"], s["cum"], s["sup"], s["sd"], s["tsec"], s["next_k"]
            self.log(arm, "resumed at step", step, "tokens", cum_tok)

        def save_state():
            torch.save(dict(lora=self.lora_sd(pm), opt=opt.state_dict(), step=step, cum=cum_tok, sup=sup_cum, sd=sd_cum, tsec=tsec, next_k=next_k),
                       state_p + ".tmp")
            os.replace(state_p + ".tmp", state_p)

        w_eos = T["eos_weight"]; every = T["state_save_every_steps"]; losses, nlls = [], []
        pm.train()
        while next_k <= until:
            grp = steps[step]
            encs = [[enc(i) for i in mb] for mb in grp]
            wtot = D3.step_weight_total(encs, w_eos)
            nsup = sum(len(e[0]) - e[1] for mb in encs for e in mb)
            cur_lr = D3.lr_at(step, T["peak_lr"], T["warmup_steps"], total)
            for gq in opt.param_groups:
                gq["lr"] = cur_lr
            if "cuda" in dev:
                torch.cuda.synchronize()
            t0 = time.time(); tl = tn = 0.0
            for mb in encs:
                ids, att, lab, _ = L.collate(mb, tok.pad_token_id, dev)
                Wm = D3.weight_matrix(mb, ids.shape[1], w_eos)
                with torch.autocast(device_type="cuda" if "cuda" in dev else "cpu", dtype=torch.bfloat16, enabled="cuda" in dev):
                    v, wv = D3.weighted_nll(core, ids, att, lab, Wm, grad=True)
                ((v * wv).sum() / wtot).backward()
                tl += float((v.detach() * wv).sum()) / wtot; tn += float(v.detach().sum()) / nsup
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            if "cuda" in dev:
                torch.cuda.synchronize()
            tsec += time.time() - t0
            step += 1; cum_tok += sum(len(e[0]) for mb in encs for e in mb); sup_cum += nsup
            sd_cum += sum(len(enc(i)[0]) for mb in grp for i in mb if i >= D3.SD_OFF)
            losses.append(tl); nlls.append(tn)
            if step % 20 == 0:
                self.log(arm, "step", step, "tok", cum_tok, f"wloss {np.mean(losses[-20:]):.4f}", f"nll {np.mean(nlls[-20:]):.4f}",
                         f"lr {cur_lr:.2e}", f"train_s {tsec:.0f}")
            is_ck = False
            while next_k < len(cks) and step == cks[next_k]:   # several checkpoints can fall on one step (smoke sizes)
                # order adapter -> meta -> state: a crash before state.pt only repeats steps since the last state save
                name = self.NAMES[next_k]; cd = os.path.join(ad, f"ckpt_{name}"); os.makedirs(cd, exist_ok=True)
                torch.save(self.lora_sd(pm), os.path.join(cd, "adapter.pt"))
                peak = torch.cuda.max_memory_allocated() / 2 ** 30 if "cuda" in dev else 0.0
                self.jdump(dict(arm=arm, seed2=bool(self.a.seed2), nominal=name, step=step, total_steps=total, real_tokens=cum_tok,
                                supervised_tokens=sup_cum, sd_tokens=sd_cum, sd_share=sd_cum / cum_tok, train_seconds=tsec, lr_last=cur_lr,
                                mean_wloss_last20=float(np.mean(losses[-20:])), mean_nll_last20=float(np.mean(nlls[-20:])), peak_gib=peak),
                           os.path.join(cd, "meta.json"))
                next_k += 1; is_ck = True
                self.log(arm, f"CKPT {name} real {cum_tok} step {step}/{total} train_s {tsec:.0f} peak {peak:.1f}GiB")
            if is_ck or step % every == 0:    # should-fix: resumable state inside long segments
                save_state()
        return 0

    # ---------------------------------------------------------------- evals (GPU)
    def eval_dir(self, tag):
        return self.r("eval", tag) if tag in ("base", "d1ref_4M") else self.p("eval", tag)

    def adapter_path(self):
        a = self.a
        if a.model == "base":
            return None
        if a.model == "d1ref":
            return os.path.join(self.D3.D1_RESULTS, "arms", "lr0.0001", "ckpt_4", "adapter.pt")   # read-only
        return self.p("arms", a.model, f"ckpt_{a.ckpt}", "adapter.pt")

    def cmd_eval(self):
        import contextlib
        L, D3, np, dt = self.L, self.D3, self.np, self.data
        sp = self.jload(self.r("split.json")); a = self.a
        tag = "base" if a.model == "base" else f"{a.model}_{a.ckpt}"
        ed = self.eval_dir(tag); os.makedirs(ed, exist_ok=True)
        names = {"gates": ["q1", "alpaca"] + D3.ACC, "q1": ["q1"], "q5rp": ["q5_rp"], "q5greedy": ["q5_greedy"]}[a.part]
        todo = [n for n in names if not os.path.exists(os.path.join(ed, n + ".json"))]
        if not todo:
            print("eval already done", tag, a.part); return 0
        adp = self.adapter_path()
        if adp and not os.path.exists(adp):
            raise Pre("missing adapter " + adp)
        tok = self.tok
        pm = self.new_model()
        if adp:
            self.load_lora(pm, adp)
        core = pm.base_model.model
        ctx = pm.disable_adapter() if adp is None else contextlib.nullcontext()
        q1_idx = sp["q1_test_idx"][: self.n_q1_use] if self.n_q1_use else sp["q1_test_idx"]
        al_idx = sp["alpaca_idx"][: self.n_alp_use] if self.n_alp_use else sp["alpaca_idx"]
        with ctx:
            for n in todo:
                t0 = time.time()
                if n == "q1":
                    r = L.eval_nll(core, tok, [(dt["te_I"][i], dt["te_N"][i], dt["te_O"][i]) for i in q1_idx], self.dev, self.d["eval_maxlen"])
                elif n == "alpaca":
                    with open(L._g("datasets--yahma--alpaca-cleaned/snapshots/*/alpaca_data_cleaned.json")) as f:
                        alp = json.load(f)
                    r = L.eval_nll(core, tok, [(alp[i]["instruction"], alp[i]["input"], alp[i]["output"]) for i in al_idx], self.dev, self.d["eval_maxlen"])
                elif n in D3.ACC:
                    items = L.build_gate_items(self.d["seed_eval"])[n]
                    if self.n_gate_items:
                        items = items[: self.n_gate_items]
                    c, pr = L.eval_mc(core, tok, items, self.dev)
                    r = dict(correct=c, pred=pr, acc=float(np.mean(c)), n=len(c))
                else:
                    rp = self.g["q5_decodings"]["rp" if n == "q5_rp" else "greedy"]
                    enc = [L.prompt_ids(tok, str(dt["te_I"][i])) for i in sp["q5_d3_idx"]]
                    gens = D3.generate(core, tok, enc, self.g["q5_cap"], rp, self.q5_bs, self.dev)
                    r = dict(max_new=self.g["q5_cap"], rep_penalty=rp, prompts_idx=sp["q5_d3_idx"], gens=gens, summary=D3.summarize(gens))
                r["_seconds"] = time.time() - t0
                self.jdump(r, os.path.join(ed, n + ".json"))
                self.log("eval", tag, n, f"{r['_seconds']:.0f}s")
        return 0

    # ---------------------------------------------------------------- verdict (CPU)
    def load_eval(self, tag, name, seed_dir=None):
        d = self.eval_dir(tag) if seed_dir is None else os.path.join(seed_dir, "eval", tag)
        return self.jmaybe(os.path.join(d, name + ".json"))

    def gate_vector(self, tag):
        v = {}
        for a in self.D3.ACC:
            r = self.load_eval(tag, a)
            if r is None:
                return None
            v[a] = r["acc"]
        r = self.load_eval(tag, "alpaca")
        if r is None:
            return None
        v["alpaca_nll"] = self.L.q1_scalar(r)
        return v

    def gate_intervals(self, tag):
        """Reported, not decisive: paired bootstrap 95% intervals of each accuracy drop (pp) and of the alpaca NLL rise."""
        np, L = self.np, self.L
        out = {}
        for a in self.D3.ACC:
            x, b = self.load_eval(tag, a), self.load_eval("base", a)
            if x and b:
                c1, c0 = np.array(x["correct"], float), np.array(b["correct"], float)
                idx = np.random.default_rng(0).integers(0, len(c1), size=(2000, len(c1)))
                d = (c1[idx].mean(1) - c0[idx].mean(1)) * 100
                out[a] = dict(point=float((c1.mean() - c0.mean()) * 100), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
        x, b = self.load_eval(tag, "alpaca"), self.load_eval("base", "alpaca")
        if x and b:
            bi = L.boot_idx(len(b["ok"]), 2000, 0); d = L.q1_boot(x, bi) - L.q1_boot(b, bi)
            out["alpaca_nll_rise"] = dict(point=L.q1_scalar(x) - L.q1_scalar(b), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
        return out

    def env_drift(self, base_q1):
        D3 = self.D3; why = []
        if base_q1 is not None and abs(base_q1 - D3.P3["d1_reference"]["q1_base"]) > 5e-4:
            why.append("base q1 differs from D1 by %.2e" % (base_q1 - D3.P3["d1_reference"]["q1_base"]))
        for a in D3.ACC:
            x = self.load_eval("base", a); y = self.jmaybe(os.path.join(D3.D1_RESULTS, "eval", "base", a + ".json"))
            if x and y and abs(sum(x["correct"]) - sum(y["correct"])) > 1:
                why.append(f"base {a} differs from D1 by {sum(x['correct']) - sum(y['correct'])} items")
        return why

    def cmd_verdict(self):
        L, D3, np = self.L, self.D3, self.np
        import d3_lock as K
        P3 = D3.P3
        pre = os.environ.get("D3_PREREG", os.path.join(D3.LINE, "prereg_d3.json"))
        out = dict(status="computed from files under " + self.out, prereg_status=P3["status"], prereg_sha256=K.sha_file(pre))
        base_q1 = self.load_eval("base", "q1"); base_gv = self.gate_vector("base")
        base_rp = self.load_eval("base", "q5_rp"); base_gr = self.load_eval("base", "q5_greedy")
        bq = P3["bootstrap"]["q1"]
        bidx = L.boot_idx(len(base_q1["ok"]), bq["B"], bq["seed"]) if base_q1 else None
        lo = lambda x: float(np.percentile(x, 2.5)); hi = lambda x: float(np.percentile(x, 97.5))
        if base_q1:
            out["base_q1"] = L.q1_scalar(base_q1); out["base_q1_minus_d1"] = out["base_q1"] - P3["d1_reference"]["q1_base"]
        drift = self.env_drift(out.get("base_q1"))
        out["env_drift"] = dict(flag=bool(drift), why=drift, note="if flagged, D1 reference numbers (0.0806, fit_ratio_A, a_vs_d1) are not comparable")
        out["base_rp"] = base_rp and base_rp["summary"]; out["base_greedy"] = base_gr and base_gr["summary"]
        cells = {}
        for arm in ("A", "B"):
            for ck in ("1M", "2M", "4M"):
                tag = f"{arm}_{ck}"; c = {}
                q1 = self.load_eval(tag, "q1")
                if q1 and base_q1:
                    gb = L.q1_boot(base_q1, bidx) - L.q1_boot(q1, bidx)
                    c.update(q1=L.q1_scalar(q1), gain=out["base_q1"] - L.q1_scalar(q1), gain_ci=[lo(gb), hi(gb)], _gb=gb)
                gv = self.gate_vector(tag)
                if gv and base_gv:
                    c["gates"] = gv; c["gate_pass"] = D3.gate_check_non_q5(gv, base_gv); c["gate_intervals"] = self.gate_intervals(tag)
                rp = self.load_eval(tag, "q5_rp"); gr = self.load_eval(tag, "q5_greedy")
                if rp and base_rp:
                    c["q5_gate"] = D3.q5_gate(rp["gens"], base_rp["gens"]); c["tier"] = c["q5_gate"]["tier"]; c["_rp"] = rp["gens"]
                if gr:
                    c["greedy"] = gr["summary"]; c["_gr"] = gr["gens"]
                    if base_gr:
                        c["greedy_vs_base_loop"] = D3.paired_count_diff([g["loop"] for g in gr["gens"]], [g["loop"] for g in base_gr["gens"]])
                meta = self.p("arms", arm, f"ckpt_{ck}", "meta.json")
                if os.path.exists(meta):
                    c["meta"] = self.jload(meta)
                if "q5_gate" in c and "gate_pass" in c and "gain_ci" in c:
                    c["status"] = D3.arm_status(c["q5_gate"], c["gate_pass"], c["gain_ci"][0])
                cells[tag] = c
        need = [base_q1, base_gv, base_rp] + [cells[t].get(k) for t in ("A_4M", "B_4M") for k in ("q5_gate", "gate_pass", "gain_ci")]
        complete = all(x is not None for x in need)
        sd_share = 0.0
        pb = self.jmaybe(self.p("plan_B.json"))
        if pb:
            sd_share = pb["sd_share_at_ckpt"]["4M"]; out["plan_B"] = {k: pb[k] for k in ("frac_eff", "kept_sd_tokens", "sd_share_at_ckpt", "total_steps", "n_sd_rows_used")}
        if "meta" in cells["B_4M"]:
            sd_share = cells["B_4M"]["meta"]["sd_share"]
        out["sd_share_4M"] = sd_share
        out["steps"] = {a: cells[f"{a}_4M"].get("meta", {}).get("total_steps") for a in ("A", "B")}
        a4, b4 = cells["A_4M"], cells["B_4M"]
        fit_ratio = a4["gain"] / P3["kill_lines_params"]["fit_ref_gain"] if "gain" in a4 else None
        out["fit_ratio_A"] = fit_ratio
        fz = fzg = None
        if a4.get("_rp") and b4.get("_rp"):
            fz = D3.factor_zone(a4["_rp"], b4["_rp"]); out["factor_test"] = fz
        if a4.get("_gr") and b4.get("_gr"):
            fzg = D3.factor_zone(a4["_gr"], b4["_gr"]); out["factor_greedy"] = fzg
        sec = {}
        if a4.get("_rp") and b4.get("_rp"):
            sec["rp_hit_4M"] = D3.paired_count_diff([g["hit_limit"] for g in a4["_rp"]], [g["hit_limit"] for g in b4["_rp"]])
        if cells["A_1M"].get("_rp") and cells["B_1M"].get("_rp"):
            sec["rp_loop_1M"] = D3.paired_count_diff([g["loop"] for g in cells["A_1M"]["_rp"]], [g["loop"] for g in cells["B_1M"]["_rp"]])
        anchor = None
        if "_gb" in a4 and "_gb" in b4:
            dd = a4["_gb"] - b4["_gb"]
            sec["q1_gain_A_minus_B_4M"] = dict(point=a4["gain"] - b4["gain"], ci=[lo(dd), hi(dd)])
            ac = b4["_gb"] - P3["kill_lines_params"]["anchor_cost_factor"] * a4["_gb"]
            anchor = dict(point=b4["gain"] - P3["kill_lines_params"]["anchor_cost_factor"] * a4["gain"], lo=lo(ac), hi=hi(ac))
        out["factor_secondary_no_rule"] = sec
        st_a, st_b = a4.get("status"), b4.get("status")
        label = D3.outcome_label(base_rp["summary"]["loop"] if base_rp else None, complete, sd_share, st_a, st_b,
                                 fz["zone"] if fz else None, fit_ratio)
        kills = None
        if complete and b4.get("q5_gate") and anchor and fit_ratio is not None:
            kills = D3.kill_lines(b4["q5_gate"]["loop"], anchor, fit_ratio)
            kills["d1_referenced_0.0403_reported_only"] = dict(threshold=0.5 * P3["kill_lines_params"]["fit_ref_gain"], gain_B=b4["gain"])
            if kills["KILL-ANCHOR-COST"] == "FIRES" and label.startswith(("BOTH-FIX", "B-FIXES-LOOPS", "B-PASS-FACTOR-UNRESOLVED")):
                label += "-COSTLY"
        out.update(outcome=label, status_A_4M=st_a, status_B_4M=st_b, tier_A_4M=a4.get("tier"), tier_B_4M=b4.get("tier"), kill_lines=kills,
                   seed2_triggered=D3.seed2_triggered(label))
        if label.startswith("NEITHER") and not label.startswith("NEITHER-UNDERFIT") and kills and kills["KILL-0.8B-RECIPE"] != "FIRES":
            out["next_step"] = P3["neither_next_step"]
        # ---- deliverable: 4M cells only (Fable fix 7)
        cand = [(t, cells[t]) for t in ("A_4M", "B_4M")]
        missing = [t for t, c in cand if "status" not in c]
        ok = [(t, c) for t, c in cand if c.get("status") == "PASS"]
        best = min(ok, key=lambda x: x[1]["q1"]) if ok else None
        if label == "INVALID-BASE":
            dv = "NO-VERDICT (INVALID-BASE)"
        elif missing:
            dv = "INCOMPLETE"
        else:
            dv = "PASS" if best else "FAIL"
        out.update(deliverable_verdict=dv, deliverable_best=best[0] if best else None, deliverable_tier=best[1]["tier"] if best else None,
                   deliverable_provisional=bool(best and best[1]["tier"] != "PASS-CONFIRMED"), deliverable_missing=missing)
        # ---- A vs D1 (recipe comparison only)
        avd = dict(note="recipe comparison only: A changes constant -> linear decay, truncation -> drop, EOS weight 1 -> 3 (peak LR equal); not a factor test",
                   comparable=not drift)
        d1q = self.jmaybe(os.path.join(D3.D1_RESULTS, "eval", "lr0.0001", "ckpt_4", "q1.json"))
        if "_gb" in a4 and d1q:
            gd1 = L.q1_boot(base_q1, bidx) - L.q1_boot(d1q, bidx); dd = a4["_gb"] - gd1
            avd["q1_gain_A4M_minus_D1_1e-4_4M"] = dict(point=a4["gain"] - (out["base_q1"] - L.q1_scalar(d1q)), ci=[lo(dd), hi(dd)])
        d1ref = self.load_eval("d1ref_4M", "q5_rp")
        if d1ref:
            avd["d1ref_rp"] = d1ref["summary"]
            if base_rp:
                avd["d1ref_rp_vs_base_loop"] = D3.paired_count_diff([g["loop"] for g in d1ref["gens"]], [g["loop"] for g in base_rp["gens"]])
            if a4.get("_rp"):
                avd["A4M_minus_d1ref_rp_loop"] = D3.paired_count_diff([g["loop"] for g in a4["_rp"]], [g["loop"] for g in d1ref["gens"]])
                avd["A4M_minus_d1ref_rp_hit"] = D3.paired_count_diff([g["hit_limit"] for g in a4["_rp"]], [g["hit_limit"] for g in d1ref["gens"]])
        out["a_vs_d1"] = avd
        # ---- predictions (40_ odds, ours) vs observed
        pr = {}
        if b4.get("q5_gate"): pr["P1"] = b4["q5_gate"]["loop"]["point_pass"]
        if b4.get("greedy"): pr["P2"] = b4["greedy"]["loop"] <= 40
        if "gain" in b4: pr["P3"] = b4["gain"] >= 0.7 * P3["d1_reference"]["q1_gain_lr1e-4_4M"]
        if a4.get("greedy") and out["base_greedy"]: pr["P4"] = a4["greedy"]["loop"] > 3 * out["base_greedy"]["loop"]
        if a4.get("q5_gate"): pr["P5"] = a4["q5_gate"]["loop"]["point_pass"]
        if "A4M_minus_d1ref_rp_hit" in avd: pr["P6"] = avd["A4M_minus_d1ref_rp_hit"]["point"] <= -3
        out["predictions_observed"] = pr
        out["cells"] = {t: {k: v for k, v in c.items() if not k.startswith("_")} for t, c in cells.items()}
        self.jdump(out, self.p("verdict.json"))
        print("D3 outcome", label, "| A", st_a, a4.get("tier"), "| B", st_b, b4.get("tier"), "| factor rp", fz and fz["zone"],
              "greedy", fzg and fzg["zone"], "| deliverable", dv, "| kills", kills and {k: kills[k] for k in ("KILL-0.8B-RECIPE", "KILL-ANCHOR-COST")},
              "| seed2", out["seed2_triggered"])
        return 0

    def cmd_verdict2(self):
        """Chain 3: replication rule (prereg_d3 seed2.rule)."""
        D3, L, np = self.D3, self.L, self.np
        v1 = self.jload(self.r("verdict.json"))
        flags = {}
        for key, d in (("A1", self.root), ("B1", self.root), ("A2", self.out), ("B2", self.out)):
            r = self.load_eval(key[0] + "_4M", "q5_rp", seed_dir=d)
            if r is None:
                raise Pre(f"missing {key} 4M q5_rp")
            flags[key] = [g["loop"] for g in r["gens"]]
        fz = v1.get("factor_test") or {}
        sign1 = 1 if fz.get("zone") == "B-BETTER" else (-1 if fz.get("zone") == "A-BETTER" else (1 if fz.get("point", 0) >= 0 else -1))
        rep = D3.replication(flags["A1"], flags["B1"], flags["A2"], flags["B2"], sign1)
        out = dict(seed1_outcome=v1["outcome"], sign1=sign1, **rep)
        base_q1 = self.load_eval("base", "q1")
        if base_q1:
            for arm in ("A", "B"):
                q = self.load_eval(f"{arm}_4M", "q1", seed_dir=self.out)
                if q:
                    out[f"gain_{arm}_seed2"] = L.q1_scalar(base_q1) - L.q1_scalar(q)
        lab = v1["outcome"]
        if "-1SEED" in lab:
            out["outcome_after_seed2"] = lab.replace("-1SEED", "-2SEED") if rep["replicated"] else lab + "-NOT-REPLICATED"
        else:
            out["outcome_after_seed2"] = lab + ("-FACTOR-REPLICATED" if rep["replicated"] else "-FACTOR-NOT-REPLICATED")
        self.jdump(out, self.p("verdict_seed2.json")); print("seed 2:", out)
        return 0

    # ---------------------------------------------------------------- ship (GPU, only on deliverable PASS)
    def cmd_ship(self):
        L, D3, torch, dt = self.L, self.D3, self.torch, self.data
        v = self.jload(self.p("verdict.json"))
        if v["deliverable_verdict"] != "PASS":
            print("deliverable", v["deliverable_verdict"], "- nothing shipped"); return 0
        if os.path.exists(self.p("ship.json")):
            print("already shipped"); return 0
        arm, ck = v["deliverable_best"].split("_")
        outd = self.p("model_best"); tok = self.tok
        pm = self.new_model(); self.load_lora(pm, self.p("arms", arm, f"ckpt_{ck}", "adapter.pt"))
        merged = pm.merge_and_unload().eval()
        merged.save_pretrained(outd); tok.save_pretrained(outd)
        D3.write_generation_config(outd)            # export fix: AFTER save_pretrained
        from transformers import AutoModelForCausalLM, GenerationConfig
        gc = GenerationConfig.from_pretrained(outd)
        m2 = AutoModelForCausalLM.from_pretrained(outd, dtype=torch.bfloat16 if "cuda" in self.dev else torch.float32).to(self.dev).eval()
        sp = self.jload(self.r("split.json"))
        q1_idx = sp["q1_test_idx"][: self.n_q1_use] if self.n_q1_use else sp["q1_test_idx"]
        r = L.eval_nll(m2, tok, [(dt["te_I"][i], dt["te_N"][i], dt["te_O"][i]) for i in q1_idx], self.dev, self.d["eval_maxlen"])
        q = L.q1_scalar(r); q_ref = v["cells"][v["deliverable_best"]]["q1"]
        # bare-generate export check (Fable fix 5): NO eos kwarg on purpose; batch size 1 so there is no padding
        enc = [L.prompt_ids(tok, str(dt["te_I"][i])) for i in sp["q5_d3_idx"][:5]]
        cap = 16 if self.a.smoke else gc.max_new_tokens   # smoke only: the tiny random model never emits EOS
        checks = []
        for e in enc:
            ids = torch.tensor([e], device=self.dev)
            o = m2.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=cap)  # bare-generate export check
            checks.append(D3.export_stop_check(o[0, len(e):].tolist(), cap))
        ok = list(gc.eos_token_id) == D3.EOS_IDS and all(c in ("stopped", "hit_cap") for c in checks)
        info = dict(cell=v["deliverable_best"], tier=v["deliverable_tier"], provisional=v["deliverable_provisional"],
                    provisional_note="PASS-POINT ship: any claim that loops are removed needs PASS-CONFIRMED or seed-2 replication" if v["deliverable_provisional"] else None,
                    q1_unmerged=q_ref, q1_merged=q, abs_diff=abs(q - q_ref), q1_flag=abs(q - q_ref) > 1e-3,
                    generation_config_eos=list(gc.eos_token_id), bare_generate=checks, eos_export_ok=bool(ok), path=outd)
        self.jdump(info, self.p("ship.json")); print(info)
        return 0 if ok else 4


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Pre as e:
        print("precondition:", e, file=sys.stderr); sys.exit(3)
