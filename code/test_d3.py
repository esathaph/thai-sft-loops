"""CPU unit tests for LOCAL-FT D3 (DRAFT). run: cd scripts; /home/user/flyproj/.venv/bin/python -m unittest test_d3
Covers: prereg constants, fresh-q5 / self-distillation disjointness on the real data, hygiene, mixing, LR schedule, EOS-weighted loss,
explicit-EOS generation + export config (the eos fix), SD filters, three-zone q5 gate, factor zones, outcome labels, kill lines,
a CLI parse test of every driver call path, and the driver's cap/STOP/exit-code/resume/recovery logic (dry mode: no GPU, no real locks).
The end-to-end tiny-model smoke of every d3_run command is slower (~1 min) and runs only with D3_SMOKE_TEST=1."""
import os, sys, json, re, subprocess, tempfile, unittest, glob, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["LOCALFT_CPU"] = "1"
import numpy as np, torch
import torch.nn.functional as F
import ft_lib as L
import d3_lib as D3
import d3_run

torch.set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.join(HERE, "queue_d3.sh")
TOK = L.load_tok(L.PREREG["base"])
_TR, _TE = L.load_wangchan()
DT = dict(tr_I=_TR.Instruction.tolist(), tr_N=_TR.Input.tolist(), te_I=_TE.Instruction.tolist(), te_N=_TE.Input.tolist())
D1SP = D3.d1_split()


def tiny_model():
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    cfg = AutoConfig.from_pretrained(L.PREREG["base"]).text_config
    cfg.hidden_size = 64; cfg.intermediate_size = 128; cfg.num_hidden_layers = 4
    cfg.layer_types = ["linear_attention"] * 3 + ["full_attention"]
    cfg.num_attention_heads = 2; cfg.num_key_value_heads = 1; cfg.head_dim = 32
    cfg.linear_num_key_heads = 2; cfg.linear_num_value_heads = 2; cfg.linear_key_head_dim = 16; cfg.linear_value_head_dim = 16
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(cfg).float().eval()


def G(loop=False, hit=False, thai=0.9, n=300):
    return dict(loop=loop, hit_limit=hit, thai_ratio=thai, n_new=n, tail_repeat=False)


def gens(n_loop, n_hit=0, thai=0.9, n=200, offset=0):
    return [G(loop=offset <= i < offset + n_loop, hit=i < n_hit, thai=thai) for i in range(n)]


class Constants(unittest.TestCase):
    def test_prereg_and_tokenizer(self):
        P3 = D3.P3
        self.assertTrue(P3["status"].startswith(("DRAFT", "THRESHOLD-LOCKED", "FROZEN")))
        self.assertEqual(D3.EOS_IDS, [248046, 248044])
        D3.check_tok(TOK)
        from transformers import AutoConfig
        self.assertEqual(AutoConfig.from_pretrained(L.PREREG["base"]).text_config.eos_token_id, 248044)   # the pitfall the fix addresses
        T = P3["training"]
        self.assertEqual((T["peak_lr"], T["eos_weight"], T["checkpoints_M_tokens"], T["gate_checkpoints_M_tokens"]), (1e-4, 3.0, [1, 2, 4], [1, 4]))
        self.assertEqual(T["state_save_every_steps"], 100)
        self.assertEqual((T["micro_budget_padded_tokens"] * T["micro_batches_per_step"]), 4096)                 # = D1 padded tokens per step
        g = P3["gates"]
        self.assertEqual((g["q5_loop_max_rise_count"], g["q5_hit_max_rise_count"], g["q5_thai_ratio_max_drop"]), (5, 5, 0.05))
        self.assertEqual((P3["generation"]["q5_cap"], P3["generation"]["q5_decodings"]["rp"], P3["generation"]["q5_gated_decoding"]), (1024, 1.1, "rp"))
        self.assertEqual(L.PREREG["gates"]["accuracy_drop_max_pp"], 3.0)                                       # non-q5 gates unchanged
        self.assertAlmostEqual(P3["d1_reference"]["q1_gain_lr1e-4_4M"], 0.08060435771518659)
        sc = os.path.join(D3.D1_RESULTS, "score.json")
        if os.path.exists(sc):
            self.assertAlmostEqual(json.load(open(sc))["per_arm"]["lr0.0001"]["4"]["gain"], P3["d1_reference"]["q1_gain_lr1e-4_4M"], places=12)

    def test_deviation_d3_memory_cap_and_bs(self):   # DEVIATIONS.md D3 (WSL oversubscription killed sdgen1 at bs 50)
        P3 = D3.P3
        self.assertEqual(P3["self_distillation"]["batch_size"], 25); self.assertEqual(P3["generation"]["q5_batch_size"], 25)
        self.assertEqual(P3["generation"]["cuda_memory_fraction"], 0.92)
        dev = [d for d in P3.get("deviations", []) if d["id"] == "D3"]
        self.assertEqual(len(dev), 1); self.assertNotEqual(dev[0]["locked_sha256_old"], dev[0]["locked_sha256_new"])
        self.assertEqual(dev[0]["locked_sha256_new"], P3["deviations"][-1]["locked_sha256_old"] if P3["deviations"][-1]["id"] != "D3" else P3["locked_sha256"])
        calls = []

        class FakeCuda:
            def set_per_process_memory_fraction(self, f, d): calls.append((f, d))

        class FakeTorch:
            cuda = FakeCuda(); device = staticmethod(torch.device)
        self.assertIsNone(D3.cap_cuda_memory("cpu", FakeTorch)); self.assertEqual(calls, [])
        self.assertEqual(D3.cap_cuda_memory("cuda", FakeTorch), 0.92); self.assertEqual(D3.cap_cuda_memory("cuda:1", FakeTorch), 0.92)
        self.assertEqual(calls, [(0.92, 0), (0.92, 1)])
        src = open(os.path.join(HERE, "d3_run.py")).read()
        nm = src[src.index("    def new_model(self):"): src.index("    def load_lora(self")]
        self.assertLess(nm.index("cap_cuda_memory(self.dev)"), nm.index("from_pretrained"))   # cap before any CUDA allocation
        self.assertEqual(src.count("def new_model"), 1); self.assertNotIn("from_pretrained(self.L.PREREG", src.replace(nm, ""))  # ship reload happens after new_model() in the same process

    def test_d1_split_reproduced(self):
        f = os.path.join(D3.D1_RESULTS, "split.json")
        if os.path.exists(f):
            r = json.load(open(f))
            for k in ("train_order", "q1_test_idx", "q5_test_idx", "alpaca_idx"):
                self.assertEqual(r[k], D1SP[k], k)


class Disjoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = D3.P3["data"]
        cls.q5 = D3.make_q5_d3(DT["tr_I"], DT["te_I"], DT["te_N"], D1SP, d["n_q5_d3"], d["seed_q5_d3"])
        f = lambda r: len(L.prompt_ids(TOK, L.user_text(DT["tr_I"][r], DT["tr_N"][r])))
        cls.pool = D3.make_sd_pool(f, DT["tr_I"], DT["tr_N"], DT["te_I"], D1SP["train_order"], d["pool_start_position"],
                                   d["sd_max_prompt_tokens"], d["n_sd_pool"], d["seed_sd_pool"])
        cls.pool50 = D3.make_sd_pool(f, DT["tr_I"], DT["tr_N"], DT["te_I"], D1SP["train_order"], d["pool_start_position"],
                                     d["sd_max_prompt_tokens"], 50, d["seed_sd_pool"])

    def test_q5_d3_fresh(self):
        q5 = self.q5; n = D3.norm
        self.assertEqual(len(q5), 200); self.assertEqual(len(set(q5)), 200)
        self.assertFalse(set(q5) & set(D1SP["q5_test_idx"])); self.assertFalse(set(q5) & set(D1SP["q1_test_idx"]))
        txt = [n(DT["te_I"][i]) for i in q5]
        self.assertEqual(len(set(txt)), 200)
        self.assertFalse(set(txt) & {n(DT["te_I"][i]) for i in D1SP["q5_test_idx"] + D1SP["q1_test_idx"]})
        self.assertFalse(set(txt) & {n(x) for x in DT["tr_I"]})                      # no training prompt text (train split)
        self.assertTrue(all(D3.q5_like(DT["te_I"][i], DT["te_N"][i]) for i in q5))
        d = D3.P3["data"]
        self.assertEqual(q5, D3.make_q5_d3(DT["tr_I"], DT["te_I"], DT["te_N"], D1SP, d["n_q5_d3"], d["seed_q5_d3"]))   # deterministic

    def test_sd_pool_disjoint(self):
        n = D3.norm; start = D3.P3["data"]["pool_start_position"]
        pool = self.pool
        self.assertEqual(len(pool), 2500); self.assertEqual(self.pool50, pool[:50])       # prefix property
        pos = {r: k for k, r in enumerate(D1SP["train_order"])}
        self.assertTrue(all(pos[r] >= start for r in pool))                                # never reachable by the A/B plans (asserted at runtime too)
        test_txt = {n(x) for x in DT["te_I"]}
        self.assertFalse({n(DT["tr_I"][r]) for r in pool} & test_txt)                      # disjoint from q1, D1 q5, D3 q5 texts
        self.assertFalse({n(DT["tr_I"][r]) for r in pool} & {n(DT["te_I"][i]) for i in self.q5})
        prefix_user = {n(L.user_text(DT["tr_I"][r], DT["tr_N"][r])) for r in D1SP["train_order"][:start]}
        self.assertFalse({n(L.user_text(DT["tr_I"][r], DT["tr_N"][r])) for r in pool} & prefix_user)
        self.assertEqual(len({n(L.user_text(DT["tr_I"][r], DT["tr_N"][r])) for r in pool}), 2500)

    def test_frozen_draw_sha(self):   # Fable fix 9: the previewed draws are the frozen ones
        import d3_lock as K
        fd = D3.P3["frozen_draws"]
        self.assertEqual(K.list_sha(sorted(self.q5)), fd["q5_d3_idx_sorted_sha256"])
        self.assertEqual(K.list_sha(self.pool), fd["sd_pool_in_pool_order_sha256"])


class Recipe(unittest.TestCase):
    ROWS = [("จงอธิบายเศรษฐกิจไทย", None, "เศรษฐกิจไทยขึ้นกับการส่งออกและการท่องเที่ยว"), ("Translate to Thai", "Hello world", "สวัสดีชาวโลก"),
            ("เขียนบทกวีสั้น ๆ", float("nan"), "ฟ้าใสใจสบาย " * 30)]

    def test_hygiene(self):
        for a, b, c in self.ROWS:
            self.assertEqual(D3.enc_hyg(TOK, a, b, c, 4096), L.encode_row(TOK, a, b, c, 4096))
        self.assertIsNone(D3.enc_hyg(TOK, "สวัสดี", None, "ก" * 5000, 64))                  # D1 would cut the tail; D3 drops the row
        self.assertEqual(len(L.encode_row(TOK, "สวัสดี", None, "ก" * 5000, 64)[0]), 64)
        self.assertIsNone(D3.enc_hyg(TOK, "ข" * 500, None, "x", 20))
        ids, n = D3.enc_hyg(TOK, self.ROWS[0][0], None, self.ROWS[0][2], 4096)
        self.assertEqual(ids[-1], D3.IM_END)

    def test_interleave(self):
        lens = {i: 300 + (i * 37) % 400 for i in range(300)}; lens.update({1000 + j: 600 + (j * 53) % 300 for j in range(40)})
        w = list(range(300)); s = [1000 + j for j in range(40)]
        o = D3.interleave(w, s, lambda i: lens[i], 0.25)
        self.assertEqual(sorted(o), sorted(w + s)); self.assertEqual([i for i in o if i < 1000], w); self.assertEqual([i for i in o if i >= 1000], s)
        ts = tt = 0
        for i in o:
            tt += lens[i]; ts += lens[i] if i >= 1000 else 0
            self.assertLessEqual(ts, 0.25 * tt + 1e-9)                                     # share never exceeds 25% at any prefix
        cut = o.index(s[-1]) + 1; pre = o[:cut]
        share = sum(lens[i] for i in pre if i >= 1000) / sum(lens[i] for i in pre)
        self.assertGreater(share, 0.24)                                                    # and is ~25% while SD rows last
        self.assertEqual(D3.interleave(w, [], lambda i: lens[i], 0.25), w)

    def test_frac_eff_spreads_shortfall(self):   # Fable fix 6
        self.assertEqual(D3.frac_eff(2_000_000, 4_020_000), 0.25)
        self.assertAlmostEqual(D3.frac_eff(804_000, 4_020_000), 0.2)
        lens = {i: 400 for i in range(1000)}; lens.update({10_000 + j: 600 for j in range(50)})    # 30k SD tokens for a 200k plan (15% < 25%)
        w = list(range(1000)); s_ = [10_000 + j for j in range(50)]
        fe = D3.frac_eff(30_000, 200_000); self.assertAlmostEqual(fe, 0.15); o = D3.interleave(w, s_, lambda i: lens[i], fe)
        cum, sd_last_quarter, tot = 0, 0, 0
        for i in o:
            tot += lens[i]
            if tot > 150_000 and tot <= 200_000 and i >= 10_000:
                sd_last_quarter += lens[i]
        self.assertGreater(sd_last_quarter, 0.10 * 50_000)        # SD rows still present in the last quarter (about 15%)
        o2 = D3.interleave(w, s_, lambda i: lens[i], 0.25); tot = 0; late = 0
        for i in o2:
            tot += lens[i]
            if 150_000 < tot <= 200_000 and i >= 10_000:
                late += lens[i]
        self.assertEqual(late, 0)                                 # without frac_eff the dose is front-loaded

    def test_steps_and_lr(self):
        plan = [[0], [1], [2], [3], [4], [5], [6]]; lens = {i: 400_000 for i in range(7)}
        steps, cum = D3.plan_steps(plan, lambda i: lens[i], 2)
        self.assertEqual(cum, [800_000, 1_600_000, 2_400_000, 2_800_000])
        self.assertEqual(D3.ckpt_steps(cum, [1, 2]), [2, 3])
        with self.assertRaises(AssertionError):
            D3.ckpt_steps(cum, [4])
        pk, W, T = 1e-4, 20, 1310
        lr = [D3.lr_at(s, pk, W, T) for s in range(T + 1)]
        self.assertAlmostEqual(lr[0], pk / 20); self.assertAlmostEqual(lr[19], pk); self.assertAlmostEqual(lr[20], pk)
        self.assertTrue(all(lr[k] >= lr[k + 1] for k in range(20, T)))
        self.assertGreater(lr[T - 1], 0); self.assertEqual(lr[T], 0.0)

    def test_eos_weighted_loss(self):
        m = tiny_model()
        items = [L.encode_row(TOK, *r, 300) for r in self.ROWS]
        ids, att, lab, _ = L.collate(items, TOK.pad_token_id)
        for w_eos in (1.0, 3.0):
            Wm = D3.weight_matrix(items, ids.shape[1], w_eos)
            v, w = D3.weighted_nll(m, ids, att, lab, Wm, grad=False)
            tot = D3.step_weight_total([items], w_eos)
            self.assertAlmostEqual(float(w.sum()), tot, places=4)
            with torch.no_grad():
                lg = m(input_ids=ids, attention_mask=att).logits.float()
            y = lab[:, 1:]; ce = F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), y.reshape(-1), ignore_index=-100, reduction="none").view(y.shape)
            wref = torch.where(y == D3.IM_END, torch.full_like(ce, w_eos), torch.ones_like(ce)) * (y != -100)
            ref = float((ce * wref).sum() / wref.sum())
            self.assertAlmostEqual(float((v * w).sum() / tot), ref, places=4)
            if w_eos == 1.0:
                self.assertAlmostEqual(float((v * w).sum() / tot), float(v.sum() / (lab != -100).sum()), places=5)   # = D1 loss
            # weights > 1 sit exactly on the <|im_end|> labels, one per row
            m_ = y != -100
            self.assertTrue(torch.equal(w > 1, (y[m_] == D3.IM_END) & torch.tensor(w_eos > 1)))
            self.assertEqual(int((y[m_] == D3.IM_END).sum()), len(items))


class DeviationD4(unittest.TestCase):
    def test_loss_chunk_invariance_values_and_grads(self):
        """Deviation D4: chunk 256 (and any chunk) gives the same per-token losses and the same gradients as ft_lib's 1024."""
        self.assertEqual(D3.P3["training"]["loss_chunk_tokens"], 256)
        rows = Recipe.ROWS
        items = [L.encode_row(TOK, *r, 300) for r in rows]
        ids, att, lab, _ = L.collate(items, TOK.pad_token_id)
        Wm = D3.weight_matrix(items, ids.shape[1], 3.0); tot = D3.step_weight_total([items], 3.0)
        out = {}
        for ch in (None, 7, 1024):
            m = tiny_model().train()
            for q in m.parameters():
                q.requires_grad_(False)
            tgt = m.model.layers[3].mlp.down_proj.weight; tgt.requires_grad_(True)     # stand-in for a LoRA parameter; lm_head frozen as in D3
            v, w = D3.weighted_nll(m, ids, att, lab, Wm, grad=True, chunk=ch)
            ((v * w).sum() / tot).backward()
            out[ch] = (v.detach().clone(), tgt.grad.detach().clone())
        for ch in (7, 1024):
            self.assertTrue(torch.allclose(out[None][0], out[ch][0], atol=1e-5))
            self.assertTrue(torch.allclose(out[None][1], out[ch][1], atol=1e-6, rtol=1e-4))

    def test_train_uses_prereg_chunk_and_cap_kept(self):
        src = open(os.path.join(HERE, "d3_run.py")).read()
        self.assertIn("D3.weighted_nll(core, ids, att, lab, Wm, grad=True)", src)      # default chunk = prereg loss_chunk_tokens
        self.assertIn("self.D3.cap_cuda_memory(self.dev)", src)                         # the 0.92 cap stays for every GPU process
        dev = [d for d in D3.P3["deviations"] if d["id"] == "D4"]
        self.assertEqual(len(dev), 1); self.assertEqual(D3.P3["locked_sha256"], dev[0]["locked_sha256_new"])


class EosFix(unittest.TestCase):
    def test_generate_passes_eos_explicitly(self):
        calls = []

        class Mock:
            def eval(self): return self
            def generate(self, input_ids, attention_mask, max_new_tokens, **kw):
                calls.append(dict(kw, max_new_tokens=max_new_tokens, B=input_ids.shape[0]))
                tail = [[5, 6, 248046, 7, 8][: max_new_tokens]] * input_ids.shape[0]
                return torch.cat([input_ids, torch.tensor(tail)], 1)
        enc = [[1, 2, 3], [1, 2], [1, 2, 3, 4]]
        r = D3.generate(Mock(), TOK, enc, 5, 1.1, 2, "cpu")
        self.assertTrue(all(c["eos_token_id"] == [248046, 248044] and c["do_sample"] is False and c["repetition_penalty"] == 1.1 for c in calls))
        self.assertEqual([x["ids"] for x in r], [[5, 6]] * 3); self.assertFalse(any(x["hit_limit"] for x in r))
        calls.clear(); D3.generate(Mock(), TOK, enc, 5, 1.0, 25, "cpu")
        self.assertNotIn("repetition_penalty", calls[0]); self.assertEqual(calls[0]["B"], 3)
        calls.clear(); D3.generate(Mock(), TOK, enc, None, 1.1, 1, "cpu", cap_fn=D3.sd_cap_fn(10))
        self.assertEqual(sorted(c["max_new_tokens"] for c in calls), [6, 7, 8])                # 10 - longest prompt per batch
        r = D3.generate(Mock(), TOK, [[1] * 9], None, 1.1, 1, "cpu", cap_fn=D3.sd_cap_fn(10))
        self.assertTrue(r[0]["hit_limit"])                                                    # cap 1 -> no EOS -> hit

    def test_explicit_eos_stops_where_bare_generate_does_not(self):
        m = tiny_model()
        boost = torch.zeros(m.config.vocab_size); boost[248046] = 1e4
        h = m.lm_head.register_forward_hook(lambda mod, i, o: o + boost)                         # the model always wants <|im_end|>
        try:
            enc = [L.prompt_ids(TOK, "สวัสดี")]
            r = D3.generate(m, TOK, enc, 6, 1.0, 1, "cpu")
            self.assertEqual((r[0]["n_new"], r[0]["hit_limit"]), (0, False))                   # stops at <|im_end|>
            self.assertEqual(m.generation_config.eos_token_id, 248044)
            ids = torch.tensor(enc)
            o = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=6, do_sample=False)  # bare-generate export check (pitfall demo)
            self.assertEqual(o.shape[1] - ids.shape[1], 6)                                     # bare generate ignores <|im_end|> and runs to the cap
            self.assertEqual(D3.export_stop_check(o[0, ids.shape[1]:].tolist(), 6), "past_eos")  # fix 5: detected (the old any() check said True)
            with tempfile.TemporaryDirectory() as d:
                D3.write_generation_config(d)
                from transformers import GenerationConfig
                m.generation_config = GenerationConfig.from_pretrained(d)
            o = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=6)  # bare-generate export check (with exported config)
            self.assertEqual(o.shape[1] - ids.shape[1], 1)                                     # exported config stops after <|im_end|>
            self.assertEqual(D3.export_stop_check(o[0, ids.shape[1]:].tolist(), 6), "stopped")
        finally:
            h.remove()

    def test_export_stop_check(self):
        f = D3.export_stop_check
        self.assertEqual(f([5, 6, 248046], 10), "stopped"); self.assertEqual(f([5, 248044], 10), "stopped")
        self.assertEqual(f([5, 248046, 7], 10), "past_eos"); self.assertEqual(f([248046] * 4, 4), "past_eos")
        self.assertEqual(f([5] * 10, 10), "hit_cap"); self.assertEqual(f([5] * 3, 10), "short_no_eos")

    def test_write_generation_config(self):
        from transformers import GenerationConfig
        with tempfile.TemporaryDirectory() as d:
            m = tiny_model(); m.save_pretrained(d)
            self.assertEqual(GenerationConfig.from_pretrained(d).eos_token_id, 248044)          # what save_pretrained alone would ship
            D3.write_generation_config(d)
            g = GenerationConfig.from_pretrained(d)
            self.assertEqual((list(g.eos_token_id), g.pad_token_id, g.do_sample, g.repetition_penalty, g.max_new_tokens), ([248046, 248044], 248044, False, 1.1, 1024))

    def test_every_generate_call_passes_eos(self):
        for f in glob.glob(os.path.join(HERE, "d3_*.py")):
            src = open(f).read()
            for mt in re.finditer(r"(?<!D3)\.generate\(", src):   # model.generate calls (D3.generate is our wrapper)
                window = src[mt.start(): mt.start() + 400]
                call = window[: window.find(")\n") + 1] if ")\n" in window else window
                full_line = src[src.rfind("\n", 0, mt.start()) + 1: src.find("\n", mt.end())]
                self.assertTrue("eos_token_id=" in call or "bare-generate export check" in full_line, (f, call[:120]))


class Filters(unittest.TestCase):
    def g(self, **kw):
        d = dict(hit_limit=False, loop=False, tail_repeat=False, n_new=300, text="คำตอบภาษาไทย", thai_ratio=1.0); d.update(kw); return d

    def test_sd_filter_order(self):
        self.assertIsNone(D3.sd_filter(self.g(), "อ้างอิง", 50, 300))
        self.assertEqual(D3.sd_filter(self.g(hit_limit=True, loop=True), "x", 50, 300), "F1_hit")
        self.assertEqual(D3.sd_filter(self.g(loop=True), "x", 50, 300), "F2_loop")
        self.assertEqual(D3.sd_filter(self.g(tail_repeat=True), "x", 50, 300), "F3_tail_repeat")
        self.assertEqual(D3.sd_filter(self.g(n_new=7), "x", 50, 7), "F4_short")
        self.assertEqual(D3.sd_filter(self.g(text="<think>x"), "x", 50, 300), "F5_tags")
        self.assertEqual(D3.sd_filter(self.g(thai_ratio=0.1), "ภาษาไทยล้วน", 50, 300), "F6_language")
        self.assertIsNone(D3.sd_filter(self.g(thai_ratio=0.1), "English reference", 50, 300))      # English task: English answer kept
        self.assertEqual(D3.sd_filter(self.g(), "x", 50, 974), "F7_hygiene")                        # 50 + 974 + 1 > 1024
        self.assertIsNone(D3.sd_filter(self.g(), "x", 50, 973))
        self.assertTrue(D3.tail_repeat([1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 3)); self.assertFalse(D3.tail_repeat(list(range(40))))


class Gates(unittest.TestCase):
    def test_q5_point_rule_with_tiers(self):   # Fable fix 1
        b = gens(0, 8)
        z = D3.q5_gate(gens(0, 8), b); self.assertTrue(z["point_pass"]); self.assertEqual(z["tier"], "PASS-CONFIRMED")
        z = D3.q5_gate(gens(5, 8), b); self.assertTrue(z["point_pass"]); self.assertEqual(z["tier"], "PASS-POINT")        # +5 passes (D2)
        z = D3.q5_gate(gens(6, 8), b); self.assertFalse(z["point_pass"]); self.assertEqual(z["tier"], "FAIL-POINT")
        z = D3.q5_gate(gens(30, 8), b); self.assertFalse(z["point_pass"]); self.assertEqual(z["tier"], "FAIL-CONFIRMED")
        z = D3.q5_gate(gens(0, 13), b); self.assertTrue(z["point_pass"])                                                # hit +5 passes
        z = D3.q5_gate(gens(0, 14), b); self.assertFalse(z["point_pass"])
        z = D3.q5_gate(gens(0, 8, thai=0.80), gens(0, 8, thai=0.90)); self.assertFalse(z["point_pass"]); self.assertEqual(z["tier"], "FAIL-POINT")
        z = D3.q5_gate(gens(0, 8, thai=0.85), gens(0, 8, thai=0.90)); self.assertTrue(z["point_pass"])
        self.assertEqual(D3.zone_upper_line(0, 5, 5), "PASS"); self.assertEqual(D3.zone_upper_line(5.5, 9, 5), "FAIL"); self.assertEqual(D3.zone_upper_line(5, 9, 5), "INCONCLUSIVE")

    def test_paired_bootstrap_deterministic(self):
        x = [1] * 20 + [0] * 180; y = [0] * 200
        a, b = D3.paired_count_diff(x, y), D3.paired_count_diff(x, y)
        self.assertEqual(a, b); self.assertEqual(a["point"], 20); self.assertLess(a["lo"], 20); self.assertGreater(a["hi"], 20)

    def test_factor_zone(self):
        self.assertEqual(D3.factor_zone(gens(40), gens(5))["zone"], "B-BETTER")
        self.assertEqual(D3.factor_zone(gens(5), gens(40))["zone"], "A-BETTER")
        z = D3.factor_zone(gens(3), gens(3)); self.assertEqual(z["zone"], "INCONCLUSIVE"); self.assertTrue(z["equivalent"])
        z = D3.factor_zone(gens(20), gens(20, offset=100)); self.assertEqual(z["zone"], "INCONCLUSIVE"); self.assertFalse(z["equivalent"])   # disjoint sets: wide interval

    def test_arm_status_and_labels(self):
        ok = {k: True for k in D3.ACC + ["alpaca_nll"]}; bad = dict(ok, mmlu_1000=False)
        P, Fq = dict(point_pass=True), dict(point_pass=False)
        self.assertEqual(D3.arm_status(P, ok, 0.05), "PASS"); self.assertEqual(D3.arm_status(P, bad, 0.05), "FAIL")
        self.assertEqual(D3.arm_status(P, ok, 0.0), "FAIL"); self.assertEqual(D3.arm_status(Fq, ok, 0.05), "FAIL")
        lab = D3.outcome_label
        self.assertEqual(lab(21, False, 0.25, "PASS", "PASS", "B-BETTER"), "INVALID-BASE")
        self.assertEqual(lab(0, False, 0.25, "PASS", "PASS", None), "INCOMPLETE")
        self.assertEqual(lab(0, True, 0.10, "PASS", "PASS", None), "INVALID-DOSE")
        self.assertEqual(lab(0, True, 0.25, "PASS", "PASS", "INCONCLUSIVE"), "BOTH-FIX")
        self.assertEqual(lab(0, True, 0.25, "FAIL", "PASS", "B-BETTER"), "B-FIXES-LOOPS-1SEED")
        self.assertEqual(lab(0, True, 0.25, "FAIL", "PASS", "INCONCLUSIVE"), "B-PASS-FACTOR-UNRESOLVED")
        self.assertEqual(lab(0, True, 0.25, "PASS", "FAIL", "A-BETTER"), "A-ONLY-SD-HURTS-1SEED")
        self.assertEqual(lab(0, True, 0.25, "PASS", "FAIL", "INCONCLUSIVE"), "A-PASS-FACTOR-UNRESOLVED")     # fix 4: B merely missed
        self.assertEqual(lab(0, True, 0.25, "FAIL", "FAIL", "B-BETTER", 0.9), "NEITHER")
        self.assertEqual(lab(0, True, 0.25, "FAIL", "FAIL", "B-BETTER", 0.80), "NEITHER-UNDERFIT")           # fix 3 guard
        self.assertEqual(lab(20, True, 0.25, "FAIL", "FAIL", None, 0.9), "NEITHER")                           # 20 is still a valid base
        for l, t in (("B-FIXES-LOOPS-1SEED", True), ("A-ONLY-SD-HURTS-1SEED-COSTLY", True), ("B-PASS-FACTOR-UNRESOLVED", True),
                     ("A-PASS-FACTOR-UNRESOLVED", True), ("BOTH-FIX", False), ("NEITHER", False), ("NEITHER-UNDERFIT", False), ("INCOMPLETE", False)):
            self.assertEqual(D3.seed2_triggered(l), t, l)

    def test_kill_lines(self):   # Fable fix 3
        k = D3.kill_lines(dict(point=30, lo=20, hi=40), dict(point=0.01, lo=0.005, hi=0.015), 0.9)
        self.assertEqual((k["KILL-0.8B-RECIPE"], k["KILL-ANCHOR-COST"]), ("FIRES", "DOES NOT FIRE"))
        k = D3.kill_lines(dict(point=30, lo=20, hi=40), dict(point=-0.01, lo=-0.015, hi=-0.005), 0.80)
        self.assertEqual((k["KILL-0.8B-RECIPE"], k["KILL-ANCHOR-COST"]), ("SUPPRESSED-UNDERFIT", "FIRES"))
        k = D3.kill_lines(dict(point=17, lo=12, hi=22), dict(point=-0.002, lo=-0.006, hi=0.002), 0.9)
        self.assertEqual((k["KILL-0.8B-RECIPE"], k["KILL-ANCHOR-COST"]), ("KILL-INCONCLUSIVE", "INCONCLUSIVE"))
        k = D3.kill_lines(dict(point=3, lo=0, hi=7), dict(point=0.02, lo=0.01, hi=0.03), 0.9)
        self.assertEqual((k["KILL-0.8B-RECIPE"], k["KILL-ANCHOR-COST"]), ("DOES NOT FIRE", "DOES NOT FIRE"))

    def test_replication_rule(self):   # Fable fix 8
        a1 = [1] * 16 + [0] * 184; b1 = [1] * 2 + [0] * 198
        r = D3.replication(a1, b1, [1] * 14 + [0] * 186, [0] * 200, +1); self.assertTrue(r["replicated"]); self.assertEqual(r["seed2_point"], 14)
        r = D3.replication(a1, b1, [0] * 200, [1] * 3 + [0] * 197, +1); self.assertFalse(r["replicated"])     # seed 2 has the wrong sign
        r = D3.replication([1] * 3 + [0] * 197, [0] * 200, [1] * 1 + [0] * 199, [0] * 200, +1)
        self.assertEqual(r["seed2_point"], 1); self.assertFalse(r["replicated"])                                # pooled 4: interval touches 0
        r = D3.replication(b1, a1, [0] * 200, [1] * 14 + [0] * 186, -1); self.assertTrue(r["replicated"])     # A direction

    def test_lockcheck(self):
        import d3_lock as K
        with open(os.path.join(D3.LINE, "prereg_d3.json")) as f:
            J = json.load(f)
        if J.get("locked_sha256"):
            self.assertEqual(J["locked_sha256"], K.locked_sha(J))                                            # THRESHOLD-LOCK still valid
        for f, h in (J.get("code_sha256") or {}).items():
            self.assertEqual(K.sha_file(os.path.join(D3.LINE, f)), h, f)                                     # FREEZE still valid
        Q = dict(J, status="FROZEN test"); Q["locked_sha256"] = K.locked_sha(Q); Q["code_sha256"] = K.code_sha()
        self.assertEqual(K.lockcheck(Q), [])
        Q2 = json.loads(json.dumps(Q)); Q2["gates"]["q5_loop_max_rise_count"] = 6
        self.assertIn("locked blocks changed since THRESHOLD-LOCK", K.lockcheck(Q2))
        Q3 = dict(Q, status="DRAFT"); self.assertIn("status not FROZEN", K.lockcheck(Q3))
        Q4 = json.loads(json.dumps(Q)); Q4["code_sha256"]["scripts/d3_lib.py"] = "0" * 64
        self.assertIn("code changed: scripts/d3_lib.py", K.lockcheck(Q4))
        self.assertTrue(set(K.LOCKED_BLOCKS) <= set(J))


def list_steps(chain):
    r = subprocess.run(["bash", DRIVER, chain], env=dict(os.environ, D3_LIST="1"), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return [l.split("|") for l in r.stdout.strip().splitlines()]


class Cli(unittest.TestCase):
    def test_every_driver_call_path_parses(self):
        seen = set()
        for chain in ("chain1", "chain2", "chain3"):
            for name, kind, est, to, req, args in list_steps(chain):
                self.assertIn(kind, ("gpu", "cpu")); self.assertIn(req, ("req", "opt")); int(est); int(to)
                self.assertLessEqual(int(to), 3600)                                              # house rule: a held step <= 60 min
                if args.strip() == "TESTS":
                    continue
                rc = d3_run.main(["--parse-only"] + args.split())
                self.assertEqual(rc, 0, (chain, name, args)); seen.add(args.split()[0])
        self.assertEqual(seen, {"split", "sdgen", "planb", "train", "eval", "verdict", "ship", "--seed2"})
        s3 = {a.split()[1] for n, k, e, t, q, a in list_steps("chain3") if a != "TESTS"}
        self.assertEqual(s3, {"plans2", "train", "eval", "verdict2"})

    def test_invalid_command_lines(self):
        for bad in (["eval", "--model", "base", "--ckpt", "1M", "--part", "q5rp"], ["eval", "--model", "A", "--part", "gates"],
                    ["eval", "--model", "A", "--ckpt", "2M", "--part", "q5rp"], ["eval", "--model", "d1ref", "--ckpt", "4M", "--part", "gates"],
                    ["sdgen", "--shard", "10"], ["--seed2", "split"], ["plans2"], ["--seed2", "eval", "--model", "A", "--ckpt", "1M", "--part", "q5rp"],
                    ["--seed2", "eval", "--model", "base", "--part", "q5rp"], ["verdict2"]):
            self.assertEqual(d3_run.main(["--parse-only"] + bad), 2, bad)
        with self.assertRaises(SystemExit):
            d3_run.main(["--parse-only", "train", "--arm", "C", "--until", "1M"])

    def test_cli_subprocess_parse_and_precondition(self):
        py = sys.executable
        r = subprocess.run([py, os.path.join(HERE, "d3_run.py"), "--parse-only", "train", "--arm", "A", "--until", "4M"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        with tempfile.TemporaryDirectory() as d:   # planb without sd.done -> precondition exit 3 (not exception 1)
            r = subprocess.run([py, os.path.join(HERE, "d3_run.py"), "--out", d, "--device", "cpu", "planb"], capture_output=True, text=True, timeout=120,
                               env=dict(os.environ, LOCALFT_CPU="1"))
            self.assertEqual(r.returncode, 3, r.stdout + r.stderr)


class Driver(unittest.TestCase):
    STUB = r'''name=$1; out=$2
case "$name" in
  sdgen*) k=${name#sdgen}; [ -n "${STOP_SD_AT:-}" ] && [ "$k" -ge "$STOP_SD_AT" ] && { mkdir -p $out/sd; touch $out/sd/sd.done; } ;;
  split) mkdir -p $out; touch $out/split.json ;;
  verdict) [ -n "${PASS_VERDICT:-}" ] && echo '{"deliverable_verdict": "PASS", "seed2_triggered": false}' > $out/verdict.json || echo '{"deliverable_verdict": "FAIL", "seed2_triggered": false}' > $out/verdict.json ;;
esac
[ "$name" = "${FAIL_AT:-none}" ] && exit 1
[ "$name" = "${SLEEP_AT:-none}" ] && sleep 5
[ "$name" = "${KILL_AT:-none}" ] && kill -9 $$
[ "$name" = "${READ_STDIN_AT:-none}" ] && cat > /dev/null
echo "$name" >> $out/ran.txt
exit 0
'''

    def run_d(self, chain, d, cap=10800, extra=None, dry=True):
        stub = os.path.join(d, "stub.sh"); open(stub, "w").write(self.STUB)
        env = dict(os.environ, D3_OUT=os.path.join(d, "out"), D3_CAP=str(cap), D3_DRY_CMD=stub, D3_LOCKS=os.path.join(d, "locks"),
                   D3_PREREG=os.path.join(d, "prereg.json"), D3_PY="/bin/false")
        os.makedirs(env["D3_LOCKS"], exist_ok=True)
        if not os.path.exists(env["D3_PREREG"]):
            json.dump(dict(status="DRAFT"), open(env["D3_PREREG"], "w"))
        if dry:
            env["D3_DRY"] = "1"
        env.update(extra or {})
        return subprocess.run(["bash", DRIVER, chain], env=env, capture_output=True, text=True, timeout=120)

    def out(self, d, *p):
        return os.path.join(d, "out", *p)

    def ran(self, d):
        f = self.out(d, "ran.txt")
        return open(f).read().split() if os.path.exists(f) else []

    def used(self, d, chain):
        return [l.split() for l in open(self.out(d, chain + "_used.log")).read().splitlines()]

    def test_lock_strings_and_syntax(self):
        t = open(DRIVER).read()
        self.assertIn("flock $LOCKS/gpu.lock flock $LOCKS/cpu.lock timeout --signal=KILL", t)
        self.assertIn("flock $LOCKS/cpucompute.lock timeout --signal=KILL", t)
        self.assertIn("-m unittest test_d3 test_ft", t)
        self.assertEqual(subprocess.run(["bash", "-n", DRIVER]).returncode, 0)

    def test_guards_approval_frozen_lock(self):
        with tempfile.TemporaryDirectory() as d:   # no approval file -> 4 (nothing runs, no counter)
            r = self.run_d("chain1", d, dry=False); self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
            self.assertFalse(os.path.exists(self.out(d, "chain1_used.log")))
            open(self.out(d, "APPROVED_chain1"), "w")
            r = self.run_d("chain1", d, dry=False); self.assertEqual(r.returncode, 5); self.assertIn("not FROZEN", r.stdout)   # DRAFT -> 5
            json.dump(dict(status="FROZEN test"), open(os.path.join(d, "prereg.json"), "w"))
            r = self.run_d("chain1", d, dry=False, extra=dict(D3_PY=sys.executable)); self.assertEqual(r.returncode, 5)        # lockcheck fails -> 5
            self.assertIn("lockcheck failed", r.stdout); self.assertFalse(os.path.exists(self.out(d, "chain1_used.log")))
            self.assertEqual(self.ran(d), [])

    def test_chain1_ok_sd_stop_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d("chain1", d, extra=dict(STOP_SD_AT="2")); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            ran = self.ran(d)
            self.assertEqual(ran[:5], ["tests_chain1", "split", "sdgen0", "sdgen1", "sdgen2"]); self.assertNotIn("sdgen3", ran)
            self.assertEqual(ran[-3:], ["base_q5rp", "base_gates", "base_q5greedy"])
            n = len(self.used(d, "chain1"))
            r = self.run_d("chain1", d); self.assertEqual(r.returncode, 0)
            self.assertEqual(len(self.used(d, "chain1")), n)                       # resume: everything skipped
            self.assertTrue(os.path.exists(self.out(d, "chain1.done")))

    def test_stop_42_and_optional_skip(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d("chain1", d, cap=60 * 12 // 10 - 1); self.assertEqual(r.returncode, 42)   # tests needs 1.2 x 60 = 72 s
            self.assertEqual(self.ran(d), [])
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(self.out(d, "sd")); open(self.out(d, "sd", "sd.done"), "w"); open(self.out(d, "split.json"), "w")
            os.makedirs(self.out(d, "done"))
            for s in [l[0] for l in list_steps("chain2")]:
                if s not in ("A_1M_gates", "B_1M_gates", "A_1M_q5rp", "B_1M_q5rp", "A_1M_q5greedy", "B_1M_q5greedy", "verdict_final", "ship"):
                    open(self.out(d, "done", s + ".done"), "w")
            open(self.out(d, "chain2_used.log"), "w").write("seed %d 0\n" % (10800 - 863))   # 863 < 1.2 x 720: optional q5 steps do not fit
            r = self.run_d("chain2", d); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(self.ran(d), ["A_1M_gates", "B_1M_gates", "verdict_final"])   # ship skipped (no PASS), optional q5 (864 s) skipped, no STOP
            self.assertIn("skip optional B_1M_q5greedy", open(self.out(d, "launch.log")).read())
            self.assertIn("skip ship: deliverable not PASS", open(self.out(d, "launch.log")).read())

    def test_ship_runs_on_pass(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(self.out(d, "sd")); open(self.out(d, "sd", "sd.done"), "w"); open(self.out(d, "split.json"), "w")
            r = self.run_d("chain2", d, extra=dict(PASS_VERDICT="1")); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            ran = self.ran(d); self.assertEqual(ran[ran.index("verdict") + 1], "ship")

    def test_exception_1_seconds_logged(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d("chain1", d, extra=dict(FAIL_AT="trainA_2M", STOP_SD_AT="0")); self.assertEqual(r.returncode, 1)
            u = self.used(d, "chain1"); self.assertEqual(u[-1][0], "trainA_2M"); self.assertEqual(u[-1][2], "1")
            self.assertTrue(os.path.exists(self.out(d, "done", "trainA_1M.done"))); self.assertFalse(os.path.exists(self.out(d, "done", "trainA_2M.done")))
            self.assertFalse(os.path.exists(self.out(d, "chain1.inflight")))

    def test_timeout_43_seconds_logged(self):
        with tempfile.TemporaryDirectory() as d:
            t0 = time.time()
            r = self.run_d("chain1", d, extra=dict(SLEEP_AT="split", D3_DRY_TIMEOUT="1")); self.assertEqual(r.returncode, 43, r.stdout)
            u = self.used(d, "chain1"); self.assertEqual(u[-1][0], "split"); self.assertIn(u[-1][2], ("124", "137")); self.assertGreaterEqual(int(u[-1][1]), 0)
            self.assertLess(time.time() - t0, 10)

    def test_external_kill_is_not_a_timeout(self):   # Fable fix 10
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d("chain1", d, extra=dict(KILL_AT="split")); self.assertEqual(r.returncode, 1, r.stdout)
            self.assertEqual(self.used(d, "chain1")[-1][2], "137"); self.assertIn("killed externally", open(self.out(d, "launch.log")).read())

    def test_step_cannot_swallow_the_step_table(self):   # Fable fix 10: steps get </dev/null
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d("chain1", d, extra=dict(READ_STDIN_AT="split", STOP_SD_AT="0")); self.assertEqual(r.returncode, 0, r.stdout)
            self.assertEqual(self.ran(d)[-1], "base_q5greedy")

    def test_chain3_gated_by_trigger(self):   # Fable fix 8
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(self.out(d, "sd")); open(self.out(d, "sd", "sd.done"), "w"); open(self.out(d, "split.json"), "w")
            open(self.out(d, "verdict.json"), "w").write('{"seed2_triggered": false}')
            r = self.run_d("chain3", d); self.assertEqual(r.returncode, 6); self.assertEqual(self.ran(d), [])
            open(self.out(d, "verdict.json"), "w").write('{"outcome": "B-FIXES-LOOPS-1SEED", "seed2_triggered": true}')
            r = self.run_d("chain3", d); self.assertEqual(r.returncode, 0, r.stdout)
            self.assertEqual(self.ran(d), [l[0] for l in list_steps("chain3")])
            self.assertTrue(os.path.exists(self.out(d, "chain3_used.log")))

    def test_inflight_recovery_charged(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(self.out(d))
            open(self.out(d, "chain1.inflight"), "w").write("trainA_4M %d 2700\n" % (time.time() - 100))
            r = self.run_d("chain1", d, cap=10800, extra=dict(STOP_SD_AT="0")); self.assertEqual(r.returncode, 0)
            u = self.used(d, "chain1"); self.assertEqual(u[0][0], "trainA_4M"); self.assertEqual(u[0][2], "RECOVERED")
            self.assertTrue(99 <= int(u[0][1]) <= 110)
        with tempfile.TemporaryDirectory() as d:   # machine was off for days: charged at most the step timeout
            os.makedirs(self.out(d)); open(self.out(d, "chain1.inflight"), "w").write("sdgen3 %d 1200\n" % (time.time() - 86400))
            self.run_d("chain1", d, extra=dict(STOP_SD_AT="0")); self.assertEqual(int(self.used(d, "chain1")[0][1]), 1200)

    def test_chain2_precondition(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d("chain2", d); self.assertEqual(r.returncode, 2); self.assertEqual(self.ran(d), [])

    def test_budget_tables_fit_the_cap(self):
        """Worst-case sum of estimates of the REQUIRED steps of each chain (all 10 SD shards) fits 3 h; recorded in the prereg."""
        for chain, expect in (("chain1", 10000), ("chain2", 8220), ("chain3", 7840)):
            st = list_steps(chain)
            req = sum(int(e) for n, k, e, t, q, a in st if q == "req" and not (chain == "chain2" and n.startswith(("trainA", "base_"))))
            self.assertLess(req, 10800, (chain, req)); self.assertEqual(req, expect)
            self.assertEqual(D3.P3["budget"]["worst_case_required_s"][chain], expect)


@unittest.skipUnless(os.environ.get("D3_SMOKE_TEST") == "1", "slow end-to-end tiny-model smoke (set D3_SMOKE_TEST=1)")
class Smoke(unittest.TestCase):
    def test_every_command_tiny(self):
        with tempfile.TemporaryDirectory() as d:
            base = ["--out", d, "--smoke"]
            seq = [["split"], ["sdgen", "--shard", "0"], ["sdgen", "--shard", "1"], ["planb"]]
            for arm in ("A", "B"):
                seq += [["train", "--arm", arm, "--until", c] for c in ("1M", "2M", "4M")]
            seq += [["eval", "--model", "base", "--part", p] for p in ("q5rp", "gates", "q5greedy")]
            # d1ref is not smoke-testable: it loads the real D1 adapter (0.8B shapes) into the tiny model; its path is covered by Cli tests
            for arm in ("A", "B"):
                seq += [["eval", "--model", arm, "--ckpt", c, "--part", p] for c in ("1M", "4M") for p in ("gates", "q5rp", "q5greedy")]
                seq += [["eval", "--model", arm, "--ckpt", "2M", "--part", "q1"]]
            seq += [["verdict"], ["ship"], ["train", "--arm", "A", "--until", "4M"]]
            seq += [["--seed2", "plans2"]] + [["--seed2", "train", "--arm", a, "--until", "4M"] for a in ("A", "B")]
            seq += [["--seed2", "eval", "--model", a, "--ckpt", "4M", "--part", p] for a in ("A", "B") for p in ("q5rp", "q1")] + [["--seed2", "verdict2"]]
            for a in seq:
                self.assertEqual(d3_run.main(base + a), 0, a)
            self.assertTrue(os.path.exists(os.path.join(d, "sd", "sd.done")))
            v = json.load(open(os.path.join(d, "verdict.json")))
            self.assertIn(v["outcome"].split("-COSTLY")[0], ("INVALID-DOSE", "INVALID-BASE", "NEITHER", "NEITHER-UNDERFIT", "A-ONLY-SD-HURTS-1SEED",
                          "A-PASS-FACTOR-UNRESOLVED", "BOTH-FIX", "B-FIXES-LOOPS-1SEED", "B-PASS-FACTOR-UNRESOLVED"))
            self.assertTrue(os.path.exists(os.path.join(d, "seed2", "verdict_seed2.json")))
            self.assertTrue(os.path.exists(os.path.join(d, "arms", "A", "state.pt")))
            if v["deliverable_verdict"] == "PASS":
                sh = json.load(open(os.path.join(d, "ship.json"))); self.assertTrue(sh["eos_export_ok"]); self.assertEqual(set(sh["bare_generate"]), {"hit_cap"})
            for arm in ("A", "B"):
                metas = [json.load(open(os.path.join(d, "arms", arm, f"ckpt_{c}", "meta.json"))) for c in ("1M", "2M", "4M")]
                self.assertEqual([m["nominal"] for m in metas], ["1M", "2M", "4M"])
                self.assertTrue(all(m["step"] <= m["total_steps"] for m in metas))


if __name__ == "__main__":
    unittest.main()
