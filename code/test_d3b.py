"""CPU unit tests for LOCAL-FT D3b (DRAFT). run: cd scripts; /home/user/flyproj/.venv/bin/python -m unittest test_d3b
Covers: prereg constants (D3 gates, memory cap and loss chunk unchanged; reuse sha256s), fresh-q5b disjointness on the real data,
the CE + KL-to-base loss (lambda 0 = D3 Arm A loss; chunked KL = full-vocab reference; KL 0 at LoRA init; gradients only through the
adapter; checkpoint = no checkpoint), the KL-to-base eval, the memory estimate, labels / kill lines / human gate / deliverable,
a CLI parse test of every driver call path, the driver's guards, cap/STOP/exit codes/resume/recovery/trigger (dry mode),
and an END-TO-END scorer test: synthetic result trees with the REAL json structure (checked against the real D3 files and the real
eval functions) -> verdict -> human page -> answers exported by the page's own JS (node) -> score -> verdict.
The tiny-model smoke of every command (d3_run --smoke for the references, then d3b_run --smoke) is slower and runs only with
D3B_SMOKE_TEST=1; it also checks that the synthetic structures equal the files the real code writes."""
import os, sys, json, re, shutil, subprocess, tempfile, unittest, time, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["LOCALFT_CPU"] = "1"
import numpy as np, torch
import torch.nn.functional as F
import ft_lib as L
import d3_lib as D3
import d3b_lib as B
import d3b_run
import d3b_human as H
import d3_lock as K3
import d3b_lock as KB

torch.set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.join(HERE, "queue_d3b.sh")
TOK = L.load_tok(L.PREREG["base"])
_TR, _TE = L.load_wangchan()
DT = dict(tr_I=_TR.Instruction.tolist(), tr_N=_TR.Input.tolist(), te_I=_TE.Instruction.tolist(), te_N=_TE.Input.tolist())
D1SP = D3.d1_split()
D3SPLIT = os.path.join(D3.DEFAULT_OUT, "split.json")
REAL_D3 = os.path.exists(D3SPLIT)


def tiny_peft(seed=0):
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    from peft import LoraConfig, get_peft_model
    cfg = AutoConfig.from_pretrained(L.PREREG["base"]).text_config
    cfg.hidden_size = 64; cfg.intermediate_size = 128; cfg.num_hidden_layers = 4
    cfg.layer_types = ["linear_attention"] * 3 + ["full_attention"]
    cfg.num_attention_heads = 2; cfg.num_key_value_heads = 1; cfg.head_dim = 32
    cfg.linear_num_key_heads = 2; cfg.linear_num_value_heads = 2; cfg.linear_key_head_dim = 16; cfg.linear_value_head_dim = 16
    torch.manual_seed(seed)
    m = Qwen3_5ForCausalLM(cfg).float()
    T = D3.P3["training"]
    pm = get_peft_model(m, LoraConfig(r=T["rank"], lora_alpha=T["alpha"], lora_dropout=0.0, target_modules=T["target_modules"], bias="none"))
    return pm


def perturb_lora_b(pm, seed=1, scale=0.05):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, q in pm.named_parameters():
            if "lora_B" in n:
                q.copy_(torch.randn(q.shape, generator=g) * scale)


ROWS = [("จงอธิบายเศรษฐกิจไทย", None, "เศรษฐกิจไทยขึ้นกับการส่งออกและการท่องเที่ยว"), ("Translate to Thai", "Hello world", "สวัสดีชาวโลก"),
        ("เขียนบทกวีสั้น ๆ", float("nan"), "ฟ้าใสใจสบาย " * 30)]


def batch(maxlen=300):
    items = [L.encode_row(TOK, *r, maxlen) for r in ROWS]
    ids, att, lab, _ = L.collate(items, TOK.pad_token_id)
    return items, ids, att, lab


class Constants(unittest.TestCase):
    def test_prereg_d3b_matches_frozen_d3(self):
        J, P3 = B.P3B, D3.P3
        self.assertTrue(J["status"].startswith(("DRAFT", "THRESHOLD-LOCKED", "FROZEN")))
        for k in ("q5_loop_max_rise_count", "q5_hit_max_rise_count", "q5_thai_ratio_max_drop", "base_invalid_rp_loops"):
            self.assertEqual(J["gates"][k], P3["gates"][k], k)
        self.assertEqual(J["gates"]["accuracy_drop_max_pp"], L.PREREG["gates"]["accuracy_drop_max_pp"])
        self.assertEqual(J["gates"]["q4_nll_rise_max_nats_per_char"], L.PREREG["gates"]["q4_nll_rise_max_nats_per_char"])
        self.assertEqual(J["bootstrap"]["q1"], {k: P3["bootstrap"]["q1"][k] for k in ("B", "seed")})
        self.assertEqual(J["bootstrap"]["q5_counts"], {k: P3["bootstrap"]["q5_counts"][k] for k in ("B", "seed")})
        self.assertEqual(J["memory"]["cuda_memory_fraction"], P3["generation"]["cuda_memory_fraction"])   # D3 deviation D3 kept
        self.assertEqual(J["memory"]["loss_chunk_tokens"], P3["training"]["loss_chunk_tokens"])          # D3 deviation D4 kept
        self.assertEqual(B.ARMS, {"K05": 0.5, "K10": 1.0}); self.assertEqual(B.ARM_ORDER, ["K10", "K05"])                 # Fable fix 1
        self.assertEqual(J["memory"]["kl_chunk_fallback"], 128)                                                             # Fable fix 4
        self.assertEqual((J["replicate"]["pooled_loop_max"], J["replicate"]["pooled_hit_max"], J["replicate"]["pooled_thai_max_drop"]), (10, 10, 0.05))
        hg = J["human_gate"]
        self.assertEqual((hg["n_items_per_source"], hg["min_usable"], hg["max_worse_than_base"], hg["max_loop_excess_over_gate"], hg["shuffle_seed"]),
                         (30, 24, 3, 3, 7))
        self.assertEqual(J["data"]["n_blind"], 30); self.assertEqual(J["kill_lines_params"]["kl_cost_factor"], 0.75)       # Fable fix 6
        self.assertEqual(set(KB.LOCKED_BLOCKS) - set(J), set())
        if J["status"].startswith("DRAFT"):
            self.assertIsNone(J["locked_sha256"]); self.assertIsNone(J["code_sha256"])
        if J.get("locked_sha256"):
            self.assertEqual(J["locked_sha256"], KB.locked_sha(J))                                          # THRESHOLD-LOCK still valid
        for f, h in (J.get("code_sha256") or {}).items():
            self.assertEqual(K3.sha_file(os.path.join(D3.LINE, f)), h, f)                                   # FREEZE still valid

    def test_reuse_sha256_match_d3_files(self):
        if not REAL_D3:
            self.skipTest("no D3 results on disk")
        R = B.P3B["reuse"]; d = D3.DEFAULT_OUT
        self.assertEqual(K3.sha_file(os.path.join(d, "plan_A.json")), R["d3_plan_A_sha256"])
        self.assertEqual(K3.sha_file(D3SPLIT), R["d3_split_sha256"])
        self.assertEqual(K3.sha_file(os.path.join(d, "arms", "A", "ckpt_4M", "adapter.pt")), R["d3_A_4M_adapter_sha256"])
        self.assertEqual(set(R["d3_eval_sha256"]), set(d3b_run.REF_EVAL_FILES))
        for rel, h in R["d3_eval_sha256"].items():
            self.assertEqual(K3.sha_file(os.path.join(d, "eval", rel)), h, rel)

    def test_plan_steps_equal_d3_arm_a(self):
        if not REAL_D3:
            self.skipTest("no D3 results on disk")
        pl = json.load(open(os.path.join(D3.DEFAULT_OUT, "plan_A.json"))); lens = {int(k): v for k, v in pl["lengths"].items()}
        T = D3.P3["training"]
        steps, cum = D3.plan_steps(pl["plan"], lambda i: lens[i], T["micro_batches_per_step"])
        cks = D3.ckpt_steps(cum, T["checkpoints_M_tokens"]); S = B.P3B["training"]["steps"]
        self.assertEqual(cks, [S["ckpt_1M"], S["ckpt_2M"], S["ckpt_4M"]]); self.assertEqual(cks[-1], S["total"])
        meta = json.load(open(os.path.join(D3.DEFAULT_OUT, "arms", "A", "ckpt_4M", "meta.json")))
        self.assertEqual(meta["total_steps"], S["total"])                                                   # the D3 A run used these steps

    def test_memory_estimate(self):
        M = B.P3B["memory"]
        e = B.peak_estimate_gib(M["measured_ce_peak_gib"], M["loss_chunk_tokens"], M["vocab"])
        self.assertAlmostEqual(e["peak_gib"], M["estimate_gib"]["peak_gib"], places=2)
        self.assertLess(e["peak_gib"], M["memprobe"]["limit_gib"]); self.assertLess(M["memprobe"]["limit_gib"], M["cap_gib_measured"])
        if REAL_D3:   # the measured CE peak is the max of the chunk-256 checkpoints of D3
            pk = [json.load(open(os.path.join(D3.DEFAULT_OUT, "arms", a, "ckpt_4M", "meta.json")))["peak_gib"] for a in ("A", "B")]
            self.assertAlmostEqual(max(pk), M["measured_ce_peak_gib"], places=9)

    def test_probe_microbatches(self):
        plan = [[1, 2], [3], [4, 5, 6], [7]]; lens = {1: 100, 2: 90, 3: 500, 4: 50, 5: 60, 6: 70, 7: 210}
        self.assertEqual(B.probe_microbatches(plan, lens, 2), [[3], [7]])        # padded 500, 210 > 210 (3x70) > 200 (2x100)
        self.assertEqual(B.probe_microbatches(plan, lens, 3), [[3], [7], [4, 5, 6]])


class Disjoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not REAL_D3:
            raise unittest.SkipTest("no D3 split on disk")
        cls.sp3 = json.load(open(D3SPLIT))
        cls.sd_user = {D3.norm(L.user_text(DT["tr_I"][r], DT["tr_N"][r])) for r in cls.sp3["sd_pool"]}
        d = B.P3B["data"]
        cls.q5b, cls.ncand = B.make_q5_d3b(DT["tr_I"], DT["te_I"], DT["te_N"], D1SP, cls.sp3["q5_d3_idx"], cls.sd_user, d["n_q5_d3b"], d["seed_q5_d3b"])

    def test_q5b_fresh(self):
        q5b, n = self.q5b, D3.norm
        self.assertEqual(len(q5b), 200); self.assertEqual(len(set(q5b)), 200); self.assertEqual(q5b, sorted(q5b))
        old = set(D1SP["q1_test_idx"]) | set(D1SP["q5_test_idx"]) | set(self.sp3["q5_d3_idx"])
        self.assertFalse(set(q5b) & old)                                                            # D1 q1/q5 and D3 q5 indices
        txt = {n(DT["te_I"][i]) for i in q5b}; self.assertEqual(len(txt), 200)
        self.assertFalse(txt & {n(DT["te_I"][i]) for i in old})                                     # their texts
        self.assertFalse(txt & {n(x) for x in DT["tr_I"]})                                          # any training instruction
        self.assertFalse(txt & self.sd_user)                                                        # the D3 SD pool
        self.assertFalse(txt & {n(L.user_text(DT["tr_I"][r], DT["tr_N"][r])) for r in self.sp3["train_order_head"]})   # A/B plan prefix
        self.assertTrue(all(D3.q5_like(DT["te_I"][i], DT["te_N"][i]) for i in q5b))
        self.assertEqual(self.ncand, B.P3B["frozen_draws"]["preview"]["n_candidates"])

    def test_q5c_fresh_and_frozen(self):   # Fable fix 2
        d = B.P3B["data"]; n = D3.norm
        q5c, nc = B.make_q5_d3b(DT["tr_I"], DT["te_I"], DT["te_N"], D1SP, list(self.sp3["q5_d3_idx"]) + self.q5b, self.sd_user, d["n_q5_d3c"], d["seed_q5_d3c"])
        self.assertEqual(K3.list_sha(q5c), B.P3B["frozen_draws"]["q5_d3c_idx_sorted_sha256"]); self.assertEqual(nc, 2743)
        self.assertEqual(len(set(q5c)), 200); self.assertFalse(set(q5c) & set(self.q5b))
        old = set(D1SP["q1_test_idx"]) | set(D1SP["q5_test_idx"]) | set(self.sp3["q5_d3_idx"]) | set(self.q5b)
        txt = {n(DT["te_I"][i]) for i in q5c}; self.assertEqual(len(txt), 200)
        self.assertFalse(txt & {n(DT["te_I"][i]) for i in old}); self.assertFalse(txt & {n(x) for x in DT["tr_I"]}); self.assertFalse(txt & self.sd_user)

    def test_frozen_draws(self):
        fd = B.P3B["frozen_draws"]; d = B.P3B["data"]
        self.assertEqual(K3.list_sha(self.q5b), fd["q5_d3b_idx_sorted_sha256"])
        bp = B.blind_positions(d["n_q5_d3b"], d["n_blind"], d["seed_blind_positions"])
        self.assertEqual(len(bp), 30); self.assertEqual(len(set(bp)), 30); self.assertTrue(all(0 <= p < 200 for p in bp))
        self.assertEqual(K3.list_sha(bp), fd["blind_positions_sha256"])
        again, _ = B.make_q5_d3b(DT["tr_I"], DT["te_I"], DT["te_N"], D1SP, self.sp3["q5_d3_idx"], self.sd_user, 200, d["seed_q5_d3b"])
        self.assertEqual(again, self.q5b)                                                           # deterministic

    def test_rule_unit(self):   # the exclusion logic on a toy split
        te_I = ["a", "b", "c", "dup", "dup", "long" * 100, "train text", "sd text", "e"]; te_N = [None, "", None, None, None, None, None, None, "x"]
        sp = dict(q1_test_idx=[0], q5_test_idx=[1]); got, nc = B.make_q5_d3b(["train text"], te_I, te_N, sp, [2], {"sd text"}, 1, 0)
        self.assertEqual(nc, 1); self.assertEqual(got, [3])                                         # only the first "dup" survives


class KLLoss(unittest.TestCase):
    def test_lambda0_equals_d3_arm_a_loss(self):
        pm = tiny_peft(); perturb_lora_b(pm); core = pm.base_model.model
        items, ids, att, lab = batch(); Wm = D3.weight_matrix(items, ids.shape[1], 3.0); tot = D3.step_weight_total([items], 3.0)
        params = [q for q in pm.parameters() if q.requires_grad]
        v, kl, w = B.weighted_nll_kl(pm, core, ids, att, lab, Wm, grad=True)
        ((v + 0.0 * kl) * w).sum().div(tot).backward(); g1 = [q.grad.clone() for q in params]
        pm.zero_grad(set_to_none=True)
        v3, w3 = D3.weighted_nll(core, ids, att, lab, Wm, grad=True)
        ((v3 * w3).sum() / tot).backward(); g3 = [q.grad.clone() for q in params]
        self.assertTrue(torch.allclose(v.detach(), v3.detach(), atol=1e-5)); self.assertTrue(torch.equal(w, w3))
        self.assertTrue(all(torch.allclose(a, b, atol=1e-6, rtol=1e-4) for a, b in zip(g1, g3)))

    def test_chunked_kl_equals_full_vocab_reference_and_grads(self):
        pm = tiny_peft(); perturb_lora_b(pm); core = pm.base_model.model
        items, ids, att, lab = batch(); Wm = D3.weight_matrix(items, ids.shape[1], 3.0); tot = D3.step_weight_total([items], 3.0)
        params = [q for q in pm.parameters() if q.requires_grad]; lam = 0.7
        y = lab[:, 1:]; m = y != -100
        lg = core(input_ids=ids, attention_mask=att).logits[:, :-1][m].float()
        with torch.no_grad(), pm.disable_adapter():
            lb = core(input_ids=ids, attention_mask=att).logits[:, :-1][m].float()
        ce_ref = F.cross_entropy(lg, y[m], reduction="none")
        kl_ref = (F.softmax(lb, -1) * (F.log_softmax(lb, -1) - F.log_softmax(lg, -1))).sum(-1)
        w = Wm[:, 1:][m]
        ((w * (ce_ref + lam * kl_ref)).sum() / tot).backward(); gref = [q.grad.clone() for q in params]
        self.assertTrue((kl_ref > 0).all())
        for ch in (None, 7, 128, 1024):                                                       # 128 = the pre-authorised fallback
            for grad in (True, False):
                pm.zero_grad(set_to_none=True)
                v, kl, wv = B.weighted_nll_kl(pm, core, ids, att, lab, Wm, grad=grad, chunk=ch)
                self.assertTrue(torch.allclose(v.detach(), ce_ref.detach(), atol=1e-5), (ch, grad))
                # KL = negent - sum pb*logp is a difference of two ~entropy-sized fp32 sums: ~1e-6 absolute cancellation in the VALUE
                # (KL here ~0.01-0.02); the gradient wrt logp is -pb exactly and is checked tightly below
                self.assertTrue(torch.allclose(kl.detach(), kl_ref.detach(), atol=1e-5), (ch, grad))
                ((wv * (v + lam * kl)).sum() / tot).backward()
                self.assertTrue(all(torch.allclose(a.grad, b, atol=1e-6, rtol=1e-4) for a, b in zip(params, gref)), (ch, grad))

    def test_kl_zero_at_lora_init_and_base_path_is_adapter_free(self):
        pm = tiny_peft(); core = pm.base_model.model
        items, ids, att, lab = batch(); Wm = D3.weight_matrix(items, ids.shape[1], 3.0)
        _, kl, _ = B.weighted_nll_kl(pm, core, ids, att, lab, Wm, grad=False)
        self.assertLess(float(kl.abs().max()), 1e-6)                                                  # lora_B = 0 at init: p_theta = p_base
        m = lab[:, 1:] != -100
        h0 = core.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1][m].detach()
        perturb_lora_b(pm)
        hb = B.base_hidden(pm, core, ids, att, m)
        self.assertFalse(hb.requires_grad); self.assertTrue(torch.allclose(hb, h0, atol=1e-6))     # adapter disabled -> base states
        _, kl, _ = B.weighted_nll_kl(pm, core, ids, att, lab, Wm, grad=False)
        self.assertGreater(float(kl.min()), 0.0)
        h1 = core.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1][m]
        self.assertFalse(torch.allclose(h1, h0, atol=1e-4))                                          # the adapter is active again after the context

    def test_train_step_uses_kl_and_d3_pieces(self):
        src = open(os.path.join(HERE, "d3b_run.py")).read()
        self.assertIn("B.weighted_nll_kl(pm, core, ids, att, lab, Wm, grad=True, chunk=chunk)", src)  # chunk from memprobe.json (256 or 128)
        self.assertIn('chunk = B.P3B["memory"]["kl_chunk_fallback"] if marker else mp["chosen_chunk"]', src)
        self.assertIn("(((v + lam * kl) * wv).sum() / wtot).backward()", src)
        self.assertIn("D3.lr_at(step, T[\"peak_lr\"], T[\"warmup_steps\"], total)", src)
        self.assertIn("class Runner3b(d3_run.Runner)", src)
        self.assertNotIn("def new_model", src)                                                         # inherited: 0.92 cap + LoRA init seed 0
        self.assertIn("self.D3.cap_cuda_memory(self.dev)", open(os.path.join(HERE, "d3_run.py")).read())
        self.assertEqual(D3.P3["data"]["seed_lora_init"], 0)

    def test_eval_klbase(self):
        pm = tiny_peft(); core = pm.base_model.model
        rows = [ROWS[0], ROWS[2], ("", None, "x"), ROWS[1]]
        r0 = B.eval_klbase(pm, core, TOK, rows, "cpu", 300, budget=600)
        self.assertLess(abs(r0["mean_kl_per_token"]), 1e-6)
        perturb_lora_b(pm)
        r = B.eval_klbase(pm, core, TOK, rows, "cpu", 300, budget=600)
        self.assertEqual(set(r), {"kl_sum", "ntok", "ok", "mean_kl_per_token"})
        for k, row in enumerate(rows):   # per-row reference, one row at a time
            e = L.encode_row(TOK, *row, 300)
            ids, att, lab, _ = L.collate([e], TOK.pad_token_id)
            _, kl, _ = B.weighted_nll_kl(pm, core, ids, att, lab, torch.ones_like(lab, dtype=torch.float32), grad=False)
            self.assertAlmostEqual(r["kl_sum"][k], float(kl.sum()), places=4); self.assertEqual(r["ntok"][k], len(e[0]) - e[1])
        self.assertAlmostEqual(r["mean_kl_per_token"], sum(r["kl_sum"]) / sum(r["ntok"]), places=6)


def G(loop=False, hit=False, thai=0.9):
    return dict(loop=loop, hit_limit=hit, thai_ratio=thai, n_new=300, tail_repeat=False)


def gens(loops, hits=(), thai=0.9, n=200):
    loops, hits = set(loops), set(hits)
    return [G(i in loops, i in hits, thai) for i in range(n)]


def cell(loop_d, hit_d=0, thai_ok=True, gates_ok=True, q1_lo=0.05, q1=0.42, rep=None):
    base = gens([], range(4)); arm = gens(range(loop_d), range(4 + hit_d), 0.9 if thai_ok else 0.8)
    g = D3.q5_gate(arm, base)
    gp = {k: True for k in D3.ACC + ["alpaca_nll"]}
    if not gates_ok:
        gp["mmlu_1000"] = False
    c = dict(q5_gate=g, gate_pass=gp, gain_ci=[q1_lo, q1_lo + 0.01], q1=q1, tier=g["tier"])
    c["status"] = D3.arm_status(g, gp, q1_lo)
    if c["status"] == "PASS" and g["tier"] != "PASS-CONFIRMED":
        c["replicate"] = {"pass": rep}
    return c


class Rules(unittest.TestCase):
    def test_outcome_labels(self):
        f = B.outcome_label
        A, P, Fz = "FAIL", "PASS", "FAIL"
        self.assertEqual(f(21, True, {"K05": True}, {"K05": P}, A, {"K05": "KL-BETTER"}, {"K05": 9}), "INVALID-BASE")
        self.assertEqual(f(0, False, {}, {}, None, {}, {}), "INCOMPLETE")
        self.assertEqual(f(0, True, {"K05": False, "K10": False}, {"K05": Fz, "K10": Fz}, A, {"K05": "INCONCLUSIVE", "K10": "INCONCLUSIVE"}, {"K05": 0, "K10": 0}), "INVALID-ANCHOR")
        self.assertEqual(f(0, True, {"K05": True}, {"K05": P}, P, {"K05": "KL-BETTER"}, {"K05": 9}), "KL-PASS-A-ALSO-PASSES")
        self.assertEqual(f(0, True, {"K05": True}, {"K05": P}, A, {"K05": "KL-BETTER"}, {"K05": 9}), "KL-FIXES-1SEED")
        self.assertEqual(f(0, True, {"K05": True}, {"K05": P}, A, {"K05": "INCONCLUSIVE"}, {"K05": 3}), "KL-PASS-FACTOR-UNRESOLVED")
        self.assertEqual(f(0, True, {"K05": True, "K10": True}, {"K05": Fz, "K10": P}, A, {"K05": "INCONCLUSIVE", "K10": "KL-BETTER"}, {"K05": 1, "K10": 9}), "KL-FIXES-1SEED")
        self.assertEqual(f(0, True, {"K05": True, "K10": True}, {"K05": Fz, "K10": Fz}, A, {"K05": "INCONCLUSIVE", "K10": "KL-BETTER"}, {"K05": 1, "K10": 9}), "KL-HELPS-NOT-ENOUGH")
        self.assertEqual(f(0, True, {"K05": True, "K10": True}, {"K05": Fz, "K10": Fz}, A, {"K05": "INCONCLUSIVE", "K10": "INCONCLUSIVE"}, {"K05": 2, "K10": -4}), "NO-EFFECT")
        self.assertEqual(f(0, True, {"K05": True, "K10": False}, {"K05": Fz, "K10": Fz}, A, {"K05": "INCONCLUSIVE", "K10": "A-BETTER"}, {"K05": 3, "K10": -9}), "INCONCLUSIVE")
        self.assertEqual(f(20, True, {"K05": True, "K10": True}, {"K05": Fz, "K10": Fz}, A, {"K05": "INCONCLUSIVE", "K10": "INCONCLUSIVE"}, {"K05": 0, "K10": 0}), "NO-EFFECT")
        for lab, ev in (("KL-FIXES-1SEED", True), ("KL-FIXES-1SEED-COSTLY", True), ("KL-HELPS-NOT-ENOUGH", True), ("INCONCLUSIVE", False),
                        ("NO-EFFECT", False), ("KL-PASS-FACTOR-UNRESOLVED", False), ("KL-PASS-A-ALSO-PASSES", False)):
            self.assertEqual(B.counts_as_kl_evidence(lab), ev, lab)

    def test_factor_zone_kl(self):
        self.assertEqual(B.factor_zone_kl(gens(range(12)), gens(range(2)))["zone"], "KL-BETTER")
        self.assertEqual(B.factor_zone_kl(gens(range(2)), gens(range(12)))["zone"], "A-BETTER")
        z = B.factor_zone_kl(gens(range(8)), gens(range(100, 108))); self.assertEqual(z["zone"], "INCONCLUSIVE"); self.assertEqual(z["point"], 0)
        z = B.factor_zone_kl(gens(range(8)), gens(range(2))); self.assertEqual(z["point"], 6); self.assertGreater(z["lo"], 0)   # nested loops: 6 is enough

    def test_kl_cost_retained_and_triggers(self):
        rng = np.random.default_rng(0); ga = 0.08 + rng.normal(0, 0.002, 2000)
        self.assertEqual(B.kl_cost(0.05 + rng.normal(0, 0.002, 2000), ga, 0.05, 0.08)["zone"], "FIRES")          # 0.05 < 0.75 x 0.08
        self.assertEqual(B.kl_cost(0.07 + rng.normal(0, 0.002, 2000), ga, 0.07, 0.08)["zone"], "DOES NOT FIRE")
        self.assertEqual(B.kl_cost(0.0595 + rng.normal(0, 0.004, 2000), ga, 0.0595, 0.08)["zone"], "INCONCLUSIVE")
        r = B.retained_fraction(0.06 + rng.normal(0, 0.002, 2000), ga, 0.06, 0.08); self.assertAlmostEqual(r["point"], 0.75); self.assertLess(r["ci"][0], 0.75)
        for gr, t in (("CONFIRMED", True), ("REPLICATED", True), ("PENDING", False), ("NOT-REPLICATED", False), (None, False)):
            self.assertEqual(B.k05_triggered(gr), t, gr); self.assertEqual(B.required_arms(gr), ["K10", "K05"] if t else ["K10"])

    def test_grade_replicate_and_suffix(self):   # Fable fix 2
        self.assertIsNone(B.grade(cell(7))); self.assertEqual(B.grade(cell(0)), "CONFIRMED")
        self.assertEqual(B.grade(cell(4)), "PENDING"); self.assertEqual(B.grade(cell(4, rep=True)), "REPLICATED"); self.assertEqual(B.grade(cell(4, rep=False)), "NOT-REPLICATED")
        base_b, base_c = gens([], range(4)), gens([], range(6))
        r = B.replicate_pass(gens(range(4), range(4)), base_b, gens(range(6), range(6)), base_c)
        self.assertEqual((r["pooled_loop_d"], r["pooled_hit_d"], r["pass"], r["n"]), (10, 0, True, 400))
        r = B.replicate_pass(gens(range(4), range(4)), base_b, gens(range(7), range(6)), base_c); self.assertFalse(r["pass"])   # 11 > 10
        r = B.replicate_pass(gens([], range(9)), base_b, gens([], range(12)), base_c); self.assertEqual(r["pooled_hit_d"], 11); self.assertFalse(r["pass"])
        r = B.replicate_pass(gens([], range(4), 0.85), gens([], range(4), 0.9), gens([], range(6), 0.85), gens([], range(6), 0.9)); self.assertTrue(r["pass"])
        r = B.replicate_pass(gens([], range(4), 0.80), gens([], range(4), 0.9), gens([], range(6), 0.84), gens([], range(6), 0.9)); self.assertFalse(r["pass"])
        f = B.label_suffix
        self.assertEqual(f("KL-FIXES-1SEED", "REPLICATED", False), "KL-FIXES-1SEED-REPLICATED")
        self.assertEqual(f("KL-PASS-FACTOR-UNRESOLVED", "NOT-REPLICATED", True), "KL-PASS-FACTOR-UNRESOLVED-NOT-REPLICATED-COSTLY")
        self.assertEqual(f("KL-PASS-A-ALSO-PASSES", "CONFIRMED", False), "KL-PASS-A-ALSO-PASSES-CONFIRMED")
        self.assertEqual(f("NO-EFFECT", None, True), "NO-EFFECT")
        self.assertFalse(B.counts_as_kl_evidence("KL-FIXES-1SEED-NOT-REPLICATED")); self.assertTrue(B.counts_as_kl_evidence("KL-FIXES-1SEED-REPLICATED"))
        self.assertFalse(B.counts_as_kl_evidence("KL-FIXES-1SEED-REPLICATE-PENDING"))

    def test_readings_and_memprobe_choice(self):   # Fable fixes 5 and 4
        wide = {"K10": dict(point=0, lo=-7.0, hi=7.0, equivalent=False)}; narrow = {"K10": dict(point=0, lo=-3.0, hi=3.0, equivalent=True)}
        self.assertIn("not equivalence", B.reading("NO-EFFECT", wide)); self.assertIn("does not move", B.reading("NO-EFFECT", narrow))
        self.assertIn("training-run noise", B.reading("KL-FIXES-1SEED-REPLICATED", wide)); self.assertIn("never a pass", B.reading("INCONCLUSIVE", wide))
        L_ = 6.86
        self.assertEqual(B.memprobe_choice([dict(chunk=256, oom=False, peak_gib=6.0)], L_), 256)
        self.assertEqual(B.memprobe_choice([dict(chunk=256, oom=True, peak_gib=7.3), dict(chunk=128, oom=False, peak_gib=5.5)], L_), 128)
        self.assertEqual(B.memprobe_choice([dict(chunk=256, oom=False, peak_gib=6.9), dict(chunk=128, oom=False, peak_gib=6.5)], L_), 128)
        self.assertIsNone(B.memprobe_choice([dict(chunk=256, oom=True, peak_gib=0), dict(chunk=128, oom=False, peak_gib=6.9)], L_))
        self.assertEqual(B.length_auc([10, 10], [5, 5]), 1.0); self.assertEqual(B.length_auc([5], [5]), 0.5); self.assertEqual(B.length_auc([1, 9], [5, 5]), 0.5)

    def test_human_eligibility_exact_rule(self):
        e = lambda c, a=9: B.human_eligible(c, a)
        self.assertFalse(e(cell(5)))                     # primary pass: no human gate
        for d in (6, 7, 8):
            self.assertTrue(e(cell(d)), d)
        self.assertFalse(e(cell(8), 8)); self.assertTrue(e(cell(7), 8))   # Fable fix 3: strictly fewer loops than A_4M (F >= 1)
        self.assertFalse(e(cell(7), None))
        self.assertFalse(e(cell(9), 12))                 # fails by 4
        self.assertFalse(e(cell(7, hit_d=6)))            # also fails on hits
        self.assertTrue(e(cell(7, hit_d=5)))
        self.assertFalse(e(cell(7, thai_ok=False)))
        self.assertFalse(e(cell(7, gates_ok=False)))
        self.assertFalse(e(cell(7, q1_lo=0.0)))
        self.assertFalse(e(cell(0, hit_d=6)))            # fails on hits only
        self.assertFalse(e({}))

    def test_human_pass_line(self):
        f = B.human_pass
        self.assertTrue(f(24, 27, 30, 30)); self.assertTrue(f(24, 24, 30, 30)); self.assertTrue(f(30, 30, 30, 30))
        self.assertFalse(f(23, 20, 30, 30)); self.assertFalse(f(24, 28, 30, 30)); self.assertFalse(f(25, 29, 30, 30))
        self.assertFalse(f(24, 24, 29, 30)); self.assertFalse(f(24, 24, 30, 31))

    def test_deliverable_routes(self):
        D = lambda c, req, h=None, a=9: B.deliverable(c, req, h, a)
        d = D({"K10_4M": cell(0, q1=0.43)}, ["K10"]); self.assertEqual((d["verdict"], d["route"], d["best"], d["provisional"]), ("PASS", "primary", "K10_4M", False))
        d = D({"K10_4M": cell(0, q1=0.43)}, ["K10", "K05"]); self.assertEqual((d["verdict"], d["best"], d["missing"]), ("PASS", "K10_4M", ["K05_4M"]))   # chain 1 stands
        d = D({"K10_4M": cell(4, q1=0.43, rep=True), "K05_4M": cell(3, q1=0.41, rep=True)}, ["K10", "K05"]); self.assertEqual(d["best"], "K05_4M")
        self.assertTrue(d["provisional"]); self.assertIn("REPLICATED", d["label"])
        d = D({"K10_4M": cell(4, q1=0.43, rep=True), "K05_4M": cell(3, q1=0.41, rep=False)}, ["K10", "K05"]); self.assertEqual(d["best"], "K10_4M")
        d = D({"K10_4M": cell(4)}, ["K10"]); self.assertEqual(d["verdict"], "PENDING-REPLICATE")
        d = D({"K10_4M": cell(4, rep=False)}, ["K10"]); self.assertEqual(d["verdict"], "FAIL"); self.assertIn("not replicated", d["label"])
        d = D({}, ["K10"]); self.assertEqual((d["verdict"], d["missing"]), ("INCOMPLETE", ["K10_4M"]))
        d = D({"K10_4M": cell(7)}, ["K10"]); self.assertEqual((d["verdict"], d["human_cell"], d["best"]), ("PENDING-HUMAN", "K10_4M", None))
        d = D({"K10_4M": cell(7)}, ["K10"], {"cell": "K10_4M", "pass": True})
        self.assertEqual((d["verdict"], d["route"], d["best"], d["provisional"], d["label"]), ("PASS", "secondary-human", "K10_4M", True, "PASS-SECONDARY (loop gate failed: +7)"))
        d = D({"K10_4M": cell(7)}, ["K10"], {"cell": "K10_4M", "pass": False}); self.assertEqual(d["verdict"], "FAIL")
        with self.assertRaises(ValueError):
            D({"K10_4M": cell(7)}, ["K10"], {"cell": "K05_4M", "pass": True})
        d = D({"K10_4M": cell(7)}, ["K10"], None, 7); self.assertEqual(d["verdict"], "FAIL")                         # not better than A: no human route
        d = D({"K10_4M": cell(12)}, ["K10"]); self.assertEqual(d["verdict"], "FAIL"); self.assertIn("PARK", B.park_decision(d["verdict"]))
        self.assertIn("replicate", B.park_decision("PENDING-REPLICATE"))


def list_steps(chain):
    r = subprocess.run(["bash", DRIVER, chain], env=dict(os.environ, D3B_LIST="1"), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return [l.split("|") for l in r.stdout.strip().splitlines()]


class Cli(unittest.TestCase):
    def test_every_driver_call_path_parses(self):
        seen = set()
        for chain in ("chain1", "chain2", "ship"):
            for name, kind, est, to, req, args in list_steps(chain):
                self.assertIn(kind, ("gpu", "cpu")); self.assertIn(req, ("req", "opt")); int(est); int(to)
                self.assertLessEqual(int(to), 2700)                                                  # no held step > 45 min
                if args.strip() in ("TESTS", "TRIGGER", "HUMAN"):
                    seen.add(args.strip()); continue
                self.assertEqual(d3b_run.main(["--parse-only"] + args.split()), 0, (chain, name, args)); seen.add(args.split()[0])
        self.assertEqual(seen, {"TESTS", "TRIGGER", "HUMAN", "split3b", "memprobe", "train", "eval", "verdict", "ship"})
        names = [s[0] for s in list_steps("chain2")]
        self.assertLess(names.index("verdict1"), names.index("k05_trigger")); self.assertLess(names.index("k05_trigger"), names.index("trainK05_1M"))
        self.assertLess(names.index("verdict2a"), names.index("K05_4M_q5c")); self.assertLess(names.index("verdict2"), names.index("ship2"))
        c1 = [s[0] for s in list_steps("chain1")]
        self.assertLess(c1.index("memprobe"), c1.index("trainK10_1M")); self.assertLess(c1.index("envcheck"), c1.index("memprobe"))
        self.assertLess(c1.index("base_q5rp"), c1.index("trainK10_1M")); self.assertLess(c1.index("A_4M_q5rp"), c1.index("trainK10_1M"))   # should-fix
        self.assertLess(c1.index("verdict1a"), c1.index("base_q5c")); self.assertLess(c1.index("K10_4M_q5c"), c1.index("verdict1b"))
        self.assertLess(c1.index("verdict1"), c1.index("human_build")); self.assertNotIn("ship1", c1)
        self.assertFalse(any(n.startswith(("trainK05", "K05")) for n in c1))                                    # K10 first (fix 1)

    def test_invalid_command_lines(self):
        for bad in (["eval", "--model", "base", "--part", "gates"], ["eval", "--model", "base", "--part", "q1"], ["eval", "--model", "base", "--ckpt", "4M", "--part", "q5rp"],
                    ["eval", "--model", "A", "--ckpt", "4M", "--part", "gates"], ["eval", "--model", "A", "--ckpt", "1M", "--part", "q5rp"],
                    ["eval", "--model", "A", "--ckpt", "4M", "--part", "q1"], ["eval", "--model", "K05", "--part", "q1"],
                    ["eval", "--model", "K05", "--ckpt", "1M", "--part", "q5rp"], ["eval", "--model", "K10", "--ckpt", "2M", "--part", "klbase"],
                    ["eval", "--model", "K05", "--ckpt", "4M", "--part", "envcheck"], ["--smoke", "split3b"], ["eval", "--model", "A", "--ckpt", "4M", "--part", "q5c"],
                    ["eval", "--model", "K10", "--ckpt", "1M", "--part", "q5c"], ["eval", "--model", "K10", "--ckpt", "2M", "--part", "klgen"], ["eval", "--model", "base", "--part", "klgen"]):
            self.assertEqual(d3b_run.main(["--parse-only"] + bad), 2, bad)
        for bad in (["train", "--arm", "A", "--until", "4M"], ["train", "--arm", "K01", "--until", "4M"], ["eval", "--model", "B", "--ckpt", "4M", "--part", "q5rp"]):
            with self.assertRaises(SystemExit):
                d3b_run.main(["--parse-only"] + bad)

    def test_cli_subprocess_parse_precondition_and_human_usage(self):
        py = sys.executable
        r = subprocess.run([py, os.path.join(HERE, "d3b_run.py"), "--parse-only", "train", "--arm", "K05", "--until", "4M"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        with tempfile.TemporaryDirectory() as d:   # train without memprobe.json -> precondition exit 3 (not exception 1)
            r = subprocess.run([py, os.path.join(HERE, "d3b_run.py"), "--out", d, "--ref", d, "--device", "cpu", "train", "--arm", "K05", "--until", "1M"],
                               capture_output=True, text=True, timeout=120, env=dict(os.environ, LOCALFT_CPU="1"))
            self.assertEqual(r.returncode, 3, r.stdout + r.stderr); self.assertIn("memprobe", r.stderr)
            r = subprocess.run([py, os.path.join(HERE, "d3b_human.py"), "--out", d, "build"], capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 3, r.stderr)                                                       # no verdict.json
            r = subprocess.run([py, os.path.join(HERE, "d3b_human.py"), "--out", d, "score"], capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 2, r.stderr)                                                       # --answers missing

    def test_lockcheck_contract(self):
        J = json.load(open(os.path.join(D3.LINE, "prereg_d3b.json")))
        self.assertIn("status not FROZEN", KB.lockcheck(dict(J, status="DRAFT")))
        Q = dict(J, status="FROZEN test"); Q["locked_sha256"] = KB.locked_sha(Q); Q["code_sha256"] = KB.code_sha()
        self.assertEqual(KB.lockcheck(Q), [])
        Q2 = json.loads(json.dumps(Q)); Q2["human_gate"]["min_usable"] = 20; self.assertIn("locked blocks changed since THRESHOLD-LOCK", KB.lockcheck(Q2))
        Q3 = json.loads(json.dumps(Q)); Q3["code_sha256"]["scripts/d3b_lib.py"] = "0" * 64; self.assertIn("code changed: scripts/d3b_lib.py", KB.lockcheck(Q3))
        for f in ("scripts/d3_lib.py", "scripts/d3_run.py", "scripts/ft_lib.py", "prereg_d3.json", "prereg.json"):
            self.assertIn(f, KB.CODE_FILES)                                                                 # frozen dependencies hashed too


class Driver(unittest.TestCase):
    STUB = r'''name=$1; out=$2
case "$name" in
  split3b) mkdir -p $out; touch $out/split.json ;;
  verdict*) dv=FAIL; [ -n "${PASS_VERDICT:-}" ] && dv=PASS; tr=false; [ -n "${K05_TRIG:-}" ] && tr=true; rn=false; [ -n "${REP_NEED:-}" ] && rn=true
            [ -f $out/eval_q5c_done ] && rn=false
            echo "{\"deliverable_verdict\": \"$dv\", \"k05_triggered\": $tr, \"rep_need_base\": $rn, \"rep_need_K10_4M\": $rn, \"rep_need_K05_4M\": false}" > $out/verdict.json ;;
  K10_4M_q5c) touch $out/eval_q5c_done ;;
esac
[ "$name" = memprobe ] && [ -n "${MEMPROBE_FAIL:-}" ] && exit 5
if [ "$name" = "${TRAIN_OOM:-none}" ]; then
  if [ ! -f $out/oom_once ] || [ -n "${OOM_TWICE:-}" ]; then touch $out/oom_once; echo "$name-oom" >> $out/ran.txt; exit 6; fi
fi
[ "$name" = "${FAIL_AT:-none}" ] && exit 1
[ "$name" = "${SLEEP_AT:-none}" ] && sleep 5
[ "$name" = "${KILL_AT:-none}" ] && kill -9 $$
[ "$name" = "${READ_STDIN_AT:-none}" ] && cat > /dev/null
echo "$name" >> $out/ran.txt
exit 0
'''

    def run_d(self, chain, d, cap=10800, extra=None, dry=True):
        stub = os.path.join(d, "stub.sh"); open(stub, "w").write(self.STUB)
        env = dict(os.environ, D3B_OUT=os.path.join(d, "out"), D3B_CAP=str(cap), D3B_DRY_CMD=stub, D3B_LOCKS=os.path.join(d, "locks"),
                   D3B_PREREG=os.path.join(d, "prereg.json"), D3B_PY="/bin/false")
        os.makedirs(env["D3B_LOCKS"], exist_ok=True)
        if not os.path.exists(env["D3B_PREREG"]):
            json.dump(dict(status="DRAFT"), open(env["D3B_PREREG"], "w"))
        if dry:
            env["D3B_DRY"] = "1"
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
        self.assertIn("-m unittest test_d3b test_d3 test_ft", t)
        self.assertIn("d3b_lock.py check", t)
        self.assertEqual(subprocess.run(["bash", "-n", DRIVER]).returncode, 0)
        for chain in ("chain1", "chain2", "ship"):
            self.assertEqual(list_steps(chain)[0][5], "TESTS")                                       # tests first in every chain
            self.assertEqual(list_steps(chain)[0][1], "gpu")                                         # ... inside the GPU+CPU locks

    def test_guards_approval_frozen_lock(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d("chain1", d, dry=False); self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
            self.assertFalse(os.path.exists(self.out(d, "chain1_used.log")))
            open(self.out(d, "APPROVED_chain1"), "w")
            r = self.run_d("chain1", d, dry=False); self.assertEqual(r.returncode, 5); self.assertIn("not FROZEN", r.stdout)
            json.dump(dict(status="FROZEN test"), open(os.path.join(d, "prereg.json"), "w"))
            r = self.run_d("chain1", d, dry=False, extra=dict(D3B_PY=sys.executable)); self.assertEqual(r.returncode, 5)
            self.assertIn("lockcheck failed", r.stdout); self.assertEqual(self.ran(d), [])

    def test_real_prereg_lock_state(self):   # a DRAFT / THRESHOLD-LOCKED file is refused; a FROZEN file passes the lockcheck
        pre = os.path.join(D3.LINE, "prereg_d3b.json"); J = json.load(open(pre))
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "d3b_lock.py"), "check", pre], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0 if J["status"].startswith("FROZEN") else 1, r.stdout)
        if not J["status"].startswith("FROZEN"):
            with tempfile.TemporaryDirectory() as d:
                os.makedirs(self.out(d)); open(self.out(d, "APPROVED_chain1"), "w")
                r = self.run_d("chain1", d, dry=False, extra=dict(D3B_PREREG=pre)); self.assertEqual(r.returncode, 5); self.assertEqual(self.ran(d), [])

    def test_chain1_fail_path_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d("chain1", d); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            ran = self.ran(d)
            self.assertEqual(ran[:6], ["tests_chain1", "split3b", "envcheck", "base_q5rp", "A_4M_q5rp", "memprobe"])
            self.assertNotIn("base_q5c", ran); self.assertNotIn("K10_4M_q5c", ran)                         # no replicate needed
            self.assertIn("human_build", ran)
            self.assertEqual(ran[-4:], ["base_q5greedy", "A_4M_q5greedy", "K10_4M_q5greedy", "verdict1_final"])
            n = len(self.used(d, "chain1"))
            r = self.run_d("chain1", d); self.assertEqual(r.returncode, 0); self.assertEqual(len(self.used(d, "chain1")), n)
            self.assertIn("skip base_q5c: no base q5c replicate needed", open(self.out(d, "launch.log")).read())
            r = self.run_d("chain2", d); self.assertEqual(r.returncode, 6, r.stdout)                         # K10 not deliverable-grade: park after chain 1
            self.assertNotIn("trainK05_1M", self.ran(d))

    def test_chain1_replicate_steps_run_when_needed(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d("chain1", d, extra=dict(REP_NEED="1")); self.assertEqual(r.returncode, 0, r.stdout)
            ran = self.ran(d); i = ran.index("verdict1a")
            self.assertEqual(ran[i + 1:i + 4], ["base_q5c", "K10_4M_q5c", "verdict1b"])

    def test_k05_triggered_chain2_ships_on_pass(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_d("chain1", d, extra=dict(K05_TRIG="1"))
            r = self.run_d("chain2", d, extra=dict(K05_TRIG="1", PASS_VERDICT="1")); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            ran = self.ran(d); i = ran.index("tests_chain2")
            self.assertEqual(ran[i + 1:i + 4], ["trainK05_1M", "trainK05_2M", "trainK05_4M"])           # chain-1 steps already done
            self.assertEqual(ran[ran.index("verdict2") + 1], "ship2")
            self.assertIn("K05 triggered", open(self.out(d, "launch.log")).read())
            self.assertFalse(any(l[0] == "k05_trigger" for l in self.used(d, "chain2")))              # the trigger costs no seconds

    def test_chain2_runs_leftovers_first(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(self.out(d)); open(self.out(d, "split.json"), "w")
            r = self.run_d("chain2", d, extra=dict(K05_TRIG="1")); self.assertEqual(r.returncode, 0, r.stdout)
            ran = self.ran(d); self.assertLess(ran.index("trainK10_4M"), ran.index("verdict1")); self.assertLess(ran.index("verdict1"), ran.index("trainK05_1M"))
            self.assertNotIn("ship2", ran)

    def test_train_oom_single_retry(self):   # Fable fix 4
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d("chain1", d, extra=dict(TRAIN_OOM="trainK10_2M")); self.assertEqual(r.returncode, 0, r.stdout)
            u = [l for l in self.used(d, "chain1") if l[0] == "trainK10_2M"]; self.assertEqual([l[2] for l in u], ["6", "0"])   # seconds logged twice
            self.assertIn("pre-authorised single resume at chunk 128", open(self.out(d, "launch.log")).read())
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d("chain1", d, extra=dict(TRAIN_OOM="trainK10_2M", OOM_TWICE="1")); self.assertEqual(r.returncode, 1, r.stdout)
            self.assertEqual([l[2] for l in self.used(d, "chain1") if l[0] == "trainK10_2M"], ["6", "6"]); self.assertNotIn("trainK10_4M", self.ran(d))
        with tempfile.TemporaryDirectory() as d:   # exit 6 from a non-train step is a plain failure
            stub_extra = dict(TRAIN_OOM="memprobe"); r = self.run_d("chain1", d, extra=stub_extra); self.assertEqual(r.returncode, 1)

    def test_chain2_and_ship_preconditions(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d("chain2", d); self.assertEqual(r.returncode, 2); self.assertEqual(self.ran(d), [])
            r = self.run_d("ship", d); self.assertEqual(r.returncode, 2); self.assertEqual(self.ran(d), [])
            os.makedirs(self.out(d, "human")); open(self.out(d, "human", "human_result.json"), "w").write("{}")
            r = self.run_d("ship", d, extra=dict(PASS_VERDICT="1")); self.assertEqual(r.returncode, 0, r.stdout)
            self.assertEqual(self.ran(d), ["tests_ship", "verdict_ship", "ship_final"])
        with tempfile.TemporaryDirectory() as d:   # chain 2 declined: ship K10 via the ship chain on a deliverable PASS
            os.makedirs(self.out(d)); open(self.out(d, "verdict.json"), "w").write('{"deliverable_verdict": "PASS"}')
            r = self.run_d("ship", d, extra=dict(PASS_VERDICT="1")); self.assertEqual(r.returncode, 0, r.stdout)

    def test_stop_42_and_optional_skip(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d("chain1", d, cap=90 * 12 // 10 - 1); self.assertEqual(r.returncode, 42); self.assertEqual(self.ran(d), [])
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(self.out(d, "done"))
            for s in [l[0] for l in list_steps("chain1")]:
                if s not in ("base_q5greedy", "A_4M_q5greedy", "K10_4M_q5greedy", "verdict1_final"):
                    open(self.out(d, "done", s + ".done"), "w")
            open(self.out(d, "chain1_used.log"), "w").write("seed %d 0\n" % (10800 - 863))   # 863 < 1.2 x 720
            r = self.run_d("chain1", d); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(self.ran(d), ["base_q5greedy", "verdict1_final"])               # 576 fits, 864 does not; no STOP on optional
            self.assertIn("skip optional K10_4M_q5greedy", open(self.out(d, "launch.log")).read())

    def test_memprobe_fail_stops_before_training(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d("chain1", d, extra=dict(MEMPROBE_FAIL="1")); self.assertEqual(r.returncode, 1)
            self.assertNotIn("trainK10_1M", self.ran(d)); u = self.used(d, "chain1"); self.assertEqual(u[-1][0], "memprobe"); self.assertEqual(u[-1][2], "5")

    def test_exception_1_seconds_logged(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d("chain1", d, extra=dict(FAIL_AT="trainK10_2M")); self.assertEqual(r.returncode, 1)
            u = self.used(d, "chain1"); self.assertEqual(u[-1][0], "trainK10_2M"); self.assertEqual(u[-1][2], "1")
            self.assertTrue(os.path.exists(self.out(d, "done", "trainK10_1M.done"))); self.assertFalse(os.path.exists(self.out(d, "chain1.inflight")))

    def test_timeout_43_seconds_logged(self):
        with tempfile.TemporaryDirectory() as d:
            t0 = time.time()
            r = self.run_d("chain1", d, extra=dict(SLEEP_AT="split3b", D3B_DRY_TIMEOUT="1")); self.assertEqual(r.returncode, 43, r.stdout)
            u = self.used(d, "chain1"); self.assertEqual(u[-1][0], "split3b"); self.assertIn(u[-1][2], ("124", "137")); self.assertLess(time.time() - t0, 10)

    def test_external_kill_is_not_a_timeout(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d("chain1", d, extra=dict(KILL_AT="split3b")); self.assertEqual(r.returncode, 1, r.stdout)
            self.assertEqual(self.used(d, "chain1")[-1][2], "137"); self.assertIn("killed externally", open(self.out(d, "launch.log")).read())

    def test_step_cannot_swallow_the_step_table(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d("chain1", d, extra=dict(READ_STDIN_AT="split3b")); self.assertEqual(r.returncode, 0, r.stdout)
            self.assertEqual(self.ran(d)[-1], "verdict1_final")

    def test_inflight_recovery_charged(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(self.out(d)); open(self.out(d, "chain1.inflight"), "w").write("trainK10_4M %d 2700\n" % (time.time() - 100))
            r = self.run_d("chain1", d); self.assertEqual(r.returncode, 0)
            u = self.used(d, "chain1"); self.assertEqual(u[0][0], "trainK10_4M"); self.assertEqual(u[0][2], "RECOVERED"); self.assertTrue(99 <= int(u[0][1]) <= 110)
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(self.out(d)); open(self.out(d, "chain1.inflight"), "w").write("memprobe %d 600\n" % (time.time() - 86400))
            self.run_d("chain1", d); self.assertEqual(int(self.used(d, "chain1")[0][1]), 600)

    def test_budget_tables_fit_the_cap(self):
        exp = B.P3B["budget"]["worst_case_required_s"]
        c1 = [s for s in list_steps("chain1") if s[4] == "req"]
        c1req = {s[0] for s in c1}
        c2 = [s for s in list_steps("chain2") if s[4] == "req" and s[0] not in c1req]
        sh = [s for s in list_steps("ship") if s[4] == "req"]
        for name, st in (("chain1", c1), ("chain2", c2), ("ship", sh)):
            tot = sum(int(s[2]) for s in st); self.assertEqual(tot, exp[name], name); self.assertLess(tot, 10800)
        opt1 = sum(int(s[2]) for s in list_steps("chain1"))
        self.assertLess(opt1, 10800)                                                                    # chain 1 incl. optional greedy fits one cap


# ===================================================================================== synthetic trees with the REAL json structure
N_Q5 = 200


def _q5_file(prompts, loops, hits, rp, thai=0.94):
    loops, hits = set(loops), set(hits)
    g = []
    for k in range(N_Q5):
        ids = [1000 + k % 50] * (1024 if k in hits else 300)
        g.append(dict(ids=ids, text="คำตอบทดสอบ %d" % k, hit_limit=k in hits, n_new=len(ids), cap=1024, thai_ratio=thai,
                      loop=k in loops, tail_repeat=k in loops))
    return dict(max_new=1024, rep_penalty=rp, prompts_idx=list(prompts), gens=g, summary=D3.summarize(g), _seconds=1.0)


def _nll_file(n, rate, seed, ok_frac=1.0):
    r = np.random.default_rng(seed); ch = r.integers(300, 1500, n).astype(float)
    ok = (np.arange(n) < int(n * ok_frac)).tolist()
    nll = ch * rate * r.normal(1.0, 0.05, n)
    return dict(nll_sum=[float(x) if o else 0.0 for x, o in zip(nll, ok)], chars=[float(x) if o else 0.0 for x, o in zip(ch, ok)],
                ntok=[float(x // 3) for x in ch], ok=ok, _seconds=1.0)


MC_N = {"belebele_th": 900, "xcopa_th": 500, "xnli_th": 1000, "belebele_en": 900, "mmlu_1000": 1000}


def _mc_file(name, acc, seed):
    n = MC_N[name]; r = np.random.default_rng(seed); c = (r.random(n) < acc).astype(int).tolist()
    return dict(correct=c, pred=[0] * n, acc=float(np.mean(c)), n=n, _seconds=1.0)


def _kl_file(mean, n=500):
    nt = [300.0] * n
    return dict(kl_sum=[mean * 300.0] * n, ntok=nt, ok=[True] * n, mean_kl_per_token=mean, _seconds=1.0)


def _klgen_file(mean, prompts):
    r = _kl_file(mean, len(prompts)); r["prompts_idx"] = list(prompts)
    return r


def _meta(arm, lam, name, step):
    return dict(arm=arm, lam=lam, chunk=256, chunk128_resume=None, nominal=name, step=step, total_steps=1310, real_tokens=step * 3000, supervised_tokens=step * 2200,
                train_seconds=step * 2.0, lr_last=0.0, mean_wloss_last20=1.9, mean_wkl_last20=0.1, mean_total_last20=1.95,
                mean_nll_last20=1.9, mean_gnorm_last20=0.5, peak_gib=5.6)


def jw(obj, *p):
    os.makedirs(os.path.dirname(os.path.join(*p)), exist_ok=True)
    with open(os.path.join(*p), "w") as f:
        json.dump(obj, f, ensure_ascii=False)


def write_tree(root, sc):
    """sc: dict(base_loops, a_loops, arms={K05: dict(loops, hits, rate, kl), K10: ...}, a_kl, base_hits). Writes ref/ (D3-like) and out/."""
    ref, out = os.path.join(root, "ref"), os.path.join(root, "out")
    sp3 = json.load(open(D3SPLIT)) if REAL_D3 else dict(q1_test_idx=D1SP["q1_test_idx"], alpaca_idx=D1SP["alpaca_idx"], q5_d3_idx=list(range(200)), sd_pool=[])
    jw(sp3, ref, "split.json")
    q5b = sorted(random.Random(5).sample([i for i in range(len(DT["te_I"])) if D3.q5_like(DT["te_I"][i], DT["te_N"][i])], N_Q5))
    bp = B.blind_positions(N_Q5, 30, 6)
    q5c = sorted(random.Random(8).sample(sorted(set(range(len(DT["te_I"]))) - set(q5b)), N_Q5))
    jw(dict(q1_test_idx=sp3["q1_test_idx"], alpaca_idx=sp3["alpaca_idx"], q5_d3b_idx=q5b, q5_d3_idx=q5b, q5_key_note="x", q5_d3c_idx=q5c, d3_q5_idx=sp3["q5_d3_idx"],
            d1_q5_test_idx=D1SP["q5_test_idx"], blind_positions=bp, n_candidates=2943, n_candidates_q5c=2743, q5_d3b_sha256="x", q5_d3c_sha256="x",
            blind_sha256="x"), out, "split.json")
    if "base_c_loops" in sc:
        jw(_q5_file(q5c, range(sc["base_c_loops"]), range(4), 1.1), out, "eval", "base", "q5c_rp.json")
    base_rate, a_rate = 0.4931, 0.4142
    jw(_nll_file(500, base_rate, 1, 459 / 500), ref, "eval", "base", "q1.json"); jw(_nll_file(300, 0.33, 2), ref, "eval", "base", "alpaca.json")
    jw(_nll_file(500, a_rate, 1, 459 / 500), ref, "eval", "A_4M", "q1.json"); jw(_nll_file(300, 0.306, 2), ref, "eval", "A_4M", "alpaca.json")
    for k, (nm, acc) in enumerate((("belebele_th", .42), ("xcopa_th", .50), ("xnli_th", .32), ("belebele_en", .59), ("mmlu_1000", .44))):
        jw(_mc_file(nm, acc, 10 + k), ref, "eval", "base", nm + ".json"); jw(_mc_file(nm, acc, 10 + k), ref, "eval", "A_4M", nm + ".json")
    jw(_q5_file(q5b, range(sc["base_loops"]), range(sc.get("base_hits", 4)), 1.1), out, "eval", "base", "q5_rp.json")
    jw(_q5_file(q5b, range(17), range(30), 1.0), out, "eval", "base", "q5_greedy.json")
    jw(_q5_file(q5b, range(sc["a_loops"]), range(4 + sc.get("a_hit_d", 0)), 1.1), out, "eval", "A_4M", "q5_rp.json")
    jw(_q5_file(q5b, range(120), range(90), 1.0), out, "eval", "A_4M", "q5_greedy.json")
    jw(_kl_file(sc.get("a_kl", 0.30)), out, "eval", "A_4M", "klbase.json")
    jw(_klgen_file(sc.get("a_klgen", 0.40), q5b), out, "eval", "A_4M", "klgen.json")
    jw(dict(n=25, n_same=25, drift=False, positions=list(range(25)), _seconds=1.0), out, "eval", "base", "envcheck.json")
    for arm, a in sc["arms"].items():
        lam = B.ARMS[arm]
        jw(_q5_file(q5b, range(a["loops"]), range(4 + a.get("hit_d", 0)), 1.1), out, "eval", f"{arm}_4M", "q5_rp.json")
        jw(_q5_file(q5b, range(a.get("greedy", 60)), range(60), 1.0), out, "eval", f"{arm}_4M", "q5_greedy.json")
        jw(_nll_file(500, a.get("rate", 0.42), 1, 459 / 500), out, "eval", f"{arm}_4M", "q1.json"); jw(_nll_file(300, 0.305, 2), out, "eval", f"{arm}_4M", "alpaca.json")
        for k, (nm, acc) in enumerate((("belebele_th", .42), ("xcopa_th", .50), ("xnli_th", .32), ("belebele_en", .59), ("mmlu_1000", .44))):
            jw(_mc_file(nm, acc, 10 + k), out, "eval", f"{arm}_4M", nm + ".json")
        jw(_kl_file(a.get("kl", 0.12)), out, "eval", f"{arm}_4M", "klbase.json")
        jw(_klgen_file(a.get("klgen", 0.30), q5b), out, "eval", f"{arm}_4M", "klgen.json")
        if "c_loops" in a:
            jw(_q5_file(q5c, range(a["c_loops"]), range(4), 1.1), out, "eval", f"{arm}_4M", "q5c_rp.json")
        for nm, st in (("1M", 329), ("2M", 656), ("4M", 1310)):
            jw(_meta(arm, lam, nm, st), out, "arms", arm, f"ckpt_{nm}", "meta.json")
        for nm in ("1M", "2M"):
            jw(_nll_file(500, 0.44, 1, 459 / 500), out, "eval", f"{arm}_{nm}", "q1.json")
    return ref, out


def run_verdict(ref, out, real=False):
    args = ["--out", out, "--ref", ref, "--device", "cpu"] + ([] if real else ["--smoke"]) + ["verdict"]
    rc = d3b_run.main(args); assert rc == 0
    return json.load(open(os.path.join(out, "verdict.json")))


def node_export(page_html, answers_by_id):
    """Run the page's own export function (between the EXPORT markers) under node and return the JSON string it produces."""
    js = page_html[page_html.index("/*EXPORT-BEGIN*/"): page_html.index("/*EXPORT-END*/")]
    data = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', page_html, re.S).group(1).replace("<\\/", "</"))
    prog = js + "\nprocess.stdout.write(buildExport(%s, %s, %s));" % (json.dumps(data["page_id"]), json.dumps(answers_by_id), json.dumps([i["id"] for i in data["items"]]))
    r = subprocess.run(["node", "-e", prog], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return r.stdout, data


@unittest.skipUnless(REAL_D3, "needs the real D3 files for the structure check")
class StructureMatchesReal(unittest.TestCase):
    """The synthetic generators produce exactly the key structure of the real D3 files (and of the real klbase function)."""
    def test_keys(self):
        d = D3.DEFAULT_OUT
        real_q5 = json.load(open(os.path.join(d, "eval", "base", "q5_rp.json"))); syn = _q5_file(range(N_Q5), [1], [2], 1.1)
        self.assertEqual(set(real_q5), set(syn)); self.assertEqual(set(real_q5["gens"][0]), set(syn["gens"][0])); self.assertEqual(set(real_q5["summary"]), set(syn["summary"]))
        self.assertEqual(len(real_q5["gens"]), N_Q5)
        for f, s in (("q1", _nll_file(500, 0.4, 0)), ("alpaca", _nll_file(300, 0.3, 0))):
            r = json.load(open(os.path.join(d, "eval", "base", f + ".json"))); self.assertEqual(set(r), set(s)); self.assertEqual(len(r["ok"]), len(s["ok"]))
        for nm in MC_N:
            r = json.load(open(os.path.join(d, "eval", "base", nm + ".json"))); s = _mc_file(nm, 0.5, 0)
            self.assertEqual(set(r), set(s)); self.assertEqual(r["n"], s["n"])
        pm = tiny_peft()
        real_kl = B.eval_klbase(pm, pm.base_model.model, TOK, ROWS, "cpu", 300); real_kl["_seconds"] = 0
        self.assertEqual(set(real_kl), set(_kl_file(0.1)))
        rm = json.load(open(os.path.join(d, "arms", "A", "ckpt_4M", "meta.json")))
        self.assertTrue({"nominal", "step", "total_steps", "real_tokens", "supervised_tokens", "train_seconds", "peak_gib", "mean_wloss_last20"} <= set(_meta("K05", .5, "4M", 1310)) & set(rm))


@unittest.skipUnless(REAL_D3, "needs the real D3 split for the synthetic tree")
class ScorerEndToEnd(unittest.TestCase):
    def test_k10_pass_point_replicate_then_k05(self):
        with tempfile.TemporaryDirectory() as d:
            sc = dict(base_loops=0, a_loops=9, arms={"K10": dict(loops=3)})
            ref, out = write_tree(d, sc); v = run_verdict(ref, out)
            self.assertEqual(v["tier_kl_4M"]["K10"], "PASS-POINT"); self.assertEqual(v["outcome"], "INCOMPLETE")      # replicate pending
            self.assertEqual(v["deliverable_verdict"], "PENDING-REPLICATE"); self.assertTrue(v["rep_need_base"]); self.assertTrue(v["rep_need_K10_4M"])
            self.assertFalse(v["k05_triggered"]); self.assertIn("replicate", v["park_decision"])
            sc.update(base_c_loops=0); sc["arms"]["K10"]["c_loops"] = 4                                             # pooled D = 7 <= 10
            ref, out = write_tree(d, sc); v = run_verdict(ref, out)
            self.assertEqual(v["outcome"], "INCOMPLETE")                                                             # K05 now required (fix 1)
            self.assertEqual(v["label_k10_only"], "KL-FIXES-1SEED-REPLICATED")
            self.assertEqual(v["cells"]["K10_4M"]["replicate"]["pooled_loop_d"], 7); self.assertFalse(v["rep_need_base"])
            self.assertEqual((v["deliverable_verdict"], v["deliverable_route"], v["deliverable_best"], v["deliverable_missing"]), ("PASS", "primary", "K10_4M", ["K05_4M"]))
            self.assertTrue(v["k05_triggered"]); self.assertEqual(v["required_arms"], ["K10", "K05"]); self.assertIn("0.05", v["false_pass_note"])
            self.assertIsNone(v["reading"]); self.assertIn("K10", v["retained_q1_fraction"]); self.assertIn("klgen_K10_over_A", v["kl_ratios"])
            self.assertEqual(v["predictions_observed"]["P1"], True); self.assertEqual(v["predictions_observed"]["P9"], True)    # klgen 0.30/0.40 = 0.75 > klbase 0.12/0.30 = 0.40
            sc["arms"]["K05"] = dict(loops=2, rate=0.41)                                                           # lighter dose, lower q1
            ref, out = write_tree(d, sc); v = run_verdict(ref, out)
            self.assertEqual(v["tier_kl_4M"]["K05"], "PASS-CONFIRMED"); self.assertEqual(v["deliverable_best"], "K05_4M")
            self.assertEqual(v["outcome"], "KL-FIXES-1SEED-CONFIRMED"); self.assertTrue(v["counts_as_kl_evidence"]); self.assertIsNone(v["label_k10_only"])   # suffix = lead (deliverable) cell
            self.assertIn("training-run noise", v["reading"])
            self.assertEqual(v["deliverable_missing"], []); self.assertIn("dose_rp_loop_K05_minus_K10", v["secondary_no_rule"])
            for k in ("deliverable_verdict", "deliverable_best", "deliverable_tier", "deliverable_provisional"):
                self.assertIn(k, v)                                                                                  # the inherited ship reads these keys

    def test_replicate_fail_is_deliverable_fail(self):
        with tempfile.TemporaryDirectory() as d:
            ref, out = write_tree(d, dict(base_loops=0, a_loops=9, base_c_loops=0, arms={"K10": dict(loops=3, c_loops=12)}))
            v = run_verdict(ref, out)
            self.assertEqual(v["outcome"], "KL-FIXES-1SEED-NOT-REPLICATED"); self.assertFalse(v["counts_as_kl_evidence"])
            self.assertEqual(v["deliverable_verdict"], "FAIL"); self.assertIsNone(v["human_cell"]); self.assertFalse(v["k05_triggered"])
            self.assertIn("PARK", v["park_decision"])

    def test_human_route_floor_and_scoring(self):
        with tempfile.TemporaryDirectory() as d:
            ref, out = write_tree(d, dict(base_loops=0, a_loops=9, arms={"K10": dict(loops=7)}))
            v = run_verdict(ref, out)
            self.assertEqual(v["outcome"], "NO-EFFECT"); self.assertIn("does not move", v["reading"])          # nested loops 7 vs 9: interval inside [-5, 5]
            self.assertEqual((v["deliverable_verdict"], v["human_cell"]), ("PENDING-HUMAN", "K10_4M")); self.assertEqual(v["human_eligible"]["K10_4M"], True)
            self.assertEqual(H.main(["--out", out, "build"]), 0)
            html = open(os.path.join(out, "human", "page.html")).read(); key = json.load(open(os.path.join(out, "human", "key.json")))
            self.assertEqual(len(key["items"]), 60); self.assertEqual(sum(it["src"] == "kl" for it in key["items"].values()), 30)
            for leak in ('"src"', "K10", '"loop"', '"hit_limit"', "blind read"):
                self.assertNotIn(leak, html)                                                                              # source-masked
            self.assertIn("source-masked", html); self.assertIn("Factual accuracy is NOT judged", html)
            self.assertTrue(0.0 <= key["length_auc"] <= 1.0)
            self.assertEqual(H.main(["--out", out, "build"]), 0)                                                         # idempotent
            kl_ids = sorted(i for i, it in key["items"].items() if it["src"] == "kl"); b_ids = sorted(i for i, it in key["items"].items() if it["src"] == "base")
            flagged_kl = sum(1 for i in kl_ids if key["items"][i]["loop"] or key["items"][i]["hit_limit"])
            flagged_b = sum(1 for i in b_ids if key["items"][i]["loop"] or key["items"][i]["hit_limit"])
            ans = {i: "usable" for i in kl_ids}; ans.update({i: ("usable" if n < 27 else "not_usable") for n, i in enumerate(b_ids)})
            exp, data = node_export(html, ans)                                                                           # the page's own export
            self.assertEqual(data["page_id"], key["page_id"])
            af = os.path.join(d, "answers.json"); open(af, "w").write(exp)
            part = os.path.join(d, "part.json"); pa = json.loads(exp); pa["answers"].pop(kl_ids[0]); open(part, "w").write(json.dumps(pa))
            with self.assertRaises(H.Pre):
                H.main(["--out", out, "score", "--answers", part])                                                      # incomplete refused
            self.assertEqual(H.main(["--out", out, "score", "--answers", af]), 0)
            hr = json.load(open(os.path.join(out, "human", "human_result.json")))
            base_u = sum(1 for n, i in enumerate(b_ids) if n < 27 and not (key["items"][i]["loop"] or key["items"][i]["hit_limit"]))
            self.assertEqual((hr["kl_usable_raw"], hr["kl_usable"], hr["base_usable"]), (30, 30 - flagged_kl, base_u))   # detector floor
            self.assertEqual(hr["pass"], B.human_pass(30 - flagged_kl, base_u, 30, 30)); self.assertEqual(hr["read"], "source-masked (not blind)")
            self.assertIn("length_auc", hr)
            self.assertEqual(H.main(["--out", out, "score", "--answers", af]), 0)                                        # same answers: no-op
            pa = json.loads(exp); pa["answers"][kl_ids[0]] = "not_usable"; open(part, "w").write(json.dumps(pa))
            with self.assertRaises(H.Pre):
                H.main(["--out", out, "score", "--answers", part])                                                      # no re-scoring
            v = run_verdict(ref, out)
            if hr["pass"]:
                self.assertEqual((v["deliverable_verdict"], v["deliverable_route"], v["deliverable_label"]), ("PASS", "secondary-human", "PASS-SECONDARY (loop gate failed: +7)"))
            else:
                self.assertEqual(v["deliverable_verdict"], "FAIL")
            self.assertEqual(v["outcome"], "NO-EFFECT"); self.assertFalse(v["counts_as_kl_evidence"])                    # the read never changes the label
            self.assertGreaterEqual(flagged_kl + flagged_b, 0)

    def test_human_fail_parks(self):
        with tempfile.TemporaryDirectory() as d:
            ref, out = write_tree(d, dict(base_loops=0, a_loops=9, arms={"K10": dict(loops=8)}))
            v = run_verdict(ref, out); self.assertEqual(v["human_cell"], "K10_4M")
            H.main(["--out", out, "build"]); key = json.load(open(os.path.join(out, "human", "key.json")))
            html = open(os.path.join(out, "human", "page.html")).read()
            ans = {i: ("usable" if (it["src"] == "base" or int(i[1:]) % 4) else "not_usable") for i, it in key["items"].items()}
            exp, _ = node_export(html, ans); af = os.path.join(d, "a.json"); open(af, "w").write(exp)
            H.main(["--out", out, "score", "--answers", af])
            hr = json.load(open(os.path.join(out, "human", "human_result.json"))); self.assertFalse(hr["pass"])
            v = run_verdict(ref, out); self.assertEqual(v["deliverable_verdict"], "FAIL"); self.assertIn("PARK", v["park_decision"])

    def test_not_better_than_a_has_no_human_route(self):   # Fable fix 3
        with tempfile.TemporaryDirectory() as d:
            ref, out = write_tree(d, dict(base_loops=0, a_loops=8, arms={"K10": dict(loops=8)}))
            v = run_verdict(ref, out); self.assertFalse(v["human_eligible"]["K10_4M"]); self.assertEqual(v["deliverable_verdict"], "FAIL")

    def test_other_labels(self):
        with tempfile.TemporaryDirectory() as d:
            ref, out = write_tree(d, dict(base_loops=21, a_loops=30, arms={"K10": dict(loops=22)})); v = run_verdict(ref, out)
            self.assertEqual(v["outcome"], "INVALID-BASE"); self.assertFalse(v["k05_triggered"]); self.assertEqual(v["deliverable_verdict"], "NO-VERDICT (INVALID-BASE)")
        cases = [
                 (dict(base_loops=0, a_loops=4, base_c_loops=0, arms={"K10": dict(loops=3, c_loops=2)}), "KL-PASS-A-ALSO-PASSES-REPLICATED"),
                 (dict(base_loops=0, a_loops=30, arms={"K10": dict(loops=12)}), "KL-HELPS-NOT-ENOUGH"),
                 (dict(base_loops=0, a_loops=9, a_kl=0.10, arms={"K10": dict(loops=9, kl=0.2)}), "INVALID-ANCHOR"),
                 (dict(base_loops=0, a_loops=9, base_c_loops=0, arms={"K10": dict(loops=3, rate=0.47, c_loops=3)}), "KL-FIXES-1SEED-REPLICATED-COSTLY"),
                 (dict(base_loops=0, a_loops=9, arms={"K10": dict(loops=0)}), "KL-FIXES-1SEED-CONFIRMED")]
        for sc, lab in cases:
            with tempfile.TemporaryDirectory() as d:
                ref, out = write_tree(d, sc); v = run_verdict(ref, out)
                got = v["label_k10_only"] if v["k05_triggered"] else v["outcome"]           # a deliverable-grade K10 pass makes K05 required
                self.assertEqual(got, lab, (sc, v["outcome"], v["label_k10_only"]))
                if v["k05_triggered"]:
                    self.assertEqual(v["outcome"], "INCOMPLETE")
        with tempfile.TemporaryDirectory() as d:   # INCONCLUSIVE: loops on prompts disjoint from A's -> point gain 3, interval includes 0
            ref, out = write_tree(d, dict(base_loops=0, a_loops=12, arms={"K10": dict(loops=9)}))
            p = os.path.join(out, "eval", "K10_4M", "q5_rp.json"); q = json.load(open(p))
            for k, g in enumerate(q["gens"]):
                g["loop"] = 100 <= k < 109
            q["summary"] = D3.summarize(q["gens"]); json.dump(q, open(p, "w"))
            v = run_verdict(ref, out); self.assertEqual(v["outcome"], "INCONCLUSIVE"); self.assertFalse(v["counts_as_kl_evidence"])
            self.assertEqual(v["deliverable_verdict"], "FAIL")

    def test_real_mode_integrity_marks_changed_references(self):
        with tempfile.TemporaryDirectory() as d:
            ref, out = write_tree(d, dict(base_loops=0, a_loops=9, arms={"K10": dict(loops=0)}))
            v = run_verdict(ref, out, real=True)                     # synthetic references do not match the frozen D3 sha256s
            self.assertFalse(v["reference_integrity"]["ok"]); self.assertEqual(len(v["reference_integrity"]["mismatched"]), 14)
            self.assertEqual(v["outcome"], "INCOMPLETE")


@unittest.skipUnless(REAL_D3, "needs the real D3 split (smoke references)")
class FallbackTiny(unittest.TestCase):
    """Fable fix 4 on the tiny model (CPU, test hooks active only with --smoke): memprobe falls back to chunk 128; a training OOM at
    chunk 256 writes the marker and exits 6; the re-run resumes from state.pt at chunk 128 and records it in meta.json."""
    @classmethod
    def setUpClass(cls):
        import d3_run
        cls.tmp = tempfile.mkdtemp(); cls.ref = os.path.join(cls.tmp, "ref")
        assert d3_run.main(["--out", cls.ref, "--smoke", "split"]) == 0

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_memprobe_fallback(self):
        out = os.path.join(self.tmp, "o1"); base = ["--out", out, "--ref", self.ref, "--smoke"]
        os.environ["D3B_FAKE_PROBE_OOM"] = "1"
        try:
            self.assertEqual(d3b_run.main(base + ["memprobe"]), 0)
        finally:
            del os.environ["D3B_FAKE_PROBE_OOM"]
        mp = json.load(open(os.path.join(out, "memprobe.json")))
        self.assertEqual(mp["chosen_chunk"], 128); self.assertEqual([a["chunk"] for a in mp["attempts"]], [256, 128])
        self.assertTrue(mp["attempts"][0]["oom"]); self.assertIn("reserved_gib", mp["attempts"][1])

    def test_training_oom_resume_at_128(self):
        out = os.path.join(self.tmp, "o2"); base = ["--out", out, "--ref", self.ref, "--smoke"]
        self.assertEqual(d3b_run.main(base + ["memprobe"]), 0)
        self.assertEqual(json.load(open(os.path.join(out, "memprobe.json")))["chosen_chunk"], 256)
        os.environ["D3B_FAKE_OOM_STEP"] = "3"
        try:
            self.assertEqual(d3b_run.main(base + ["train", "--arm", "K10", "--until", "4M"]), 6)
            mk = json.load(open(os.path.join(out, "arms", "K10", "chunk128_resume.json")))
            self.assertEqual((mk["oom_at_step"], mk["chunk_before"]), (3, 256)); self.assertIn(mk["last_state_step"], (2, 3))   # every-2 save or a checkpoint save
            self.assertEqual(d3b_run.main(base + ["train", "--arm", "K10", "--until", "4M"]), 0)          # hook inactive at chunk 128
        finally:
            del os.environ["D3B_FAKE_OOM_STEP"]
        m1 = json.load(open(os.path.join(out, "arms", "K10", "ckpt_1M", "meta.json"))); m4 = json.load(open(os.path.join(out, "arms", "K10", "ckpt_4M", "meta.json")))
        self.assertEqual(m4["chunk"], 128); self.assertEqual(m4["chunk128_resume"]["oom_at_step"], 3); self.assertEqual(m4["lam"], 1.0)
        self.assertIn(m1["chunk"], (128, 256))


@unittest.skipUnless(os.environ.get("D3B_SMOKE_TEST") == "1", "slow end-to-end tiny-model smoke (set D3B_SMOKE_TEST=1)")
class Smoke(unittest.TestCase):
    def test_every_command_tiny(self):
        import d3_run
        with tempfile.TemporaryDirectory() as d:
            ref, out = os.path.join(d, "ref"), os.path.join(d, "out")
            for a in (["split"], ["train", "--arm", "A", "--until", "1M"], ["train", "--arm", "A", "--until", "2M"], ["train", "--arm", "A", "--until", "4M"],
                      ["eval", "--model", "base", "--part", "gates"], ["eval", "--model", "base", "--part", "q5rp"], ["eval", "--model", "A", "--ckpt", "4M", "--part", "gates"]):
                self.assertEqual(d3_run.main(["--out", ref, "--smoke"] + a), 0, a)               # D3-produced references (frozen code)
            base = ["--out", out, "--ref", ref, "--smoke"]
            seq = [["split3b"], ["eval", "--model", "base", "--part", "envcheck"], ["memprobe"]]
            seq += [["train", "--arm", "K10", "--until", c] for c in ("1M", "2M", "4M")]
            seq += [["eval", "--model", "base", "--part", p] for p in ("q5rp", "q5greedy", "q5c")]
            seq += [["eval", "--model", "A", "--ckpt", "4M", "--part", p] for p in ("q5rp", "q5greedy", "klbase", "klgen")]
            seq += [["eval", "--model", "K10", "--ckpt", "4M", "--part", p] for p in ("q5rp", "q5greedy", "gates", "klbase", "klgen", "q5c")]
            seq += [["eval", "--model", "K10", "--ckpt", c, "--part", "q1"] for c in ("1M", "2M")]
            seq += [["verdict"]]
            for a in seq:
                self.assertEqual(d3b_run.main(base + a), 0, a)
            v = json.load(open(os.path.join(out, "verdict.json")))
            if v["k05_triggered"]:
                for a in [["train", "--arm", "K05", "--until", c] for c in ("1M", "2M", "4M")] + \
                         [["eval", "--model", "K05", "--ckpt", "4M", "--part", p] for p in ("q5rp", "q5greedy", "gates", "klbase", "klgen", "q5c")] + [["verdict"]]:
                    self.assertEqual(d3b_run.main(base + a), 0, a)
                v = json.load(open(os.path.join(out, "verdict.json")))
            else:   # plumbing only: exercise lambda 0.5 and the per-lambda state even when K05 is not triggered
                self.assertEqual(d3b_run.main(base + ["train", "--arm", "K05", "--until", "1M"]), 0)
                self.assertEqual(json.load(open(os.path.join(out, "arms", "K05", "ckpt_1M", "meta.json")))["lam"], 0.5)
            self.assertEqual(H.main(["--out", out, "build"]), 0)
            self.assertEqual(d3b_run.main(base + ["ship"]), 0)
            self.assertEqual(d3b_run.main(base + ["train", "--arm", "K10", "--until", "4M"]), 0)   # resume no-op
            self.assertTrue(os.path.exists(os.path.join(out, "arms", "K10", "state.pt")))
            self.assertTrue(json.load(open(os.path.join(out, "memprobe.json")))["ok"])
            meta = json.load(open(os.path.join(out, "arms", "K10", "ckpt_4M", "meta.json")))
            self.assertEqual((meta["lam"], meta["chunk"]), (1.0, 256)); self.assertGreaterEqual(meta["mean_wkl_last20"], 0.0)
            # the files the real code wrote have the structure the synthetic scorer test uses
            self.assertEqual(set(json.load(open(os.path.join(out, "eval", "K10_4M", "klbase.json")))), set(_kl_file(0.1)))
            self.assertEqual(set(json.load(open(os.path.join(out, "eval", "K10_4M", "klgen.json")))), set(_klgen_file(0.1, [1])))
            s_ = _q5_file(range(N_Q5), [], [], 1.1)
            for f in (("K10_4M", "q5_rp.json"), ("K10_4M", "q5c_rp.json"), ("base", "q5c_rp.json")):
                q = json.load(open(os.path.join(out, "eval", *f))); self.assertEqual(set(q), set(s_), f); self.assertEqual(set(q["gens"][0]), set(s_["gens"][0]), f)
            self.assertEqual(set(json.load(open(os.path.join(out, "eval", "base", "envcheck.json")))), {"n", "n_same", "drift", "positions", "_seconds", "versions"})
            self.assertEqual(set(meta), set(_meta("K05", .5, "4M", 1310)))
            self.assertTrue(json.load(open(os.path.join(out, "eval", "base", "envcheck.json")))["n_same"] >= 0)
            self.assertIn(v["outcome"].replace("-COSTLY", ""), ("INVALID-BASE", "INCOMPLETE", "INVALID-ANCHOR", "KL-PASS-A-ALSO-PASSES", "KL-FIXES-1SEED",
                                                                "KL-PASS-FACTOR-UNRESOLVED", "KL-HELPS-NOT-ENOUGH", "NO-EFFECT", "INCONCLUSIVE"))


if __name__ == "__main__":
    unittest.main()
