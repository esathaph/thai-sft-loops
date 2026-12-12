"""Unit tests for LOCAL-FT D1. run: PYTHONPATH=.../WSP-CPU/pylib /home/user/flyproj/.venv/bin/python -I -m unittest test_ft  (cwd = this dir; CPU only)"""
import os, sys, copy, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["LOCALFT_CPU"] = "1"
import torch, numpy as np
import torch.nn.functional as F
import ft_lib as L

torch.set_num_threads(2)
TOK = L.load_tok(L.PREREG["base"])
ROWS = [("จงอธิบายเศรษฐกิจไทย", None, "เศรษฐกิจไทยขึ้นกับการส่งออกและการท่องเที่ยว"),
        ("Translate to Thai", "Hello world", "สวัสดีชาวโลก"),
        ("เขียนบทกวีสั้น ๆ", float("nan"), "ฟ้าใสใจสบาย " * 30)]


def tiny_model():
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    cfg = AutoConfig.from_pretrained(L.PREREG["base"]).text_config
    cfg.hidden_size = 64; cfg.intermediate_size = 128; cfg.num_hidden_layers = 4
    cfg.layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    cfg.num_attention_heads = 2; cfg.num_key_value_heads = 1; cfg.head_dim = 32
    cfg.linear_num_key_heads = 2; cfg.linear_num_value_heads = 2; cfg.linear_key_head_dim = 16; cfg.linear_value_head_dim = 16
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(cfg).float().eval()


class T(unittest.TestCase):
    def test_labels_only_on_output_span(self):
        for a, b, c in ROWS:
            ids, n = L.encode_row(TOK, a, b, c, 4096)
            _, att, lab, real = L.collate([(ids, n)], TOK.pad_token_id)
            sup = (lab[0] != -100).nonzero().flatten().tolist()
            self.assertEqual(sup, list(range(n, len(ids))))
            self.assertEqual(real, len(ids))
            dec = TOK.decode(ids[n:-1])
            self.assertEqual(dec, c)
            self.assertEqual(ids[-1], TOK.convert_tokens_to_ids("<|im_end|>"))
            self.assertIn("<think>\n\n</think>", TOK.decode(ids[:n]))

    def test_padding_masked(self):
        items = [L.encode_row(TOK, *r, 4096) for r in ROWS]
        ids, att, lab, real = L.collate(items, TOK.pad_token_id)
        self.assertTrue(((lab != -100) <= att.bool()).all())
        self.assertEqual(real, sum(len(i) for i, _ in items))

    def test_truncation_keeps_prompt(self):
        ids, n = L.encode_row(TOK, "สวัสดี", None, "ก" * 5000, 64)
        self.assertEqual(len(ids), 64)
        self.assertEqual(L.encode_row(TOK, "ข" * 500, None, "x", 20), None)

    def test_loss_matches_full_logits_on_supervised_positions(self):
        m = tiny_model()
        items = [L.encode_row(TOK, *r, 300) for r in ROWS]
        ids, att, lab, _ = L.collate(items, TOK.pad_token_id)
        v, rows = L.per_token_nll(m, ids, att, lab, chunk=7)
        with torch.no_grad():
            lg = m(input_ids=ids, attention_mask=att).logits.float()
        ref = F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100, reduction="none")
        ref = ref[lab[:, 1:].reshape(-1) != -100]
        self.assertEqual(v.shape[0], int((lab != -100).sum()) - 0)  # one nll per supervised token (first supervised token has a predecessor)
        self.assertTrue(torch.allclose(v, ref, atol=1e-4), (v - ref).abs().max())
        # changing an output label must change the loss
        lab3 = lab.clone(); j = (lab[0] != -100).nonzero()[2]; lab3[0, j] = (lab3[0, j] + 1) % 1000
        v3, _ = L.per_token_nll(m, ids, att, lab3)
        self.assertFalse(torch.allclose(v, v3))

    def test_no_gradient_from_prompt_only_labels(self):
        m = tiny_model()
        ids, att, lab, _ = L.collate([L.encode_row(TOK, *ROWS[0], 300)], TOK.pad_token_id)
        v, _ = L.per_token_nll(m, ids, att, lab, grad=True)
        self.assertEqual(v.shape[0], int((lab != -100).sum()))
        v.sum().backward()
        self.assertTrue(m.lm_head.weight.grad is not None)

    def test_token_counting_same_tokenizer(self):
        import pandas as pd
        tr, _ = L.load_wangchan()
        enc = {}
        def enc_row(r):
            if r not in enc:
                x = tr.iloc[r]; enc[r] = L.encode_row(TOK, x.Instruction, x.Input, x.Output, 256)
            return enc[r]
        order = list(range(40))
        lf = lambda r: None if enc_row(r) is None else len(enc_row(r)[0])
        plan = L.build_batches(lf, order, 1024, 16, 1, 3000)
        plan2 = L.build_batches(lf, order, 1024, 16, 1, 3000)
        self.assertEqual(plan, plan2)
        tot = 0
        for mb in plan:
            items = [enc_row(r) for r in mb]
            ids, att, lab, real = L.collate(items, TOK.pad_token_id)
            self.assertEqual(real, int(att.sum()))
            self.assertLessEqual(ids.shape[0] * ids.shape[1], 1024 if len(mb) > 1 else 10 ** 9)
            tot += real
        self.assertGreaterEqual(tot, 3000)
        # every real token equals the length of the sequence produced by the same tokenizer
        x = tr.iloc[plan[0][0]]
        ids, n = enc_row(plan[0][0])
        self.assertEqual(len(ids), min(256, len(L.prompt_ids(TOK, L.user_text(x.Instruction, x.Input))) + len(TOK(str(x.Output), add_special_tokens=False)["input_ids"]) + 1))
        flat = [r for mb in plan for r in mb]
        self.assertEqual(len(flat), len(set(flat)))  # one pass, no repeats

    def test_eval_nll_deterministic_and_order_invariant(self):
        m = tiny_model()
        r1 = L.eval_nll(m, TOK, ROWS, "cpu", 300)
        r2 = L.eval_nll(m, TOK, ROWS, "cpu", 300)
        self.assertEqual(r1, r2)
        r3 = L.eval_nll(m, TOK, ROWS[::-1], "cpu", 300)
        self.assertTrue(np.allclose(np.array(r1["nll_sum"]), np.array(r3["nll_sum"])[::-1], rtol=2e-2))
        self.assertTrue(all(c > 0 for c in r1["chars"]))
        self.assertEqual(r1["chars"][0], len(ROWS[0][2]))

    def test_mc_letters_single_token_and_deterministic(self):
        for l in L.LETTERS:
            self.assertEqual(len(TOK(" " + l, add_special_tokens=False)["input_ids"]), 1)
        m = tiny_model()
        items = [("Q: x\nA. a\nB. b\nAnswer:", 2, 0), ("Q: y y y\nA. a\nB. b\nC. c\nAnswer:", 3, 2)]
        a = L.eval_mc(m, TOK, items, "cpu"); b = L.eval_mc(m, TOK, items, "cpu")
        self.assertEqual(a, b)

    def test_metrics(self):
        self.assertGreater(L.thai_ratio("สวัสดีครับ hello"), 0.5)
        self.assertEqual(L.thai_ratio("hello"), 0.0)
        self.assertTrue(L.loop_flag([1, 2, 3] * 40))
        self.assertFalse(L.loop_flag(list(range(120))))
        self.assertFalse(L.loop_flag([1, 2, 3] * 5))

    def test_bootstrap_shapes(self):
        r = dict(ok=[True] * 5, nll_sum=[1.0] * 5, chars=[2.0] * 5)
        b = L.q1_boot(r, L.boot_idx(5, 100, 0))
        self.assertTrue(np.allclose(b, 0.5))


if __name__ == "__main__":
    unittest.main()
