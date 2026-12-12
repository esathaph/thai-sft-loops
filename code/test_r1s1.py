"""Fast CPU tests for LOCAL-FT R1 Step 1 (DRAFT). Run: /home/user/flyproj/.venv/bin/python -m unittest test_r1s1 (from scripts/).
Covers: constants vs D3/D3b/AHA, Step 0 definitions copied verbatim, q5e freshness on the real data, edit construction (THINK rank-1,
random orthogonal controls, PDHG LP, layer rank), the overlay bit-identity contract on a tiny peft model, metrics and labels, the power
choice, CLI parse of every driver call path, the driver (guards, resume, STOP 42, optional skip, exception 1, precondition 3, timeout 43,
external kill 1, stdin isolation, in-flight recovery, chain order, budgets), and an end-to-end scorer test on synthetic trees with the real
JSON structure (generators checked against the real D3b files). The tiny-model smoke of every GPU command runs only with R1S1_SMOKE_TEST=1."""
import os, sys, json, ast, inspect, random, subprocess, tempfile, shutil, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["LOCALFT_CPU"] = "1"      # as test_d3/d3b/d3c: CPU kernel fallbacks before ft_lib is imported
import numpy as np
import d3_lib as D3
import d3b_lib as B
import r1s1_lib as S
import r1s1_run as RUN

LINE = S.LINE
DRIVER = os.path.join(HERE, "queue_r1s1.sh")
PY = sys.executable
D3B_EVAL = os.path.join(LINE, "results", "d3b", "eval")


def chain_steps(chain):
    r = subprocess.run(["bash", DRIVER, chain], env=dict(os.environ, R1S1_LIST="1"), capture_output=True, text=True, timeout=30)
    return [l.split("|") for l in r.stdout.strip().splitlines()]


class Constants(unittest.TestCase):
    def test_generation_and_gates_match_d3_d3b(self):
        g = S.P1S["generation"]
        self.assertEqual(g["cuda_memory_fraction"], D3.P3["generation"]["cuda_memory_fraction"])
        self.assertEqual(g["decodings"], D3.P3["generation"]["q5_decodings"])
        t = S.G["deploy_rp_n400"]; G3 = D3.G3
        self.assertEqual((t["loop_max_rise"], t["hit_max_rise"]), (2 * G3["q5_loop_max_rise_count"], 2 * G3["q5_hit_max_rise_count"]))
        self.assertEqual(t["thai_max_drop"], G3["q5_thai_ratio_max_drop"])
        self.assertEqual(S.G["base_invalid_rp_loops_n400"], 2 * G3["base_invalid_rp_loops"])
        self.assertEqual(B.P3B["kill_lines_params"]["kl_cost_factor"], 0.75)            # the edit-cost factor reuses D3b's kl_cost
        self.assertEqual(S.P1S["data"]["n_q5e"], S.P1S["outcomes"]["primary"]["n"])
        self.assertEqual(S.P1S["power"]["choice"]["n"], S.P1S["outcomes"]["primary"]["n"])

    def test_lp_hyperparameters_are_ahas(self):
        lp = S.EDITS["lp"]   # AHA configs/qwen3.5-0.8b.json lp {eps 1.0, k 8, mult 4}; edit.py pdhg C 10, omega 100, v_max 10, 20000 iters
        self.assertEqual((lp["eps"], lp["k"], lp["mult"], lp["C"], lp["pdhg_omega"], lp["v_max"], lp["pdhg_iters"]), (1.0, 8, 4.0, 10.0, 100.0, 10.0, 20000))
        self.assertEqual((lp["max_loop_rows"], lp["max_prod_rows"], lp["n_layers"]), (4000, 8000, 2))
        self.assertEqual(S.EDITS["think"]["layers"], [15, 19])

    def test_arms_contrasts_consistent(self):
        A = S.ARMS
        for arm in A["list"] + A["extra_random_required_if_positive_chain3"]:
            self.assertIn(arm, A["adapter"]); self.assertIn(arm, A["edit"])
        ids = [c["id"] for c in S.CON["primary"] + S.CON["secondary"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual([c["id"] for c in S.CON["primary"]], ["C1", "C2"]); self.assertEqual(S.CON["level_primary"], 0.975)
        for c in S.CON["primary"] + S.CON["secondary"]:
            self.assertIn(c["ref"], A["list"]); self.assertIn(c["arm"], A["list"])

    def test_reuse_sha256(self):
        rl = S.P1S["reuse"]
        self.assertEqual(rl["a_adapter_sha256"], B.P3B["reuse"]["d3_A_4M_adapter_sha256"])
        import d3c_lib as C, d3_lock as K
        self.assertEqual(rl["lp_traces_sha256"]["A_4M/q5_rp.json"], C.P3C["reuse"]["d3b_eval_sha256"]["A_4M/q5_rp.json"])
        self.assertEqual(rl["d3b_split_sha256"], C.P3C["reuse"]["d3b_split_sha256"])
        self.assertEqual(S.P1S["frozen_draws"]["q5d_idx_sorted_sha256_from_d3c"], C.P3C["frozen_draws"]["q5_d3d_idx_sorted_sha256"])
        for rel, h in list(rl["k10_eval_sha256"].items())[:2] + list(rl["lp_traces_sha256"].items()):
            f = os.path.join(D3B_EVAL, rel)
            if os.path.exists(f):
                self.assertEqual(K.sha_file(f), h, rel)

    def test_budget_matches_driver_tables(self):
        bud = S.P1S["budget"]
        for chain, req, tot in (("chain1", "chain1_required_s", "chain1_with_optional_s"), ("chain2", "chain2_required_s", "chain2_with_optional_s"),
                                ("chain3", "chain3_s", "chain3_s")):
            st = chain_steps(chain)
            self.assertEqual(sum(int(s[2]) for s in st if s[4] == "req"), bud[req], chain)
            self.assertEqual(sum(int(s[2]) for s in st), bud[tot], chain)
            self.assertLessEqual(bud[tot], 10800)
            self.assertTrue(all(int(s[3]) <= 2700 for s in st), "no held step > 45 min")
            self.assertEqual(st[0][5], "TESTS"); self.assertEqual(st[0][1], "gpu")
            for s in st:   # kinds: CPU only for split/editthink/verdict
                self.assertEqual(s[1], "cpu" if s[5].split()[0] in ("split", "editthink", "verdict") else "gpu", s)


class Step0Copies(unittest.TestCase):
    def test_token_definitions_verbatim(self):
        src = open(os.path.join(LINE, "r1_step0", "step0.py")).read(); tree = ast.parse(src)
        defs = {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
        for name in ("repeat_mask", "onset_period", "class_positions"):
            self.assertEqual(inspect.getsource(getattr(S, name)).strip(), defs[name].strip(), name)
        self.assertIn("POS_LO, POS_HI, BIN, PER_GEN = 32, 512, 32, 48", src); self.assertEqual((S.POS_LO, S.POS_HI, S.BIN, S.PER_GEN, S.N), (32, 512, 32, 48, 10))

    def test_lp_rows_split_by_prompt(self):
        rng = random.Random(3); gens = []
        for p in range(20):
            row = []
            for k in range(2):
                if (p + k) % 3 == 0:
                    ids = list(range(1000 + p * 50, 1000 + p * 50 + 40)) + [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] * 60
                    row.append(dict(ids=ids, loop=True, hit_limit=True))
                else:
                    row.append(dict(ids=[rng.randrange(10 ** 6) for _ in range(300)], loop=False, hit_limit=False))
            gens.append(row)
        fit, sel = S.lp_split(20, 0.2, 0)
        rows = S.lp_rows(gens, fit, sel)
        self.assertTrue(all((r[0] in fit) == (r[4] == "fit") for r in rows))
        for sp in ("fit", "select"):
            c = [r[3] for r in rows if r[4] == sp]; self.assertEqual(c.count(0), c.count(1))


class Draws(unittest.TestCase):
    def test_lp_split(self):
        fit, sel = S.lp_split(200, 0.2, 0)
        self.assertEqual((len(fit), len(sel)), (160, 40)); self.assertFalse(set(fit) & set(sel)); self.assertEqual(sorted(fit + sel), list(range(200)))
        self.assertEqual(S.lp_split(200, 0.2, 0), (fit, sel))

    def test_q5e_fresh_on_real_data(self):
        """q5e: 400 prompts, disjoint from D1 q1/q5 (Step 0 DEV traces), D3 q5, q5b (Step 0 transfer traces, LP fit), q5c, q5d, train, SD pool."""
        if not os.path.exists(os.path.join(LINE, "results", "d3", "split.json")):
            self.skipTest("D3 split not on disk")
        with tempfile.TemporaryDirectory() as d:
            a = RUN.build_parser().parse_args(["--out", d, "--device", "cpu", "split"])
            R = RUN.Runner1(a); dr = R.build_draws(); dt = R.data
        q5e = dr["q5e"]; self.assertEqual(len(q5e), 400); self.assertEqual(q5e, sorted(q5e))
        excl = set(dr["d1"]["q1_test_idx"]) | set(dr["d1"]["q5_test_idx"]) | set(dr["prev"])
        self.assertFalse(set(q5e) & excl)
        for name in ("q5_d3b_idx", "q5_d3c_idx"):
            self.assertFalse(set(q5e) & set(dr["sp3b"][name]))
        self.assertFalse(set(q5e) & set(dr["q5d"])); self.assertFalse(set(q5e) & set(dr["sp3"]["q5_d3_idx"]))
        txt = {D3.norm(dt["te_I"][i]) for i in q5e}
        self.assertEqual(len(txt), 400)
        self.assertFalse(txt & {D3.norm(dt["te_I"][i]) for i in excl}); self.assertFalse(txt & {D3.norm(x) for x in dt["tr_I"]}); self.assertFalse(txt & dr["sd_user"])
        meta = os.path.join(LINE, "r1_step0", "cache", "dev_meta.json")
        if os.path.exists(meta):
            self.assertFalse(set(q5e) & set(json.load(open(meta))["pidx"]))                 # Step 0 DEV prompts
        fz = S.P1S["frozen_draws"]["q5e_idx_sorted_sha256"]
        if fz:
            import d3_lock as K; self.assertEqual(K.list_sha(q5e), fz)


class Edits(unittest.TestCase):
    def test_rank1_report_and_random_control(self):
        rng = np.random.default_rng(0); u = S.unit(rng.standard_normal(64)); v = np.zeros(96); v[[3, 7, 50]] = [1.0, -2.0, 0.5]
        d = 1.7 * np.outer(u, S.unit(v)) + 1e-6 * rng.standard_normal((64, 96))
        r = S.rank1_report(d)
        self.assertGreater(r["share"], 0.9999); self.assertAlmostEqual(r["sigma"], 1.7, 3); self.assertGreater(abs(r["u"] @ u), 0.9999)
        self.assertGreater(r["v"][np.argmax(np.abs(r["v"]))], 0)
        q1, q1b, q2 = S.random_orthogonal(r["u"], 1, 15), S.random_orthogonal(r["u"], 1, 15), S.random_orthogonal(r["u"], 2, 15)
        self.assertTrue(np.array_equal(q1, q1b)); self.assertLess(abs(q1 @ q2), 0.9); self.assertLess(abs(q1 @ r["u"]), 1e-12); self.assertAlmostEqual(np.linalg.norm(q1), 1, 12)

    def test_edit_tensor_and_frobenius_match(self):
        import torch
        g = torch.Generator().manual_seed(0)
        W0 = (torch.randn(256, 512, generator=g) * 0.03).to(torch.bfloat16)
        u = S.unit(np.random.default_rng(1).standard_normal(256)); v = np.zeros(512); v[[1, 9, 77, 300]] = [0.4, -0.3, 0.2, 0.25]
        W = S.edit_tensor(W0, u, v)
        ref = (W0.double() + torch.outer(torch.tensor(u), torch.tensor(v))).to(torch.bfloat16)
        self.assertTrue(torch.equal(W, ref))
        e = S.edit_info(W0, W); self.assertEqual(e["changed_columns"], 4)
        q = S.random_orthogonal(u, 1, 0); er = S.edit_info(W0, S.edit_tensor(W0, q, v))
        self.assertLess(abs(er["delta_fro"] / e["delta_fro"] - 1), S.EDITS["random"]["frobenius_match_tol"])
        self.assertEqual(er["changed_columns"], 4)

    def test_pdhg_lp_feasible_sparse(self):
        rng = np.random.default_rng(0); d = 40
        hp = rng.standard_normal((300, d)) * 0.3; hl = rng.standard_normal((200, d)) * 0.3; hl[:, 5] += 3.0
        v, obj = S.pdhg(hl, hp, delta=2.0, eps=1.0, iters=3000, device="cpu")
        self.assertGreater(np.mean(hl @ v <= -2.0 + 1e-2), 0.9); self.assertGreater(np.mean(np.abs(hp @ v) <= 1.0 + 1e-2), 0.9)
        vs, _ = S.pdhg(hl, hp, 2.0, 1.0, cost=np.full(d, 1e-3), support=[5, 6], iters=3000, device="cpu")
        self.assertEqual(set(np.flatnonzero(vs)) - {5, 6}, set())

    def test_lp_layer_and_rank(self):
        rng = np.random.default_rng(1); n, din, dout = 600, 48, 32
        cls = np.array([1, 0] * (n // 2)); split = np.array(["fit"] * 480 + ["select"] * 120)
        h = rng.standard_normal((n, din)).astype(np.float32) * 0.2; h[cls == 1, 3] += 2.0
        W = rng.standard_normal((dout, din)).astype(np.float32) * 0.1
        resid = h @ W.T + rng.standard_normal((n, dout)).astype(np.float32) * 0.01
        P = dict(S.EDITS["lp"], pdhg_iters=2000)
        row, u, v = S.lp_layer(h, resid, cls, split, W, P, layer=4, device="cpu")
        self.assertNotIn("skipped", row); self.assertEqual(len(row["neurons"]), 8); self.assertIn(3, row["neurons"])
        self.assertGreater(row["hit_rate"], 0.5); self.assertAlmostEqual(float(np.linalg.norm(u)), 1, 5)
        self.assertIn("productive_fp_rate", row); self.assertAlmostEqual(row["delta_over_eps"], row["delta"] / P["eps"])
        row2, u2, _ = S.lp_layer(h, -resid, cls, split, W, P, layer=5, device="cpu")       # u flips -> writes along u lower on loops
        self.assertEqual(row2.get("skipped"), "delta <= 0"); self.assertIsNone(u2)
        row3, _, _ = S.lp_layer(h[:60], resid[:60], cls[:60], split[:60], W, P, layer=6, device="cpu")
        self.assertEqual(row3.get("skipped"), "too few FIT rows")
        rows = [dict(layer=9, hit_rate=0.9, damage_per_delta=0.1), dict(layer=21, hit_rate=0.9, damage_per_delta=0.05),
                dict(layer=3, hit_rate=0.95, damage_per_delta=0.5), dict(layer=7, skipped="delta <= 0")]
        self.assertEqual(S.rank_layers(rows), ([3, 21], [3, 21, 9]))


class OverlayContract(unittest.TestCase):
    def tiny(self):
        import torch, ft_lib  # noqa: F401  (ft_lib puts the vendored peft on the path)
        from peft import LoraConfig, get_peft_model
        torch.manual_seed(0)

        class MLP(torch.nn.Module):
            def __init__(s):
                super().__init__(); s.down_proj = torch.nn.Linear(16, 8, bias=False)

        class Layer(torch.nn.Module):
            def __init__(s):
                super().__init__(); s.mlp = MLP()

        class M(torch.nn.Module):
            def __init__(s):
                super().__init__(); s.layers = torch.nn.ModuleList([Layer() for _ in range(3)])

            def forward(s, x):
                return sum(l.mlp.down_proj(x) for l in s.layers)

        pm = get_peft_model(M().to(torch.bfloat16), LoraConfig(r=2, lora_alpha=4, target_modules=["down_proj"]))
        with torch.no_grad():
            for n, q in pm.named_parameters():
                if "lora_B" in n:
                    q.normal_(0, 0.1)
        return pm

    def test_apply_revert_bitwise(self):
        import torch
        pm = self.tiny(); x = torch.randn(4, 16).to(torch.bfloat16)
        y0 = pm(x); sha0 = S.params_sha(pm)
        W0 = S.find_down_proj(pm, 1).detach().clone()
        new = S.edit_tensor(W0, S.unit(np.ones(8)), np.r_[np.zeros(15), 0.5])
        ov = S.Overlay(pm); info = ov.apply({1: new})
        self.assertTrue(info["edited_equal_stored"]); self.assertTrue(info["rest_unchanged"])
        self.assertTrue(torch.equal(S.find_down_proj(pm, 1), new)); self.assertFalse(torch.equal(pm(x), y0))
        ov.revert()
        self.assertEqual(S.params_sha(pm), sha0); self.assertTrue(torch.equal(pm(x), y0))
        with self.assertRaises(AssertionError):
            S.Overlay(pm).apply({1: new.float()})                       # dtype must match the bf16 base weight
        self.assertEqual(S.tensor_sha(new), S.tensor_sha(new.clone()))


def gen(loop, hit, n_new, seed, period=12):
    """A generation dict with the real D3b structure (keys checked against the real file in ScorerEndToEnd)."""
    rng = random.Random(seed)
    if loop:
        ids = [rng.randrange(100000, 200000) for _ in range(30)]
        cyc = [rng.randrange(1000, 2000) for _ in range(period)]
        while len(ids) < n_new:
            ids += cyc
        ids = ids[:n_new]
    else:
        ids = [rng.randrange(200000, 240000) for _ in range(n_new)]
    return dict(ids=ids, text="x", hit_limit=bool(hit), n_new=len(ids), cap=1024, thai_ratio=0.9, loop=bool(loop), tail_repeat=bool(loop))


class Metrics(unittest.TestCase):
    def test_paired_diff_equals_d3(self):
        rng = np.random.default_rng(0); x = rng.random(200) < 0.3; y = rng.random(200) < 0.2
        a, b = S.paired_diff(x, y), D3.paired_count_diff(x, y)
        self.assertEqual((a["point"], a["lo"], a["hi"]), (b["point"], b["lo"], b["hi"]))
        self.assertGreaterEqual(S.paired_diff(x, y, 0.975)["hi"], a["hi"])

    def test_contrast_zones(self):
        A = [gen(i < 100, i < 100, 1024 if i < 100 else 200, i) for i in range(200)]
        E = [gen(i < 20, i < 20, 1024 if i < 20 else 200, i) for i in range(200)]
        self.assertEqual(S.contrast(A, E)["zone"], "ARM-BETTER"); self.assertEqual(S.contrast(E, A)["zone"], "REF-BETTER")
        c = S.contrast(A, A); self.assertEqual(c["zone"], "INCONCLUSIVE"); self.assertTrue(c["equivalent"])

    def test_fraction_removed_and_zones(self):
        n = 400; a = np.r_[np.ones(200), np.zeros(200)]; b = np.r_[np.ones(20), np.zeros(380)]
        e = np.r_[np.ones(110), np.zeros(290)]
        f = S.fraction_removed(a, e, b); self.assertAlmostEqual(f["point"], 0.5); self.assertTrue(f["defined"])
        self.assertFalse(S.fraction_removed(b, e, a)["defined"])
        self.assertEqual(S.t3_zone(dict(defined=True, lo=0.05, hi=0.2)), "T3-HOLDS")
        self.assertEqual(S.t3_zone(dict(defined=True, lo=0.55, hi=0.8)), "T3-FAILS-SHARED")
        self.assertEqual(S.t3_zone(dict(defined=True, lo=0.2, hi=0.6)), "T3-INCONCLUSIVE")
        self.assertEqual(S.t5_zone(dict(defined=True, lo=0.85, hi=1.0), 0.97, True), "REPAIR-BEATS-REGULARISE")
        self.assertEqual(S.t5_zone(dict(defined=True, lo=0.85, hi=1.0), 0.90, True), "T5-MIDDLE")
        self.assertEqual(S.t5_zone(dict(defined=True, lo=0.0, hi=0.15)), "NOT-AN-OBSTACLE")
        self.assertTrue(S.replicate_once("INCONCLUSIVE", "INCONCLUSIVE")); self.assertFalse(S.replicate_once("INCONCLUSIVE", "NO-EFFECT"))
        fs = S.fraction_specific(np.r_[np.ones(200), np.zeros(200)], e, a, b); self.assertAlmostEqual(fs["point"], 0.5)

    def test_p5_entry_exit(self):
        G_ = [gen(True, True, 1024, 1), gen(True, False, 300, 2), gen(False, False, 200, 3), gen(False, True, 1024, 4)]
        p = S.p5(G_, B=200); self.assertAlmostEqual(p["p_fin"], 0.5); self.assertAlmostEqual(p["p_clean_given_fin"], 0.5); self.assertAlmostEqual(p["p_clean"], 0.25); self.assertTrue(p["check"])
        ev, ex = S.entry_events(G_)
        self.assertEqual(list(ev), [1, 1, 0, 0]); self.assertEqual(ex[2], 200.0); self.assertLess(ex[0], 60)
        self.assertAlmostEqual(S.entry_hazard(G_), 1000 * 2 / ex.sum())
        lp = np.full(400, np.log(0.99)); st = S.exit_stats(lp, 30, 12)
        self.assertAlmostEqual(st["p_continue"], 0.99, 6); self.assertAlmostEqual(st["exit_hazard"], 1 - 0.99 ** 12, 6)
        self.assertIsNone(S.exit_stats(lp[:60], 30, 12))
        self.assertEqual(S.t4_reading(dict(ci=[0.01, 0.05]), dict(ci=[-0.1, 0.2])), "HOLDS")
        self.assertEqual(S.t4_reading(dict(ci=[-0.05, -0.01]), dict(ci=[-0.1, 0.2])), "FAILS")
        self.assertEqual(S.t4_reading(dict(ci=[-0.01, 0.05]), dict(ci=[-0.1, 0.2])), "NEITHER")

    def test_edit_labels(self):
        ex = dict(lo=50.0); good = dict(zone="ARM-BETTER"); f_hi = dict(defined=True, lo=0.6, hi=0.9, point=0.75); f_mid = dict(defined=True, lo=0.2, hi=0.45, point=0.3)
        self.assertEqual(S.edit_label(True, 50, ex, good, f_hi)[0], "INVALID-BASE")
        self.assertEqual(S.edit_label(False, 0, ex, good, f_hi)[0], "INCOMPLETE")
        self.assertEqual(S.edit_label(True, 0, dict(lo=0.0), good, f_hi)[0], "NO-EXCESS")
        nc = dict(zone="ARM-BETTER")
        self.assertEqual(S.edit_label(True, 0, ex, good, f_hi, notclean=nc)[0], "CURES")
        self.assertEqual(S.edit_label(True, 0, ex, good, f_hi)[0], "HELPS-PARTIAL")                     # clean guard missing
        lab, fl = S.edit_label(True, 0, ex, good, f_hi, notclean=nc, ramble=True); self.assertEqual((lab, fl), ("HELPS-PARTIAL", ["RAMBLE"]))
        lab, fl = S.edit_label(True, 0, ex, good, f_hi, notclean=nc, short=True); self.assertEqual((lab, fl), ("HELPS-PARTIAL", ["SHORT"]))
        self.assertEqual(S.edit_label(True, 0, ex, good, f_mid)[0], "HELPS-PARTIAL")
        self.assertEqual(S.edit_label(True, 0, ex, dict(zone="REF-BETTER"), f_mid)[0], "HARMS")
        self.assertEqual(S.edit_label(True, 0, ex, dict(zone="INCONCLUSIVE"), dict(defined=True, lo=-0.1, hi=0.2))[0], "NO-EFFECT")
        self.assertEqual(S.edit_label(True, None, ex, dict(zone="INCONCLUSIVE"), f_mid)[0], "INCONCLUSIVE")
        lab, fl = S.edit_label(True, 0, ex, good, f_hi, random_vs_a=dict(zone="ARM-BETTER"), cost=dict(zone="FIRES"), gates_ok=False,
                               rp_vs_a=dict(zone="REF-BETTER"), deploy=True, nonselective=True)
        self.assertEqual(fl, ["RANDOM-ALSO-HELPS", "COSTLY", "GATES-FAIL", "RP-DISAGREES", "DEPLOY-PASS", "LP-NONSELECTIVE"])
        self.assertTrue(S.counts_as_evidence("CURES")); self.assertFalse(S.counts_as_evidence("INCONCLUSIVE"))
        self.assertIn("THINK-EDIT-TRANSFERS", S.reading("think", "CURES")); self.assertNotIn("SHARED-AXIS-CURE", open(S.__file__).read())
        d = S.deploy_gate([gen(i < 11, i < 3, 300, i) for i in range(400)], [gen(i < 1, False, 300, i) for i in range(400)])
        self.assertTrue(d["point_pass"]); self.assertEqual(d["loop_d"], 10)
        self.assertFalse(S.deploy_gate([gen(i < 12, False, 300, i) for i in range(400)], [gen(i < 1, False, 300, i) for i in range(400)])["point_pass"])


class FableFixes(unittest.TestCase):
    def test_onset_reproduces_review_table(self):
        if not os.path.exists(os.path.join(D3B_EVAL, "A_4M", "q5_greedy.json")):
            self.skipTest("D3b files not on disk")
        want = {("base", "greedy"): (58, 0.54, 0.19), ("A_4M", "greedy"): (183, 6.36, 0.70), ("K10_4M", "greedy"): (154, 3.04, 0.56), ("A_4M", "rp"): (49, 0.73, 0.27)}
        for (m, d), (n, r, pf) in want.items():
            o = S.onset_summary(json.load(open(os.path.join(D3B_EVAL, m, f"q5_{d}.json")))["gens"])
            self.assertEqual(o["n_onset"], n); self.assertAlmostEqual(o["onset_rate_per_1k"], r, 2); self.assertAlmostEqual(o["p_flagged_given_onset"], pf, 2)

    def test_onset_run_contrast_mechanism(self):
        self.assertIsNone(S.onset_run(list(range(100))))
        ids = list(range(30)) + list(range(12)) * 3
        self.assertEqual(S.onset_run(ids), 51)            # the run breaks at 42 (3..11,0 unseen), restarts at 51
        self.assertEqual(S.onset_run([1] * 9 + list(range(100, 140)) + [5, 6, 7, 8, 9, 10, 11, 12, 13, 14] * 3), 68)
        A = [gen(i < 150, i < 150, 1024 if i < 150 else 200, i) for i in range(400)]
        E_exit = [gen(False, False, 300, i) if i < 150 else A[i] for i in range(400)]            # same onsets (prefix loops), no persistence
        for i in range(150):
            ids = A[i]["ids"][:120]; E_exit[i] = dict(A[i], ids=ids, n_new=120, loop=False, hit_limit=False)
        oc = S.onset_contrast(A, E_exit, B=2000)
        self.assertEqual(S.mech_reading(oc), "EXIT"); self.assertEqual(S.t4_behavioural(oc), "HOLDS")
        E_entry = [gen(i < 60, i < 60, 1024 if i < 60 else 200, i) for i in range(400)]
        oc2 = S.onset_contrast(A, E_entry, B=2000); self.assertEqual(S.mech_reading(oc2), "ENTRY"); self.assertEqual(S.t4_behavioural(oc2), "FAILS")
        self.assertEqual(S.mech_reading(S.onset_contrast(E_entry, A, B=2000)), "REVERSE")

    def test_degenerate_guard_pieces(self):
        A = [gen(i < 100, i < 100, 1024 if i < 100 else 200, i) for i in range(400)]
        E = [dict(gen(False, False, 30, i)) if i < 100 else A[i] for i in range(400)]             # "cures" by stopping at 30 tokens
        self.assertEqual(S.flags(E, "not_clean").sum(), 100); self.assertEqual(S.flags(E, "short").sum(), 100)
        c = S.collateral_nonloop(A, E); self.assertEqual(c["share_identical"], 1.0); self.assertEqual(c["n"], 300)
        cut = S.cut_at_onset(A, E); self.assertEqual(cut["n_onset"], 100); self.assertEqual(cut["cut_clean_share"], 1.0)
        self.assertEqual(cut["mean_tokens_after_A_onset"], 0.0)
        sp = S.specificity(E, [A]); self.assertEqual(sp["wording"], "beats one matched random edit")
        sp4 = S.specificity(E, [A, A, A, [gen(False, False, 200, i) for i in range(400)]]); self.assertFalse(sp4["beats_all"])
        self.assertEqual(sp4["wording"], "beats some but not all random seeds")
        self.assertTrue(S.specificity(E, [A] * 4)["beats_all"]); self.assertEqual(S.specificity(E, [A] * 4)["wording"], "direction-specific")

    def test_lp_selectivity_and_reader(self):
        self.assertTrue(S.lp_nonselective(dict(delta_over_eps=0.8, productive_fp_rate=0.0)))
        self.assertTrue(S.lp_nonselective(dict(delta_over_eps=3.0, productive_fp_rate=0.3)))
        self.assertFalse(S.lp_nonselective(dict(delta_over_eps=3.0, productive_fp_rate=0.05)))
        rng = np.random.default_rng(0); h = rng.standard_normal((200, 16)); cls = np.r_[np.ones(100), np.zeros(100)]; h[:100, 2] += 2
        sv = np.zeros(16); sv[2] = 1.0; u = S.unit(rng.standard_normal(8))
        r = S.think_reader(h, cls, u, sv, -u)
        self.assertGreater(r["auc_loop_vs_prod"], 0.9); self.assertAlmostEqual(r["cos_u_think_u_a"], -1, 6); self.assertTrue(r["predicts_C1_helps"])
        self.assertFalse(S.think_reader(h, cls, u, sv, u)["predicts_C1_helps"])


class Power(unittest.TestCase):
    def test_choice_and_table_reproduce_prereg(self):
        if not os.path.exists(os.path.join(D3B_EVAL, "A_4M", "q5_greedy.json")):
            self.skipTest("D3b files not on disk")
        import r1s1_power as P
        F = P.load_flags(); rows = P.table(F, S=2000, seed=0); ch = P.choose(rows)
        self.assertEqual((ch["primary_decoding"], ch["n"]), ("greedy", 400))
        pw = S.P1S["power"]["table_r050"]
        get = lambda dec, n: next(x for x in rows if (x["decoding"], x["n"], x["reduction"], x["concordance_q"]) == (dec, n, 0.5, 0.0))
        for key in ("greedy_n200", "greedy_n400", "rp_n200", "rp_n400"):
            dec, n = key.split("_n"); r = get(dec, int(n))
            for c in ("edit_vs_random", "edit_vs_A", "edit_vs_K10", "K10edit_vs_K10"):
                self.assertAlmostEqual(r[c]["power"], pw[key][c], 3, (key, c))
        self.assertEqual({k: int(F[k].sum()) for k in F}, {("base", "greedy"): 11, ("A", "greedy"): 128, ("K10", "greedy"): 87, ("base", "rp"): 0, ("A", "rp"): 13, ("K10", "rp"): 2})


class Cli(unittest.TestCase):
    def test_every_driver_call_path_parses(self):
        n = 0
        for chain in ("chain1", "chain2", "chain3"):
            for s in chain_steps(chain):
                if s[5] == "TESTS":
                    continue
                self.assertEqual(RUN.main(["--parse-only", "--out", "/tmp/never"] + s[5].split()), 0, s); n += 1
        self.assertGreaterEqual(n, 35)

    def test_invalid_command_lines(self):
        for bad in (["eval", "--arm", "A", "--part", "gates"], ["eval", "--arm", "base", "--part", "gates"], ["eval", "--arm", "K10", "--part", "gates"],
                    ["eval", "--arm", "ART2", "--part", "q5rp"], ["--smoke", "lpfit"]):
            self.assertEqual(RUN.main(["--parse-only"] + bad), 2, bad)
        for bad in (["eval", "--arm", "ZZ", "--part", "q5rp"], ["eval", "--arm", "AT", "--part", "klbase"], ["train"]):
            with self.assertRaises(SystemExit):
                RUN.main(["--parse-only"] + bad)

    def test_cli_subprocess_precondition_exit_3(self):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([PY, os.path.join(HERE, "r1s1_run.py"), "--out", d, "--device", "cpu", "eval", "--arm", "AT", "--part", "q5greedy"],
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 3, r.stderr[-800:]); self.assertIn("precondition", r.stderr)

    def test_real_prereg_draft_fails_lockcheck(self):
        J = json.load(open(os.path.join(LINE, "prereg_r1s1.json")))
        r = subprocess.run([PY, "-I", os.path.join(HERE, "r1s1_lock.py"), "check"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0 if J["status"].startswith("FROZEN") else 1, r.stdout)
        if not J["status"].startswith("FROZEN"):
            self.assertIsNone(J["locked_sha256"]); self.assertEqual(J["code_sha256"], {})


class Driver(unittest.TestCase):
    STUB = r'''name=$1; out=$2
[ "$name" = "${FAIL_AT:-none}" ] && exit ${FAIL_RC:-1}
[ "$name" = "${SLEEP_AT:-none}" ] && sleep 5
[ "$name" = "${KILL_AT:-none}" ] && kill -9 $$
[ "$name" = "${READ_STDIN_AT:-none}" ] && cat > /dev/null
echo "$name" >> $out/ran.txt
exit 0
'''

    def run_d(self, d, chain="chain1", cap=10800, extra=None, dry=True):
        stub = os.path.join(d, "stub.sh"); open(stub, "w").write(self.STUB)
        env = dict(os.environ, R1S1_OUT=os.path.join(d, "out"), R1S1_CAP=str(cap), R1S1_DRY_CMD=stub, R1S1_LOCKS=os.path.join(d, "locks"),
                   R1S1_PREREG=os.path.join(d, "prereg.json"), R1S1_PY="/bin/false")
        os.makedirs(env["R1S1_LOCKS"], exist_ok=True)
        if not os.path.exists(env["R1S1_PREREG"]):
            json.dump(dict(status="DRAFT"), open(env["R1S1_PREREG"], "w"))
        if dry:
            env["R1S1_DRY"] = "1"
        env.update(extra or {})
        return subprocess.run(["bash", DRIVER, chain], env=env, capture_output=True, text=True, timeout=120)

    def out(self, d, *p):
        return os.path.join(d, "out", *p)

    def ran(self, d):
        f = self.out(d, "ran.txt")
        return open(f).read().split() if os.path.exists(f) else []

    def used(self, d, chain="chain1"):
        return [l.split() for l in open(self.out(d, f"{chain}_used.log")).read().splitlines()]

    def test_lock_strings_and_syntax(self):
        t = open(DRIVER).read()
        self.assertIn("flock $LOCKS/gpu.lock flock $LOCKS/cpu.lock timeout --signal=KILL", t)
        self.assertIn("flock $LOCKS/cpucompute.lock timeout --signal=KILL", t)
        self.assertIn("-m unittest test_r1s1 test_d3c test_d3b test_d3 test_ft", t); self.assertIn("r1s1_lock.py check", t)
        self.assertIn('"chain3_required": true', t); self.assertEqual(chain_steps("chain2")[1][0], "KT_q5greedy")
        self.assertNotIn("pkill", t); self.assertNotIn("killall", t)
        self.assertEqual(subprocess.run(["bash", "-n", DRIVER]).returncode, 0)
        self.assertEqual(subprocess.run(["bash", DRIVER, "chain9"], capture_output=True).returncode, 2)

    def test_guards_and_chain_order(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d(d, dry=False); self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
            open(self.out(d, "APPROVED_chain1"), "w")
            r = self.run_d(d, dry=False); self.assertEqual(r.returncode, 5); self.assertIn("not FROZEN", r.stdout)
            json.dump(dict(status="FROZEN test"), open(os.path.join(d, "prereg.json"), "w"))
            r = self.run_d(d, dry=False, extra=dict(R1S1_PY=PY)); self.assertEqual(r.returncode, 5); self.assertIn("lockcheck failed", r.stdout)
            self.assertEqual(self.run_d(d, chain="chain2").returncode, 2); self.assertEqual(self.run_d(d, chain="chain3").returncode, 2)
            self.assertEqual(self.ran(d), [])

    def test_ok_resume_and_chains(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d(d); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            names = [s[0] for s in chain_steps("chain1")]
            self.assertEqual(self.ran(d), names); self.assertTrue(os.path.exists(self.out(d, "chain1.done")))
            r = self.run_d(d); self.assertEqual(r.returncode, 0); self.assertEqual(self.ran(d), names)          # resume: nothing re-run
            self.assertEqual(self.run_d(d, chain="chain2").returncode, 0)
            self.assertIn("skip KT_gates: KT greedy absent", open(self.out(d, "launch.log")).read())       # dry stub writes no eval file
            self.assertEqual(self.run_d(d, chain="chain3").returncode, 6)                                  # not triggered
            json.dump(dict(chain3_required=False), open(self.out(d, "verdict.json"), "w")); self.assertEqual(self.run_d(d, chain="chain3").returncode, 6)
            json.dump(dict(chain3_required=True), open(self.out(d, "verdict.json"), "w")); self.assertEqual(self.run_d(d, chain="chain3").returncode, 0)
            self.assertEqual(len(self.ran(d)), len(names) + len(chain_steps("chain2")) - 1 + len(chain_steps("chain3")))
            self.assertTrue(all(len(l) == 3 for l in self.used(d, "chain2")))

    def test_stop_42_and_optional_skip(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d(d, cap=1000); self.assertEqual(r.returncode, 42, r.stdout); self.assertIn("STOP cap before lpfit", r.stdout)
            self.assertEqual(self.ran(d), ["tests_chain1", "split", "editthink"])
        with tempfile.TemporaryDirectory() as d:
            st = chain_steps("chain2")
            os.makedirs(self.out(d, "done"), exist_ok=True); os.makedirs(self.out(d, "eval", "KT_4M"), exist_ok=True)
            open(self.out(d, "chain1.done"), "w"); open(self.out(d, "eval", "KT_4M", "q5_greedy.json"), "w").write("{}")
            open(self.out(d, "chain2_used.log"), "w").write(f"pre {10800 - 1300} 0\n")   # left 1,300 < 1.2 x 1,100 for the rp random arms
            for s in st:
                if s[4] == "req":
                    open(self.out(d, "done", s[0] + ".done"), "w")
            r = self.run_d(d, chain="chain2"); self.assertEqual(r.returncode, 0, r.stdout)
            self.assertEqual(self.ran(d), ["KT_gates", "verdict2_final"]); self.assertIn("skip optional ART_q5rp", open(self.out(d, "launch.log")).read())

    def test_exception_1_precondition_3_timeout_43_kill_1_stdin(self):
        for extra, rc in ((dict(FAIL_AT="lpfit"), 1), (dict(FAIL_AT="editcheck", FAIL_RC="3"), 1),
                          (dict(SLEEP_AT="split", R1S1_DRY_TIMEOUT="2"), 43), (dict(KILL_AT="split"), 1), (dict(READ_STDIN_AT="split"), 0)):
            with tempfile.TemporaryDirectory() as d:
                r = self.run_d(d, extra=extra); self.assertEqual(r.returncode, rc, (extra, r.stdout))
                u = self.used(d)
                self.assertTrue(any(l[0] == next(v for k, v in extra.items() if k.endswith("_AT")) for l in u), extra)   # seconds logged even on failure
                if rc == 43:
                    self.assertIn("KILLED by hard timeout", open(self.out(d, "launch.log")).read())

    def test_inflight_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(self.out(d), exist_ok=True)
            import time
            open(self.out(d, "chain1.inflight"), "w").write(f"lpfit {int(time.time()) - 100} 2400\n")
            self.run_d(d)
            rec = [l for l in self.used(d) if l[-1] == "RECOVERED"]
            self.assertEqual(rec[0][0], "lpfit"); self.assertTrue(95 <= int(rec[0][1]) <= 130)


# ---------------------------------------------------------------------- end-to-end scorer on synthetic trees (real JSON structure)
class FakeR:
    """The attributes r1s1_verdict.verdict needs from the runner; references point at the real (read-only) D3/D3b files."""

    def __init__(self, out):
        import ft_lib as L
        self.S, self.L, self.D3, self.B, self.out, self.real = S, L, D3, B, out, True

    def p(self, *x): return os.path.join(self.out, *x)
    r = p
    def e(self, *x): return os.path.join(self.out, "edits", *x)
    def rf(self, *x): return os.path.join(S.D3_OUT, *x)
    def r3b(self, *x): return os.path.join(S.D3B_OUT, *x)

    def jmaybe(self, f):
        return json.load(open(f)) if os.path.exists(f) else None


def write_tree(d, loops, n=400, with_rp=True, with_gates=True, with_tf=True, tamper=None, drop=()):
    """loops: {arm: number of looping prompts (first k prompts loop)} for greedy; rp uses a fifth of that."""
    jd = lambda o, *p: (os.makedirs(os.path.dirname(os.path.join(d, *p)), exist_ok=True), json.dump(o, open(os.path.join(d, *p), "w")))
    names = ["think", "lp"] + [f"rand_{e}_s{s}" for e in ("think", "lp") for s in (1, 2, 3, 4)]
    ec = dict(ok=True, edits={nm: dict(sha_edited={"15": "a" + nm, "19": "b" + nm}) for nm in names}, a_path_parity=dict(n=25, n_same=25), overlay_revert_generation=dict(ok=True))
    jd(ec, "editcheck.json")
    jd(dict(chosen=[9, 21], ranking=[9, 21, 15], n_rows={}, layers={}, rows=[dict(layer=9), dict(layer=21)]), "edits", "lp_layers.json")
    jd(dict(layers={}, checkpoint_sha256={}), "edits", "think.json")
    idx = list(range(1000, 1000 + n))
    for dec, frac in (("greedy", 1.0), ("rp", 0.2)) if with_rp else (("greedy", 1.0),):
        for arm, k in loops.items():
            if arm in drop:
                continue
            kk = int(round(k * frac)); gg = [gen(i < kk, i < kk, 1024 if i < kk else 200, i * 7 + len(arm)) for i in range(n)]
            tag = "base" if arm == "base" else f"{arm}_4M"
            jd(dict(max_new=1024, rep_penalty=1.0 if dec == "greedy" else 1.1, prompts_idx=idx, gens=gg, summary=D3.summarize(gg)), "eval", tag, f"q5_{dec}.json")
            nm = S.ARMS["edit"].get(arm)
            if nm:
                sha = ec["edits"][nm]["sha_edited"] if tamper != arm else {"15": "x", "19": "y"}
                jd(dict(edit=nm, sha_edited=sha), "eval", tag, f"overlay_{'q5greedy' if dec == 'greedy' else 'q5rp'}.json")
    if with_gates:
        for arm in ("AT", "AL", "ART", "ARL"):
            os.makedirs(os.path.join(d, "eval", f"{arm}_4M"), exist_ok=True)
            for nm in ["q1", "alpaca"] + ["belebele_th", "xcopa_th", "xnli_th", "belebele_en", "mmlu_1000"]:
                shutil.copy(os.path.join(S.D3_OUT, "eval", "A_4M", nm + ".json"), os.path.join(d, "eval", f"{arm}_4M", nm + ".json"))
            jd(dict(edit=S.ARMS["edit"][arm], sha_edited=ec["edits"][S.ARMS["edit"][arm]]["sha_edited"]), "eval", f"{arm}_4M", "overlay_gates.json")
    if with_tf:
        tr = [dict(dec="greedy", prompt_idx=1000 + k, onset=30, period=12, n=1024) for k in range(30)]
        models = ["base", "A", "AT", "AL", "ART", "ARL", "K10"]
        pc = dict(base=0.995, A=0.99, AT=0.97, AL=0.95, ART=0.99, ARL=0.99, K10=0.992)
        rng = np.random.default_rng(0)
        np.savez(os.path.join(d, "tfexit_logp.npz"), **{f"{m}_{k}": np.log(np.clip(pc[m] + rng.normal(0, 0.002, 1024), 0.5, 0.9999)).astype(np.float32)
                                                        for m in models for k in range(30)})
        jd(dict(models=models, traces=tr), "tfexit_meta.json")


class ScorerEndToEnd(unittest.TestCase):
    LOOPS = dict(base=10, A=230, AT=150, AL=40, ART=228, ARL=231, K10=150, KT=90)

    def setUp(self):
        if not os.path.exists(os.path.join(S.D3_OUT, "eval", "A_4M", "q1.json")):
            self.skipTest("D3 reference files not on disk")

    def test_generator_structure_matches_real_d3b_files(self):
        f = os.path.join(D3B_EVAL, "A_4M", "q5_greedy.json")
        if not os.path.exists(f):
            self.skipTest("no D3b file")
        real = json.load(open(f))
        self.assertLessEqual({"max_new", "rep_penalty", "prompts_idx", "gens", "summary"}, set(real))
        self.assertEqual(set(real["gens"][0]), set(gen(True, True, 50, 0)))
        self.assertEqual(set(real["summary"]), set(D3.summarize([gen(True, True, 50, 0)])))
        g = [x for x in real["gens"] if x["loop"]][0]; self.assertIsNotNone(S.onset_period(g["ids"])[0])

    def run_v(self, **kw):
        import r1s1_verdict as V
        with tempfile.TemporaryDirectory() as d:
            write_tree(d, kw.pop("loops", self.LOOPS), **kw)
            return V.verdict(FakeR(d))

    def test_full_tree_final_labels(self):
        v = self.run_v()
        self.assertEqual(v["label_status"], "FINAL"); self.assertTrue(v["reference_integrity"]["ok"], v["reference_integrity"])
        self.assertEqual(v["labels"]["lp"]["label"], "CURES"); self.assertEqual(v["labels"]["think"]["label"], "HELPS-PARTIAL")
        self.assertEqual(v["labels"]["think"]["T3"], "T3-INCONCLUSIVE")
        self.assertEqual(v["labels"]["lp"]["T5"], "REPAIR-BEATS-REGULARISE")          # gates = A's files: retained 1.0, gates pass
        self.assertAlmostEqual(v["fraction_removed"]["greedy"]["AL"]["point"], 190 / 220)
        self.assertEqual(v["contrasts"]["greedy"]["loop"]["C1"]["level"], 0.975); self.assertEqual(v["contrasts"]["greedy"]["loop"]["C3"]["level"], 0.95)
        self.assertEqual(v["contrasts"]["greedy"]["loop"]["C8"]["zone"], "INCONCLUSIVE")
        self.assertEqual(v["labels"]["lp"]["T4"], "FAILS"); self.assertEqual(v["labels"]["lp"]["T4_mechanism"], "ENTRY")   # synthetic: onsets drop, persistence 1
        self.assertIn("behavioural persistence", v["labels"]["lp"]["T4_carrier"])
        self.assertTrue(v["complementarity"]["COMPLEMENTARY"]); self.assertEqual(v["contrasts"]["greedy"]["loop"]["C11"]["zone"], "ARM-BETTER")
        self.assertTrue(v["chain3_required"]); self.assertTrue(v["step1b_triggered"])
        self.assertEqual(v["labels"]["lp"]["specificity"]["wording"], "beats one matched random edit")
        self.assertEqual(v["labels"]["lp"]["not_clean_vs_random"]["zone"], "ARM-BETTER"); self.assertNotIn("RAMBLE", v["labels"]["lp"]["flags"])
        self.assertIn("cut_at_onset", v["degenerate_guard"]["greedy"]); self.assertAlmostEqual(v["fraction_specific"]["greedy"]["AL"]["point"], 191 / 220)
        self.assertEqual(v["onset_persistence"]["greedy"]["summary"]["A"]["n_onset"], 230)
        self.assertGreater(v["exit"]["AL_minus_A"]["exit_hazard"]["ci"][0], 0)
        self.assertEqual(v["better_edit"], "AL"); self.assertTrue(v["predictions_observed"]["P2"]); self.assertTrue(v["predictions_observed"]["P10"])
        self.assertIn("p_clean_given_fin", v["p5"]["greedy"]["AL"]); self.assertIn("A_minus_AL", v["entry"]["greedy"])
        self.assertTrue(v["cells"]["AT"]["gates_ok"]); self.assertAlmostEqual(v["cells"]["AT"]["retained_fraction"]["point"], 1.0)
        self.assertFalse(v["replicate_once"])
        json.dumps(v)

    def test_provisional_no_excess_incomplete_integrity(self):
        v = self.run_v(loops={k: x for k, x in self.LOOPS.items() if k != "KT"}, with_rp=False, with_gates=False, with_tf=False)
        self.assertTrue(v["label_status"].startswith("PROVISIONAL")); self.assertEqual(v["labels"]["lp"]["label"], "CURES")
        v = self.run_v(loops=dict(self.LOOPS, A=12, AT=12, AL=12, ART=12, ARL=12))
        self.assertEqual(v["labels"]["think"]["label"], "NO-EXCESS")
        v = self.run_v(drop=("ART",))
        self.assertEqual(v["label_status"], "INCOMPLETE"); self.assertEqual(v["labels"]["think"]["label"], "INCOMPLETE")
        v = self.run_v(tamper="AL")
        self.assertFalse(v["reference_integrity"]["ok"]); self.assertEqual(v["labels"]["lp"]["label"], "INCOMPLETE")

    def test_harms_no_effect_and_kt(self):
        v = self.run_v(loops=dict(self.LOOPS, AT=300, AL=227, ARL=228, KT=200))
        self.assertEqual(v["labels"]["think"]["label"], "HARMS")
        self.assertEqual(v["labels"]["lp"]["label"], "NO-EFFECT")
        self.assertIn("C7", v["contrasts"]["greedy"]["loop"]); self.assertFalse(v["complementarity"]["COMPLEMENTARY"])
        self.assertFalse(v["chain3_required"]); self.assertFalse(v["step1b_triggered"])


@unittest.skipUnless(os.environ.get("R1S1_SMOKE_TEST") == "1", "tiny-model smoke of every GPU command (CPU, slow): set R1S1_SMOKE_TEST=1")
class Smoke(unittest.TestCase):
    def test_every_command_tiny(self):
        import torch
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "out")
            a = RUN.build_parser().parse_args(["--smoke", "--adapter-a", "x", "--adapter-k10", "y", "--out", out, "split"])
            R = RUN.Runner1(a); pm = R.new_model()
            for nm, seed in (("A", 1), ("K10", 2)):
                g = torch.Generator().manual_seed(seed); sd = {}
                for n, q in pm.named_parameters():
                    if q.requires_grad:
                        sd[n] = (torch.randn(q.shape, generator=g) * (0.05 if "lora_B" in n else 0.2)).float()
                torch.save(sd, os.path.join(d, nm + ".pt"))
            base = ["--smoke", "--adapter-a", os.path.join(d, "A.pt"), "--adapter-k10", os.path.join(d, "K10.pt"), "--out", out]
            cmds = [["split"], ["editthink"], ["lpfit"], ["editcheck"]] + [["eval", "--arm", x, "--part", "q5greedy"] for x in ("base", "A", "AT", "AL", "ART", "ARL", "K10", "KT")] \
                + [["eval", "--arm", x, "--part", "gates"] for x in ("AT", "AL", "ART", "ARL")] + [["eval", "--arm", x, "--part", "q5rp"] for x in ("base", "A", "AT", "AL", "K10")] \
                + [["tfexit"], ["verdict"]]
            for c in cmds:
                r = subprocess.run([PY, os.path.join(HERE, "r1s1_run.py")] + base + c, capture_output=True, text=True, timeout=900)
                self.assertEqual(r.returncode, 0, (c, r.stdout[-1500:], r.stderr[-3000:]))
            ec = json.load(open(os.path.join(out, "editcheck.json"))); self.assertTrue(ec["ok"])
            self.assertTrue(all(e["ok"] for e in ec["edits"].values()))
            lp = json.load(open(os.path.join(out, "edits", "lp_layers.json"))); self.assertEqual(len(lp["chosen"]), 2)
            for arm in ("AT", "AL"):
                ov = json.load(open(os.path.join(out, "eval", f"{arm}_4M", "overlay_q5greedy.json")))
                self.assertEqual({str(k): v for k, v in ov["sha_edited"].items()}, ec["edits"][S.ARMS["edit"][arm]]["sha_edited"])
            v = json.load(open(os.path.join(out, "verdict.json")))
            self.assertIn("labels", v); self.assertTrue(v["label_status"].split()[0] in ("FINAL", "PROVISIONAL", "INCOMPLETE"))
            lp_ = json.load(open(os.path.join(out, "edits", "lp_layers.json"))); self.assertIn("think_reader", lp_); self.assertIn("lp_nonselective", lp_)
            self.assertIn("onset_persistence", v); self.assertIn("degenerate_guard", v)
            q = json.load(open(os.path.join(out, "eval", "AT_4M", "q5_greedy.json"))); self.assertEqual(set(q["gens"][0]), set(gen(True, True, 50, 0)))


if __name__ == "__main__":
    unittest.main()
