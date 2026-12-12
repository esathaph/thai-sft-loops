"""Fast CPU tests for LOCAL-FT S3 (PREREG_S3). Run: /home/user/flyproj/.venv/bin/python -m unittest test_s3 (from scripts/).
Covers: prereg vs driver/code constants, reuse and adapter sha256 on the real files, the fresh draws (q5f, dev, copy set) and the
freshness check on the real data, rank statistics and the S3a label, drift statistics, the dose rule, steering vectors and the Steer hook
(exact removal), copy score and copy damage, S3b metrics and labels, the power script, CLI parse of every driver call path, the driver
(guards, triggers, resume, STOP 42, optional skip, failures, timeout 43, in-flight recovery). The tiny-model smoke of every GPU command
runs only with S3_SMOKE_TEST=1 (CPU, under cpucompute.lock)."""
import os, sys, json, random, subprocess, tempfile, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["LOCALFT_CPU"] = "1"
import numpy as np
import d3_lib as D3
import d3_lock as K
import s3_lib as S
import s3_run as RUN

LINE = S.LINE
DRIVER = os.path.join(HERE, "queue_s3.sh")
PY = sys.executable


def chain_steps(chain):
    r = subprocess.run(["bash", DRIVER, chain], env=dict(os.environ, S3_LIST="1"), capture_output=True, text=True, timeout=30)
    return [l.split("|") for l in r.stdout.strip().splitlines()]


def gen(loop=False, hit=False, n=300, seed=0, period=None):
    rng = random.Random(seed)
    if loop:
        unit = [rng.randrange(1000, 2000) for _ in range(period or 12)]
        ids = [rng.randrange(3000, 9000) for _ in range(40)] + unit * (n // len(unit))
    else:
        ids = [rng.randrange(3000, 90000) for _ in range(n)]
    return dict(ids=ids, text="x", hit_limit=hit, n_new=len(ids), cap=1024, thai_ratio=0.9, loop=loop, tail_repeat=loop)


class Constants(unittest.TestCase):
    def test_screen_and_reuse_sha256(self):
        self.assertEqual(len(S.SCREEN), S.P3S["screen"]["n"]); self.assertEqual(len(set(S.SCREEN_TAGS)), len(S.SCREEN))
        for a in S.SCREEN:
            self.assertEqual(K.sha_file(os.path.join(LINE, a["path"])), S.P3S["reuse"]["adapter_sha256"][a["path"]], a["tag"])
            self.assertIn(a["q1_file"], S.P3S["reuse"]["reuse_sha256"])
        for rel, h in S.P3S["reuse"]["reuse_sha256"].items():
            self.assertEqual(K.sha_file(os.path.join(LINE, rel)), h, rel)
        self.assertIn(S.ST["a_adapter"], S.SCREEN_TAGS); self.assertIn(S.ST["k10_adapter"], S.SCREEN_TAGS); self.assertIn(S.ST["dev_adapter"], S.SCREEN_TAGS)

    def test_rules_match_shortlist(self):
        self.assertEqual(S.RA["spearman_min"], 0.6); self.assertEqual(S.RB["f_min"], 0.5); self.assertEqual(S.RB["retained_min"], 0.90)
        self.assertEqual(S.AX["layer"], 9); self.assertEqual(S.RB["clean_min_tokens"], 50)

    def test_driver_screen_lists_equal_prereg(self):
        names = [s[0] for c in ("a1", "a2") for s in chain_steps(c) if s[0].endswith("_q5greedy") and s[0] != "base_q5greedy"]
        self.assertEqual([n[: -len("_q5greedy")] for n in names], S.SCREEN_TAGS)
        for c in ("a1", "a2", "b1", "b2"):
            st = chain_steps(c); tot = sum(int(s[2]) for s in st if s[4] == "req")
            self.assertLessEqual(1.2 * tot, 10800, c)
            self.assertTrue(all(int(s[3]) <= 2700 for s in st), c)         # no held step > 45 min
        bud = S.P3S["budget"]["chains_required_estimate_s"]
        for c in ("a1", "a2", "b1", "b2"):
            self.assertEqual(sum(int(s[2]) for s in chain_steps(c) if s[4] == "req"), bud[c], c)


class Stats(unittest.TestCase):
    def test_spearman_partial(self):
        from scipy.stats import spearmanr
        rng = np.random.default_rng(0); x, y, z = rng.standard_normal((3, 20))
        self.assertAlmostEqual(S.spearman(x, y), spearmanr(x, y)[0], 10)
        rx, ry, rz = S.ranks(x), S.ranks(y), S.ranks(z)
        res = lambda a, b: a - np.polyval(np.polyfit(b, a, 1), b)
        self.assertAlmostEqual(S.partial_spearman(x, y, z), np.corrcoef(res(rx, rz), res(ry, rz))[0, 1], 10)

    def test_s3a_labels(self):
        rng = np.random.default_rng(1); n = 24
        g = rng.standard_normal(n); d = rng.standard_normal(n); runs = [f"r{k % 8}" for k in range(n)]
        loops = 100 + 30 * d - 5 * g + rng.standard_normal(n)
        self.assertEqual(S.s3a_label(True, True, loops, d, g, runs)[0], "PASS-PREDICTOR")
        self.assertEqual(S.s3a_label(True, True, 100 - 30 * d, d, g, runs)[0], "KILL-PREDICTOR")
        d2 = -g + 0.01 * rng.standard_normal(n); l2 = 100 - 30 * g + 3 * rng.standard_normal(n)        # drift = under-fit read-out
        lab, st = S.s3a_label(True, True, l2, d2, g, runs)
        self.assertIn(lab, ("KILL-UNDERFIT", "KILL-PREDICTOR")); self.assertTrue(st["spearman"] > 0.6 or lab == "KILL-PREDICTOR")
        self.assertEqual(S.s3a_label(False, True, loops, d, g, runs)[0], "INCOMPLETE")
        self.assertEqual(S.s3a_label(True, False, loops, d, g, runs)[0], "AXIS-INVALID")
        self.assertEqual(S.s3a_label(True, True, np.full(n, 100.0) + rng.integers(0, 5, n), d, g, runs)[0], "NO-SPREAD")

    def test_boot_cluster_and_determinism(self):
        rng = np.random.default_rng(2); x, y, z = rng.standard_normal((3, 16)); runs = [k // 2 for k in range(16)]
        a = S.boot_stat(S.partial_spearman, [x, y, z], B=500); b = S.boot_stat(S.partial_spearman, [x, y, z], B=500)
        self.assertEqual(a, b); c = S.boot_stat(S.partial_spearman, [x, y, z], B=500, clusters=runs); self.assertTrue(c["defined"])

    def test_drift_stats(self):
        rng = np.random.default_rng(3); Mb = rng.standard_normal((50, 8)); u = S.unit(np.eye(8)[0])
        Mk = Mb + 0.5 * u; Mb[3] = 0                               # one empty text dropped
        r = S.drift_stats(Mk, Mb, u, 2.0, B=200)
        self.assertEqual(r["n_texts"], 49); self.assertAlmostEqual(r["raw"], 0.5, 6); self.assertAlmostEqual(r["norm"], 0.25, 6)
        self.assertAlmostEqual(r["axis_share"], 1.0, 6)


class Draws(unittest.TestCase):
    def test_passage_and_copy_score(self):
        t = "ก" * 100 + " " + "ข" * 100 + " " + "ค" * 400
        p = S.passage_of(t, 150, 450); self.assertEqual(p, "ก" * 100 + " " + "ข" * 100)
        self.assertIsNone(S.passage_of("ก" * 100, 150, 450)); self.assertIsNone(S.passage_of("ก" * 600, 150, 450))
        self.assertTrue(S.copy_score(" “" + p + "” ", p)["exact"]); self.assertFalse(S.copy_score(p[:-20], p)["ok"])
        self.assertTrue(S.copy_score(p[:-1], p)["ok"])

    def test_fresh_check_detects_overlap(self):
        te = [f"instr {i}" for i in range(50)] + ["instr 3"]
        rep = S.fresh_check(dict(a=[1, 2], b=[5]), te, {"x": [2]}); self.assertFalse(rep["ok"])
        rep = S.fresh_check(dict(a=[50]), te, {"x": [3]}); self.assertFalse(rep["ok"])            # same text, other index
        rep = S.fresh_check(dict(a=[1], b=[1]), te, {}); self.assertFalse(rep["ok"])
        self.assertTrue(S.fresh_check(dict(a=[1], b=[7]), te, {"x": [9]})["ok"])
        J = dict(q5_idx=[1, 2], alpaca_idx=[3], nested=dict(prompts_idx=[4]), other=[5])
        self.assertEqual(set(S.idx_lists_in_json(J)), {"q5_idx", "nested.prompts_idx"})

    def test_real_draws_fresh_and_frozen(self):
        """The real q5f / dev / copy draws: freshness check against every earlier set on disk, and the frozen sha256 (once set)."""
        a = RUN.build_parser().parse_args(["--device", "cpu", "--out", tempfile.mkdtemp(), "split"])
        R = RUN.Runner3S(a); dr = R.build_draws()
        self.assertTrue(dr["fresh"]["ok"], dr["fresh"]); self.assertGreaterEqual(dr["fresh"]["n_previous_sources"], 20)
        self.assertEqual(len(dr["q5f"]), 200); self.assertEqual(len(dr["dev"]), 50); self.assertEqual(len(dr["copy"]["pilot"]), 30)
        self.assertTrue(dr["fresh"]["copy_test_dev_not_substring_of_train_outputs"])
        for w in S.P3S["copy"]["windows"]:
            cw = dr["copy"]["windows"][w["name"]]; self.assertEqual((len(cw["test"]), len(cw["dev"])), (200, 40))
            self.assertFalse(set(cw["test"] + cw["dev"]) & set(dr["copy"]["pilot"]))
            for i in cw["test"][:20]:
                p = S.passage_of(R.data["te_O"][i], w["min_chars"], w["max_chars"]); self.assertTrue(w["min_chars"] <= len(p) <= w["max_chars"])
        fz = S.P3S["frozen_draws"]
        if fz["q5f_sha256"]:
            import hashlib
            self.assertEqual(S.list_sha(dr["q5f"]), fz["q5f_sha256"]); self.assertEqual(S.list_sha(dr["dev"]), fz["dev_sha256"])
            self.assertEqual(hashlib.sha256(json.dumps(dr["copy"], sort_keys=True).encode()).hexdigest(), fz["copy_draws_sha256"])
        mp = R.data["te_I"]
        self.assertTrue(all(D3.q5_like(mp[i], R.data["te_N"][i]) for i in dr["q5f"] + dr["dev"]))


class Steering(unittest.TestCase):
    def test_vectors(self):
        u = S.unit(np.arange(1, 17, dtype=float)); uo = S.unit(np.ones(16)); rng = np.random.default_rng(0)
        X = rng.standard_normal((300, 16)) * np.linspace(3, 0.1, 16); upc = S.top_pc_orthogonal(X, u)
        self.assertAlmostEqual(float(upc @ u), 0.0, 10); self.assertAlmostEqual(np.linalg.norm(upc), 1.0, 10)
        ms = rng.standard_normal(16)
        v = S.steer_vectors(u, uo, upc, 0.02, ms, 0.25, 0.96, 9, [1, 2])
        self.assertTrue(np.allclose(v["ADC"], -0.02 * u)); self.assertTrue(np.allclose(v["AST"], -0.24 * u)); self.assertTrue(np.allclose(v["AFC"], -ms))
        self.assertAlmostEqual(np.linalg.norm(v["AON"]), 0.24, 10); self.assertAlmostEqual(np.linalg.norm(v["APC"]), 0.24, 10)
        for s in (1, 2):
            self.assertAlmostEqual(np.linalg.norm(v[f"RD{s}"]), 0.02, 10); self.assertAlmostEqual(np.linalg.norm(v[f"RS{s}"]), 0.24, 10)
            self.assertAlmostEqual(float(v[f"RS{s}"] @ u), 0.0, 10)
        self.assertFalse(np.allclose(v["RS1"], v["RS2"]))
        v2 = S.steer_vectors(u, uo, upc, -0.01, ms, None, 0.96, 9, [1], adc_run=False)
        self.assertEqual(set(v2), {"AFC"})

    def test_hook_adds_and_removes_exactly(self):
        import torch

        class DecoderLayer(torch.nn.Module):
            def __init__(s):
                super().__init__(); s.lin = torch.nn.Linear(4, 4)

            def forward(s, x):
                return s.lin(x)

        class Core(torch.nn.Module):
            def __init__(s):
                super().__init__(); s.layers = torch.nn.ModuleList([DecoderLayer() for _ in range(3)])

            def forward(s, x):
                for l in s.layers:
                    x = l(x)
                return x
        torch.manual_seed(0); c = Core(); x = torch.randn(2, 5, 4); y0 = c(x)
        v = np.array([1.0, 0, 0, 0]); st = S.Steer(c, 1, v); y1 = c(x)
        self.assertFalse(torch.equal(y0, y1)); st.remove(); self.assertTrue(torch.equal(y0, c(x)))
        h0, h1 = [], []
        hk = S.find_layer(c, 1).register_forward_hook(lambda m, i, o: h0.append(o)); c(x); hk.remove()
        st = S.Steer(c, 1, v); hk = S.find_layer(c, 1).register_forward_hook(lambda m, i, o: h1.append(o)); c(x); hk.remove(); st.remove()
        self.assertTrue(torch.allclose(h1[0] - h0[0], torch.tensor(v, dtype=torch.float32).expand_as(h0[0]), atol=1e-6))   # exactly v at every position

    def test_dose_rule(self):
        mk = lambda f, cd=0.0, sh=False, ra=False, ret=0.95: dict(f=f, copy_drop=cd, short=sh, ramble=ra, retained=ret)
        g = [0.0625, 0.125, 0.25, 0.5]
        self.assertEqual(S.choose_dose({0.0625: mk(0.1), 0.125: mk(0.6), 0.25: mk(0.9), 0.5: mk(1.0)}, g), (0.125, "target"))
        self.assertEqual(S.choose_dose({0.0625: mk(0.1), 0.125: mk(0.6, 20), 0.25: mk(0.9, sh=True), 0.5: mk(0.3)}, g), (0.5, "best-admissible"))
        self.assertEqual(S.choose_dose({0.0625: mk(0.1, 30), 0.125: mk(0.6, ra=True)}, g[:2]), (None, "none-admissible"))
        self.assertEqual(S.choose_dose({0.0625: mk(0.2), 0.125: mk(0.2)}, g[:2]), (0.0625, "best-admissible"))
        self.assertEqual(S.choose_dose({0.0625: mk(0.6, ret=0.85), 0.125: mk(0.7)}, g[:2]), (0.125, "target"))           # q1 admissibility

    def test_onset_window_before_first_3gram_repeat(self):
        rng = random.Random(5); pre = [rng.randrange(3000, 90000) for _ in range(60)]; unit_ = [rng.randrange(1000, 2000) for _ in range(12)]
        ids = pre + unit_ * 12; g = dict(ids=ids, loop=True, hit_limit=True, n_new=len(ids))
        w, kept = S.onset_window_positions([g]); r3 = S.R.repeat_mask(ids, n=3)
        self.assertEqual(kept, 1); self.assertEqual(len(w), 5); self.assertTrue(all(not r3[t] for _, t in w))
        self.assertTrue(all(t < 72 + 2 for _, t in w))                    # before the second copy of the unit starts to close 3-grams
        o = S.R.onset_run(ids); self.assertGreater(o, max(t for _, t in w))


class S3bMetrics(unittest.TestCase):
    def setUp(self):
        self.base = [gen(i < 10, False, 300, i) for i in range(200)]
        self.A = [gen(i < 120, i < 100, 300, i) for i in range(200)]

    def test_fraction_guards_band_labels(self):
        E = [gen(i < 40, i < 20, 300, i) for i in range(200)]
        f = S.fraction(self.A, E, self.base); self.assertAlmostEqual(f["point"], (120 - 40) / 110, 6)
        g = S.guards(self.A, E); self.assertTrue(g["clean_ok"]); self.assertFalse(g["ramble"]); self.assertFalse(g["short"])
        rnd = [[gen(i < 118, False, 300, i + 7 * s) for i in range(200)] for s in range(8)]
        band = S.random_band(E, rnd); self.assertTrue(band["specific"])
        cp = dict(damage=False)
        self.assertEqual(S.s3b_label("ADC", True, f, 0.95, cp, g, band, True), "CAUSAL-PASS")
        self.assertEqual(S.s3b_label("AST", True, f, 0.95, cp, g, band, True), "STEER-PASS")
        self.assertEqual(S.s3b_label("ADC", True, f, 0.95, cp, g, None, True), "PROVISIONAL")
        self.assertEqual(S.s3b_label("ADC", True, f, 0.85, cp, g, band, True), "KILL-COST")
        self.assertEqual(S.s3b_label("ADC", True, f, 0.95, dict(damage=True), g, band, True), "KILL-COPY")
        self.assertEqual(S.s3b_label("ADC", True, dict(point=0.3), 0.95, cp, g, band, True), "KILL-CAUSE")
        self.assertEqual(S.s3b_label("AST", True, dict(point=0.3), 0.95, cp, g, band, True), "NOT-A-CURE")
        self.assertEqual(S.s3b_label("ADC", True, f, 0.95, cp, g, band, False, True), "NOT-ELIGIBLE")
        bad = S.random_band(E, rnd[:7] + [[gen(i < 30, False, 300, i) for i in range(200)]]); self.assertFalse(bad["specific"])
        self.assertEqual(S.s3b_label("ADC", True, f, 0.95, cp, g, bad, True), "KILL-NONSPECIFIC")
        short = [dict(gen(False, False, 30, i), n_new=30) for i in range(200)]
        gs = S.guards(self.A, short); self.assertTrue(gs["short"])
        self.assertEqual(S.s3b_label("ADC", True, S.fraction(self.A, short, self.base), 0.95, cp, gs, band, True), "DEGENERATE")
        self.assertEqual(S.chain_b2_required(dict(ADC=f, AST=dict(point=0.2))), dict(ADC=True, AST=False))
        self.assertEqual(S.s3b_label("ADC", True, f, 0.95, cp, g, band, True, False), "PASS-COPY-UNTESTED")
        self.assertEqual(S.s3b_label("ADC", True, f, 0.95, cp, g, band, True, True, False), "INVALID")
        self.assertTrue(S.band_complete(dict(ADC=True, AST=False), dict(ADC=True, AST=False)))
        self.assertFalse(S.band_complete(dict(ADC=False), dict(ADC=True)))

    def test_robust_tier_and_within_run(self):
        self.assertEqual(S.robust_tier("PASS-PREDICTOR", dict(defined=True, lo=0.1), 0.5, 0.3), "ROBUST")
        self.assertEqual(S.robust_tier("PASS-PREDICTOR", dict(defined=True, lo=-0.1), 0.5, 0.3), "FRAGILE")
        self.assertEqual(S.robust_tier("PASS-PREDICTOR", dict(defined=True, lo=0.1), 0.3, 0.3), "FRAGILE")
        self.assertIsNone(S.robust_tier("KILL-PREDICTOR", None, 0, 0))
        x = np.array([1, 2, 3, 10, 11, 12.]); y = np.array([3, 2, 1, 13, 12, 11.]); runs = ["a"] * 3 + ["b"] * 3
        self.assertGreater(S.spearman(x, y), 0.5); self.assertLess(S.within_run_spearman(x, y, runs), -0.9)
        self.assertGreater(S.onset_rate([gen(True, False, 300, 0)]), 0); self.assertEqual(S.onset_rate([gen(False, False, 300, 0)]), 0.0)

    def test_copy_damage(self):
        ref = [dict(ok=True)] * 180 + [dict(ok=False)] * 20
        arm = [dict(ok=True)] * 150 + [dict(ok=False)] * 50
        r = S.copy_damage(ref, arm, 0.9); self.assertTrue(r["damage"]); self.assertAlmostEqual(r["margin"], 0.05, 6)
        r = S.copy_damage(ref, ref[:190] + [dict(ok=False)] * 10, 0.5)
        self.assertAlmostEqual(r["margin"], 2 * np.sqrt(0.25 / 200), 6); self.assertFalse(r["damage"])
        arm2 = [dict(ok=False)] * 12 + ref[12:]                    # drop 6 pp: point > margin 5 pp -> damage (no CI condition, must-fix 7a)
        self.assertTrue(S.copy_damage(ref, arm2, 0.95)["damage"])
        self.assertEqual(S.choose_copy_window(dict(W1=0.9, W2=0.85, W3=0.7)), ("W2", "widest-at-min-ok"))
        self.assertEqual(S.choose_copy_window(dict(W1=0.5, W2=0.6, W3=0.6)), ("W2", "best-rate"))


class Power(unittest.TestCase):
    def test_power_json_reproduces(self):
        f = os.path.join(LINE, "s3", "power_s3a.json")
        if not os.path.exists(f):
            self.skipTest("power json not written yet")
        J = json.load(open(f)); self.assertEqual(J["rows"], S.P3S["power"]["rows"])


class Cli(unittest.TestCase):
    def test_every_driver_call_path_parses(self):
        n = 0
        for c in ("a1", "a2", "b1", "b2"):
            for s in chain_steps(c):
                if s[5] != "TESTS":
                    self.assertEqual(RUN.main(["--parse-only", "--out", "/tmp/never"] + s[5].split()), 0, s); n += 1
        self.assertGreaterEqual(n, 60)

    def test_invalid(self):
        for bad in (["eval", "--arm", "A_4M", "--part", "copy"], ["eval", "--arm", "base", "--part", "q1"], ["eval", "--arm", "RD1", "--part", "q5rp"],
                    ["eval", "--arm", "AON", "--part", "q5rp"]):
            self.assertEqual(RUN.main(["--parse-only"] + bad), 2, bad)
        with self.assertRaises(SystemExit):
            RUN.main(["--parse-only", "eval", "--arm", "ZZ", "--part", "q5rp"])

    def test_precondition_exit_3_and_draft_lockcheck(self):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([PY, os.path.join(HERE, "s3_run.py"), "--out", d, "--device", "cpu", "drift"], capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 3, r.stderr[-800:])
            r = subprocess.run([PY, os.path.join(HERE, "s3_run.py"), "--out", d, "--device", "cpu", "dose"], capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 3, r.stderr[-800:]); self.assertIn("PASS-PREDICTOR", r.stderr)
        J = json.load(open(os.path.join(LINE, "prereg_s3.json")))
        r = subprocess.run([PY, "-I", os.path.join(HERE, "s3_lock.py"), "check"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0 if J["status"].startswith("FROZEN") else 1, r.stdout)


class Driver(unittest.TestCase):
    STUB = r'''name=$1; out=$2
[ "$name" = "${FAIL_AT:-none}" ] && exit ${FAIL_RC:-1}
[ "$name" = "${SLEEP_AT:-none}" ] && sleep 5
[ "$name" = "${KILL_AT:-none}" ] && kill -9 $$
[ "$name" = "${READ_STDIN_AT:-none}" ] && cat > /dev/null
echo "$name" >> $out/ran.txt
exit 0
'''

    def run_d(self, d, chain="a1", cap=10800, extra=None, dry=True):
        stub = os.path.join(d, "stub.sh"); open(stub, "w").write(self.STUB)
        env = dict(os.environ, S3_OUT=os.path.join(d, "out"), S3_CAP=str(cap), S3_DRY_CMD=stub, S3_LOCKS=os.path.join(d, "locks"),
                   S3_PREREG=os.path.join(d, "prereg.json"), S3_PY="/bin/false")
        os.makedirs(env["S3_LOCKS"], exist_ok=True)
        if not os.path.exists(env["S3_PREREG"]):
            json.dump(dict(status="DRAFT"), open(env["S3_PREREG"], "w"))
        if dry:
            env["S3_DRY"] = "1"
        env.update(extra or {})
        return subprocess.run(["bash", DRIVER, chain], env=env, capture_output=True, text=True, timeout=120)

    def out(self, d, *p):
        return os.path.join(d, "out", *p)

    def ran(self, d):
        f = self.out(d, "ran.txt")
        return open(f).read().split() if os.path.exists(f) else []

    def test_lock_strings_and_syntax(self):
        t = open(DRIVER).read()
        self.assertIn("flock $LOCKS/gpu.lock flock $LOCKS/cpu.lock timeout --signal=KILL", t)
        self.assertIn("flock $LOCKS/cpucompute.lock timeout --signal=KILL", t)
        self.assertIn("-m unittest test_s3 test_d3c test_d3b test_d3 test_ft", t); self.assertIn("s3_lock.py check", t)
        for w in ("pkill", "killall", "pgrep"):
            self.assertNotIn(w, t)
        self.assertEqual(subprocess.run(["bash", "-n", DRIVER]).returncode, 0)
        self.assertEqual(subprocess.run(["bash", DRIVER, "chain1"], capture_output=True).returncode, 2)

    def test_guards_triggers_resume(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d(d, dry=False); self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
            open(self.out(d, "APPROVED_a1"), "w")
            r = self.run_d(d, dry=False); self.assertEqual(r.returncode, 5)
            json.dump(dict(status="FROZEN test"), open(os.path.join(d, "prereg.json"), "w"))
            r = self.run_d(d, dry=False, extra=dict(S3_PY=PY)); self.assertEqual(r.returncode, 5); self.assertIn("lockcheck failed", r.stdout)
            for c in ("a2", "b1", "b2"):
                self.assertEqual(self.run_d(d, chain=c).returncode, 2, c)
            self.assertEqual(self.ran(d), [])
            self.assertEqual(self.run_d(d).returncode, 0); n1 = len(self.ran(d)); self.assertEqual(n1, len(chain_steps("a1")))
            self.assertEqual(self.run_d(d).returncode, 0); self.assertEqual(len(self.ran(d)), n1)            # resume
            self.assertEqual(self.run_d(d, chain="a2").returncode, 0)
            self.assertEqual(self.run_d(d, chain="b1").returncode, 6)
            json.dump(dict(label="KILL-PREDICTOR"), open(self.out(d, "verdict_a.json"), "w")); self.assertEqual(self.run_d(d, chain="b1").returncode, 6)
            json.dump(dict(label="PASS-PREDICTOR"), open(self.out(d, "verdict_a.json"), "w"))
            json.dump(dict(c_star=None, adc_run=False), open(self.out(d, "steer.json"), "w"))
            self.assertEqual(self.run_d(d, chain="b1").returncode, 0)
            ran = self.ran(d); self.assertNotIn("AST_q5greedy", ran); self.assertNotIn("AON_copy", ran); self.assertNotIn("APC_q5greedy", ran)
            self.assertNotIn("ADC_q5greedy", ran); self.assertIn("adccheck", ran); self.assertIn("AFC_q5greedy", ran); self.assertIn("copypilot", ran)
            self.assertEqual(self.run_d(d, chain="b2").returncode, 6)
            json.dump(dict(chain_b2_any=True, chain_b2_required=dict(ADC=True, AST=False)), open(self.out(d, "verdict_b.json"), "w"))
            self.assertEqual(self.run_d(d, chain="b2").returncode, 0)
            ran = self.ran(d); self.assertIn("RD8_q5greedy", ran); self.assertNotIn("RS1_q5greedy", ran)

    def test_stop_42_failures_43_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d(d, cap=400); self.assertEqual(r.returncode, 42, r.stdout); self.assertEqual(self.ran(d), ["tests_a1", "split", "axis"])
        for extra, rc in ((dict(FAIL_AT="axis"), 1), (dict(FAIL_AT="split", FAIL_RC="3"), 1), (dict(SLEEP_AT="split", S3_DRY_TIMEOUT="2"), 43),
                          (dict(KILL_AT="split"), 1), (dict(READ_STDIN_AT="split"), 0)):
            with tempfile.TemporaryDirectory() as d:
                self.assertEqual(self.run_d(d, extra=extra).returncode, rc, extra)
        with tempfile.TemporaryDirectory() as d:
            import time
            os.makedirs(self.out(d), exist_ok=True)
            open(self.out(d, "a1.inflight"), "w").write(f"axis {int(time.time()) - 100} 1200\n")
            self.run_d(d)
            rec = [l.split() for l in open(self.out(d, "a1_used.log")) if l.strip().endswith("RECOVERED")]
            self.assertEqual(rec[0][0], "axis"); self.assertTrue(95 <= int(rec[0][1]) <= 130)

    def test_optional_skip(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(self.out(d, "done"), exist_ok=True)
            open(self.out(d, "a2.done"), "w"); json.dump(dict(label="PASS-PREDICTOR"), open(self.out(d, "verdict_a.json"), "w"))
            json.dump(dict(c_star=0.25, adc_run=True), open(self.out(d, "steer.json"), "w"))
            for s in chain_steps("b1"):
                if s[4] == "req":
                    open(self.out(d, "done", s[0] + ".done"), "w")
            open(self.out(d, "b1_used.log"), "w").write(f"pre {10800 - 600} 0\n")
            r = self.run_d(d, chain="b1"); self.assertEqual(r.returncode, 0, r.stdout)
            self.assertIn("skip optional A_4M_q5rp", open(self.out(d, "launch.log")).read())
            self.assertEqual(self.ran(d), ["AL_copy", "AL_q1", "verdict_b1_final"])


class FakeR:
    """What s3_verdict.verdict_b needs from the runner; reuse files are the real (read-only) q1 files."""
    def __init__(self, out):
        self.out, self.S, self.L9 = out, S, 9

    def p(self, *x):
        return os.path.join(self.out, *x)

    def jload(self, f):
        return json.load(open(f))

    def jmaybe(self, f):
        return json.load(open(f)) if os.path.exists(f) else None

    def check(self, rel):
        return os.path.join(LINE, rel)


class VerdictBFinality(unittest.TestCase):
    """Fable must-fix 8: finality is decided from the random-set files, not from b2.done (written after verdict_b2)."""
    def dump(self, d, arm, part, obj):
        os.makedirs(os.path.join(d, "eval", arm), exist_ok=True); json.dump(obj, open(os.path.join(d, "eval", arm, part + ".json"), "w"))

    def test_provisional_then_final(self):
        import s3_verdict as V
        with tempfile.TemporaryDirectory() as d:
            json.dump(dict(label="PASS-PREDICTOR"), open(os.path.join(d, "verdict_a.json"), "w"))
            json.dump(dict(c_star=None, adc_run=True, delta_A_q5f=dict(raw=0.03)), open(os.path.join(d, "steer.json"), "w"))
            json.dump(dict(cancel_ok=True, realised_cancellation_l9=1.0), open(os.path.join(d, "adccheck.json"), "w"))
            G = lambda k, hit=0: dict(gens=[gen(i < k, i < hit, 300, i) for i in range(200)])
            self.dump(d, "base", "q5greedy", G(10)); self.dump(d, "A_4M", "q5greedy", G(120, 100)); self.dump(d, "K10_4M", "q5greedy", G(90))
            self.dump(d, "ADC", "q5greedy", G(40, 20))
            q1A = V._q1(FakeR(d), S.screen_q1("A_4M")); self.dump(d, "ADC", "q1", dict(q1=q1A))
            sc = [dict(ok=True, sim=1.0, exact=True)] * 190 + [dict(ok=False, sim=0.5, exact=False)] * 10
            for a in ("base", "A0", "ADC"):
                self.dump(d, a, "copy", dict(scores=sc, ok_rate=0.95))
            v = V.verdict_b(FakeR(d))
            self.assertTrue(v["chain_b2_required"]["ADC"]); self.assertEqual(v["labels"]["ADC"]["label"], "PROVISIONAL")
            self.assertTrue(v["label_status"].startswith("PROVISIONAL")); self.assertEqual(v["labels"]["AST"]["label"], "NOT-RUN")
            for s_ in S.ST["random_seeds"]:
                self.dump(d, f"RD{s_}", "q5greedy", G(118))
            v = V.verdict_b(FakeR(d))
            self.assertEqual(v["label_status"], "FINAL"); self.assertEqual(v["labels"]["ADC"]["label"], "CAUSAL-PASS")
            json.dump(dict(cancel_ok=False), open(os.path.join(d, "adccheck.json"), "w"))
            self.assertEqual(V.verdict_b(FakeR(d))["labels"]["ADC"]["label"], "INVALID")
            json.dump(dict(c_star=None, adc_run=False, delta_A_q5f=dict(raw=-0.01)), open(os.path.join(d, "steer.json"), "w"))
            v = V.verdict_b(FakeR(d)); self.assertEqual((v["labels"]["ADC"]["label"], v["labels"]["ADC"]["reason"]), ("KILL-CAUSE", "NO-DRIFT"))


@unittest.skipUnless(os.environ.get("S3_SMOKE_TEST") == "1", "tiny-model smoke only with S3_SMOKE_TEST=1")
class Smoke(unittest.TestCase):
    def test_every_command_tiny(self):
        import torch
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "out"); ad = os.path.join(d, "adp"); os.makedirs(ad)
            R = RUN.Runner3S(RUN.build_parser().parse_args(["--smoke", "--out", out, "split"])); pm = R.new_model()
            for k, tag in enumerate(S.SCREEN_TAGS):
                g = torch.Generator().manual_seed(k + 1); sd = {}
                for n, q in pm.named_parameters():
                    if q.requires_grad:
                        sd[n] = (torch.randn(q.shape, generator=g) * (0.02 * (1 + k % 5) if "lora_B" in n else 0.2)).float()
                torch.save(sd, os.path.join(ad, tag + ".pt"))
            env = dict(os.environ, S3_SMOKE_ADAPTERS=ad)
            run = lambda c: subprocess.run([PY, os.path.join(HERE, "s3_run.py"), "--smoke", "--out", out] + c, capture_output=True, text=True, timeout=900, env=env)
            cmds = [["split"], ["axis"], ["eval", "--arm", "base", "--part", "q5greedy"], ["eval", "--arm", "base", "--part", "q5rp"]] + \
                   [["eval", "--arm", t, "--part", "q5greedy"] for t in S.SCREEN_TAGS] + [["drift"], ["verdict_a"]]
            for c in cmds:
                r = run(c); self.assertEqual(r.returncode, 0, (c, r.stdout[-1500:], r.stderr[-3000:]))
            va = json.load(open(os.path.join(out, "verdict_a.json"))); self.assertIn(va["label"], S.RA["labels"])
            va["label"] = "PASS-PREDICTOR"; json.dump(va, open(os.path.join(out, "verdict_a.json"), "w"))     # smoke only: force eligibility
            for c in (["copypilot"], ["dose"]):
                r = run(c); self.assertEqual(r.returncode, 0, (c, r.stderr[-3000:]))
            st = json.load(open(os.path.join(out, "steer.json")))
            arms = (["ADC"] if st["adc_run"] else []) + ["AFC"] + (["AST", "AON"] if st["c_star"] is not None else [])
            cmds = [["eval", "--arm", a, "--part", "q5greedy"] for a in arms + (["APC"] if st["c_star"] is not None else [])] + [["adccheck"]] + \
                   [["eval", "--arm", a, "--part", "copy"] for a in ["base", "A0"] + arms] + [["eval", "--arm", a, "--part", "q1"] for a in arms] + [["verdict_b"]]
            for c in cmds:
                r = run(c); self.assertEqual(r.returncode, 0, (c, r.stdout[-1500:], r.stderr[-3000:]))
            vb = json.load(open(os.path.join(out, "verdict_b.json"))); self.assertIn("ADC", vb["labels"])
            Z = np.load(os.path.join(out, "steer.npz")); self.assertIn("AFC", Z.files)
            self.assertTrue(os.path.exists(os.path.join(out, "adccheck.json"))); self.assertTrue(os.path.exists(os.path.join(out, "copy_window.json")))
            ax = json.load(open(os.path.join(out, "axis.json"))); self.assertIn("validity_auc", ax)


if __name__ == "__main__":
    unittest.main()
