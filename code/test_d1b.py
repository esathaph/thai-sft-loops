"""CPU unit tests for D1b (DEVIATIONS D2): gate arithmetic, verdict rule, driver cap/STOP/exit codes (dry mode, no GPU, no locks).
run: cd scripts; /home/user/flyproj/.venv/bin/python -m unittest test_d1b"""
import os, sys, json, subprocess, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["LOCALFT_CPU"] = "1"
import d1b_eval as E

HERE = os.path.dirname(os.path.abspath(__file__))
def S(loop, hit, thai=0.9, eos=None): return dict(n=200, loop=loop, hit=hit, eos=200 - hit, thai=thai, median_eos_len=380.0)
def entry(q1, lo, bad=()):
    gp = {k: True for k in ["belebele_th", "xcopa_th", "xnli_th", "belebele_en", "mmlu_1000", "alpaca_nll", "q5_loop", "q5_hit_limit", "q5_thai_ratio"]}
    for k in bad: gp[k] = False
    return dict(q1=q1, gain=0.49 - q1, ci=[lo, lo + 0.01], gate_pass=gp)


class T(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((E.CAP, E.RP, E.LOOP_TOL, E.HIT_TOL), (1024, 1.1, 5, 5))
        self.assertEqual(len(E.STEPS), 7); self.assertEqual(E.STEPS[0], "base")

    def test_q5_gate_integer_edges(self):
        b = S(13, 36)
        self.assertTrue(E.q5_gate(S(18, 41), b)["q5_all"])          # exactly +5 / +5 passes (no float edge)
        self.assertFalse(E.q5_gate(S(19, 36), b)["q5_loop"])
        self.assertFalse(E.q5_gate(S(13, 42), b)["q5_hit_limit"])
        self.assertTrue(E.q5_gate(S(13, 36, 0.85), S(13, 36, 0.90))["q5_thai_ratio"])   # drop 0.05 allowed
        self.assertFalse(E.q5_gate(S(13, 36, 0.80), S(13, 36, 0.90))["q5_thai_ratio"])
        self.assertTrue(E.q5_gate(S(2, 5), b)["q5_all"])             # better than base passes (one-sided)

    def test_adapter_paths(self):
        self.assertIsNone(E.step_adapter("base"))
        self.assertTrue(E.step_adapter("lr0.0001_4M").endswith("arms/lr0.0001/ckpt_4/adapter.pt"))
        self.assertTrue(E.step_adapter("lr0.0004_0.5M").endswith("arms/lr0.0004/ckpt_1/adapter.pt"))
        self.assertTrue(E.step_adapter("lr0.0001_1M").endswith("ckpt_2/adapter.pt"))

    def test_summarize(self):
        g = [dict(loop=True, hit_limit=True, thai_ratio=1.0, n_new=1024), dict(loop=False, hit_limit=False, thai_ratio=0.5, n_new=300)]
        s = E.summarize(g); self.assertEqual((s["loop"], s["hit"], s["eos"], s["median_eos_len"]), (1, 1, 1, 300.0))

    def test_verdict(self):
        score = dict(per_arm={"lr0.0001": {"0.5": entry(0.43, 0.05), "1": entry(0.42, 0.05), "4": entry(0.41, 0.06)},
                              "lr0.0004": {"0.5": entry(0.44, 0.04), "1": entry(0.43, 0.04), "4": entry(0.40, 0.07, bad=["alpaca_nll"])}})
        summ = {"base": dict(rp=S(12, 30), greedy=S(13, 36)), "lr0.0001_4M": dict(rp=S(16, 19)), "lr0.0001_1M": dict(rp=S(44, 57)),
                "lr0.0004_4M": dict(rp=S(10, 10))}
        v = E.verdict(score, summ)
        self.assertEqual(v["verdict"], "PASS"); self.assertEqual(v["best"]["step"], "lr0.0001_4M")   # 4e-4/4M has lower q1 but fails alpaca
        self.assertFalse([c for c in v["candidates"] if c["step"] == "lr0.0001_1M"][0]["all_pass"])
        self.assertIn("lr0.0004_1M", v["missing"])
        summ["lr0.0001_4M"] = dict(rp=S(40, 19)); self.assertEqual(E.verdict(score, summ)["verdict"], "FAIL")
        summ["base"] = dict(rp=S(25, 30)); self.assertEqual(E.verdict(score, summ)["verdict"], "INVALID-BASE")
        score["per_arm"]["lr0.0001"]["4"]["ci"] = [-0.01, 0.0]
        summ["base"] = dict(rp=S(12, 30)); summ["lr0.0001_4M"] = dict(rp=S(16, 19)); self.assertEqual(E.verdict(score, summ)["verdict"], "FAIL")  # CI includes 0

    def run_driver(self, out, cap, rc=0, seed_used=None):
        os.makedirs(out, exist_ok=True)
        open(os.path.join(out, "tests.done"), "w").write("x")
        if seed_used is not None: open(os.path.join(out, "used.log"), "w").write("seed %d 0\n" % seed_used)
        open(os.path.join(out, "dry.sh"), "w").write('[ "$1" = "%s" ] && exit %d\ntouch "$2/$1.done"\n' % ("lr0.0001_1M", rc) if rc else 'touch "$2/$1.done"\n')
        env = dict(os.environ, D1B_DRY="1", D1B_OUT=out, D1B_CAP=str(cap), D1B_DRY_CMD=os.path.join(out, "dry.sh"))
        return subprocess.run(["bash", os.path.join(HERE, "queue_d1b.sh")], env=env, capture_output=True, text=True, timeout=120)

    def test_driver_ok_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_driver(d, 10800); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            for s in E.STEPS: self.assertTrue(os.path.exists(os.path.join(d, s + ".done")))
            n = len(open(os.path.join(d, "used.log")).read().splitlines())
            r = self.run_driver(d, 10800); self.assertEqual(r.returncode, 0)   # resume: steps skipped, only verdict re-runs
            self.assertEqual(len(open(os.path.join(d, "used.log")).read().splitlines()), n + 1)

    def test_driver_stop_42(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_driver(d, 10800, seed_used=10800 - 1499); self.assertEqual(r.returncode, 42)   # 1499 < 1500 left
            self.assertFalse(os.path.exists(os.path.join(d, "base.done")))
        with tempfile.TemporaryDirectory() as d:
            r = self.run_driver(d, 10800, seed_used=10800 - 1500); self.assertEqual(r.returncode, 0)   # exactly enough

    def test_driver_exception_1_and_seconds_logged(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_driver(d, 10800, rc=1); self.assertEqual(r.returncode, 1)
            u = open(os.path.join(d, "used.log")).read().splitlines()
            self.assertTrue(any(l.startswith("lr0.0001_1M ") and l.endswith(" 1") for l in u))   # failed step logged with seconds and rc
            self.assertTrue(os.path.exists(os.path.join(d, "lr0.0001_4M.done"))); self.assertFalse(os.path.exists(os.path.join(d, "lr0.0001_0.5M.done")))

    def test_driver_syntax_and_locks_present(self):
        t = open(os.path.join(HERE, "queue_d1b.sh")).read()
        self.assertIn("flock $LOCKS/gpu.lock flock $LOCKS/cpu.lock timeout --signal=KILL", t)
        self.assertEqual(subprocess.run(["bash", "-n", os.path.join(HERE, "queue_d1b.sh")]).returncode, 0)


if __name__ == "__main__":
    unittest.main()
