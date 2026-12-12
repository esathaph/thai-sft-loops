"""CPU unit tests for LOCAL-FT D3c (seed-2 replication of D3b). run: cd scripts; /home/user/flyproj/.venv/bin/python -m unittest test_d3c
Covers: prereg constants (D3/D3b gates and memory unchanged; reuse sha256s), the fresh q5d draw on the real data (disjoint from D1, D3,
q5b, q5c, training texts and the SD pool; frozen sha256), the seed-2 plan (D3 chain-3 design; frozen sha256 and steps), the pooled
seed-1 + seed-2 factor, every outcome label, the A2 loss dispatch, a CLI parse test of every driver call path, the driver's guards,
cap/STOP/exit codes/resume/recovery/retry (dry mode), and an END-TO-END scorer test on synthetic trees with the REAL json structure
(generators from test_d3b, checked there against the real D3 files, and here against the real D3b seed-1 files) through cmd_verdict.
The tiny-model smoke of every command (d3_run and d3b_run --smoke for the references, then d3c_run --smoke) runs only with D3C_SMOKE_TEST=1."""
import os, sys, json, subprocess, tempfile, unittest, time, random, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["LOCALFT_CPU"] = "1"
import numpy as np, torch
import ft_lib as L
import d3_lib as D3
import d3b_lib as B
import d3c_lib as C
import d3c_run
import d3_lock as K3
import d3c_lock as KC
from test_d3b import _q5_file, _nll_file, _mc_file, _kl_file, jw, N_Q5, MC_N, DT, D1SP

torch.set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__))
DRIVER = os.path.join(HERE, "queue_d3c.sh")
D3SPLIT = os.path.join(D3.DEFAULT_OUT, "split.json")
D3BSPLIT = os.path.join(B.DEFAULT_OUT, "split.json")
REAL = os.path.exists(D3SPLIT) and os.path.exists(D3BSPLIT)


class Constants(unittest.TestCase):
    def test_prereg_matches_frozen_d3_d3b(self):
        J, P3, P3B = C.P3C, D3.P3, B.P3B
        self.assertTrue(J["status"].startswith(("DRAFT", "THRESHOLD-LOCKED", "FROZEN")))
        for k in ("q5_loop_max_rise_count", "q5_hit_max_rise_count", "q5_thai_ratio_max_drop", "base_invalid_rp_loops"):
            self.assertEqual(J["gates"][k], P3["gates"][k], k)
        self.assertEqual(J["gates"]["accuracy_drop_max_pp"], L.PREREG["gates"]["accuracy_drop_max_pp"])
        self.assertEqual(J["gates"]["q4_nll_rise_max_nats_per_char"], L.PREREG["gates"]["q4_nll_rise_max_nats_per_char"])
        self.assertEqual((J["memory"]["cuda_memory_fraction"], J["memory"]["loss_chunk_tokens"], J["memory"]["kl_chunk_fallback"]),
                         (P3["generation"]["cuda_memory_fraction"], P3["training"]["loss_chunk_tokens"], P3B["memory"]["kl_chunk_fallback"]))
        self.assertEqual(C.ARMS, {"A2": 0.0, "K2": 1.0}); self.assertEqual(C.ARMS["K2"], B.ARMS["K10"])
        self.assertEqual((J["arms"]["seed_lora_init"], J["data"]["seed_train_s2"]), (1, 2))                     # D3 chain-3 design
        self.assertEqual(P3["seed2"]["design"].count("LoRA init seed 1"), 1); self.assertIn("Random(2)", P3["seed2"]["design"])
        S = J["training"]["steps"]; self.assertEqual((S["ckpt_1M"], S["ckpt_2M"], S["ckpt_4M"], S["total"]), (332, 658, 1315, 1315))
        self.assertEqual(set(KC.LOCKED_BLOCKS) - set(J), set())
        if J["status"].startswith("DRAFT"):
            self.assertIsNone(J["locked_sha256"]); self.assertIsNone(J["code_sha256"])
        if J.get("locked_sha256"):
            self.assertEqual(J["locked_sha256"], KC.locked_sha(J))
        for f, h in (J.get("code_sha256") or {}).items():
            self.assertEqual(K3.sha_file(os.path.join(D3.LINE, f)), h, f)

    @unittest.skipUnless(REAL, "no D3/D3b results on disk")
    def test_reuse_sha256(self):
        R = C.P3C["reuse"]
        self.assertEqual(K3.sha_file(D3BSPLIT), R["d3b_split_sha256"])
        for rel, h in R["d3b_eval_sha256"].items():
            self.assertEqual(K3.sha_file(os.path.join(B.DEFAULT_OUT, "eval", rel)), h, rel)
        self.assertEqual(K3.sha_file(os.path.join(B.DEFAULT_OUT, "verdict.json")), R["d3b_verdict_sha256"])


@unittest.skipUnless(REAL, "no D3/D3b splits on disk")
class Draws(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sp3, cls.sp3b = json.load(open(D3SPLIT)), json.load(open(D3BSPLIT))
        cls.sd_user = {D3.norm(L.user_text(DT["tr_I"][r], DT["tr_N"][r])) for r in cls.sp3["sd_pool"]}
        cls.prev = cls.sp3["q5_d3_idx"] + cls.sp3b["q5_d3b_idx"] + cls.sp3b["q5_d3c_idx"]
        d = C.P3C["data"]
        cls.q5d, cls.nc = C.make_q5d(DT["tr_I"], DT["te_I"], DT["te_N"], D1SP, cls.prev, cls.sd_user, d["n_q5_d3d"], d["seed_q5_d3d"])

    def test_q5d_fresh_and_frozen(self):
        q5d, n = self.q5d, D3.norm
        self.assertEqual(len(set(q5d)), 200); self.assertEqual(q5d, sorted(q5d)); self.assertEqual(self.nc, 2543)
        self.assertEqual(K3.list_sha(q5d), C.P3C["frozen_draws"]["q5_d3d_idx_sorted_sha256"])
        old = set(D1SP["q1_test_idx"]) | set(D1SP["q5_test_idx"]) | set(self.prev)
        self.assertFalse(set(q5d) & old)
        for s in (self.sp3["q5_d3_idx"], self.sp3b["q5_d3b_idx"], self.sp3b["q5_d3c_idx"]):
            self.assertFalse(set(q5d) & set(s))
        txt = {n(DT["te_I"][i]) for i in q5d}; self.assertEqual(len(txt), 200)
        self.assertFalse(txt & {n(DT["te_I"][i]) for i in old})                                     # every previous q5 text, q1, D1 q5
        self.assertFalse(txt & {n(x) for x in DT["tr_I"]})                                          # training instructions
        self.assertFalse(txt & {n(L.user_text(DT["tr_I"][r], DT["tr_N"][r])) for r in self.sp3["train_order_head"]})
        self.assertFalse(txt & self.sd_user)
        self.assertTrue(all(D3.q5_like(DT["te_I"][i], DT["te_N"][i]) for i in q5d))

    def test_seed2_plan_frozen(self):   # D3 chain-3 design, built by the runner exactly as split3c does (CPU, ~30 s)
        with tempfile.TemporaryDirectory() as d:
            a = argparse.Namespace(out=d, ref=None, ref3b=None, device="cpu", smoke=False, parse_only=False, cmd="split3c")
            R = d3c_run.Runner3c(a)
            self.assertEqual(R.d["seed_lora_init"], 1)
            dr = R.build_draws()
            self.assertEqual(C.plan_sha(dr["plan"]), C.P3C["frozen_draws"]["plan_s2_sha256"]); self.assertEqual(dr["cks"], [332, 658, 1315])
            self.assertEqual(dr["q5d"], self.q5d)
            used = {r for mb in dr["plan"] for r in mb}; s1 = {r for mb in dr["seed1_plan"] for r in mb}
            self.assertTrue(used <= set(self.sp3["train_order_head"])); self.assertFalse(used & set(self.sp3["sd_pool"]))
            self.assertNotEqual(dr["plan"], dr["seed1_plan"]); self.assertEqual(len(used & s1), 4640); self.assertEqual(len(used), 8320)


class Rules(unittest.TestCase):
    def flags(self, n_loop, n=200, offset=0):
        return [1 if offset <= i < offset + n_loop else 0 for i in range(n)]

    def test_pooled_factor(self):
        p = C.pooled_factor(self.flags(13), self.flags(2), self.flags(12), self.flags(2))
        self.assertEqual((p["point"], p["seed1_point"], p["seed2_point"], p["n"]), (21, 11, 10, 400)); self.assertGreater(p["lo"], 0); self.assertEqual(p["zone"], "KL-BETTER")
        self.assertEqual(p, C.pooled_factor(self.flags(13), self.flags(2), self.flags(12), self.flags(2)))   # deterministic
        q = C.pooled_factor(self.flags(5), self.flags(4, offset=100), self.flags(6), self.flags(5, offset=100))
        self.assertEqual(q["point"], 2); self.assertLess(q["lo"], 0); self.assertEqual(q["zone"], "INCONCLUSIVE")
        r = C.pooled_factor(self.flags(2), self.flags(13), self.flags(2), self.flags(12)); self.assertEqual(r["zone"], "A-BETTER")
        # different prompt-set sizes are resampled independently
        s = C.pooled_factor(self.flags(5, n=100), self.flags(0, n=100), self.flags(5), self.flags(0)); self.assertEqual((s["point"], s["n"]), (10, 300))

    def test_outcome_labels(self):
        f = C.outcome_label
        KB_ = dict(point=10, lo=5.0, hi=15.0, zone="KL-BETTER"); INC = dict(point=3, lo=-2.0, hi=8.0, zone="INCONCLUSIVE")
        PO, PI = dict(lo=6.0), dict(lo=-1.0)
        self.assertEqual(f(21, True, "PASS", KB_, PO), "INVALID-BASE")
        self.assertEqual(f(0, False, "PASS", KB_, PO), "INCOMPLETE")
        self.assertEqual(f(0, True, "PASS", KB_, PO), "REPLICATED")
        self.assertEqual(f(0, True, "FAIL", KB_, PO), "WEAKER")                      # factor shown, gate missed
        self.assertEqual(f(0, True, "PASS", INC, PO), "WEAKER")                      # gate passed, factor not shown, pooled excludes 0
        self.assertEqual(f(0, True, "PASS", INC, PI), "INCONCLUSIVE")
        self.assertEqual(f(0, True, "PASS", dict(point=0, lo=-5.0, hi=5.0, zone="INCONCLUSIVE"), PO), "NOT-REPLICATED")
        self.assertEqual(f(0, True, "FAIL", dict(point=-4, lo=-9.0, hi=1.0, zone="INCONCLUSIVE"), PI), "NOT-REPLICATED")
        self.assertEqual(f(20, True, "PASS", KB_, PO), "REPLICATED")                  # 20 is still a valid base
        self.assertTrue(C.counts_as_replication("REPLICATED")); self.assertFalse(C.counts_as_replication("WEAKER")); self.assertFalse(C.counts_as_replication("INCONCLUSIVE"))
        self.assertEqual(C.label_after("REPLICATED"), "KL-FIXES-2SEED")

    def test_a2_uses_d3_loss_and_k2_the_d3b_loss(self):
        src = open(os.path.join(HERE, "d3c_run.py")).read()
        self.assertIn("if lam != 0.0:\n            return super().kl_step(pm, core, opt, params, encs, lam, lr, chunk)", src)
        self.assertIn("v, wv = D3.weighted_nll(core, ids, att, lab, Wm, grad=True, chunk=chunk)", src)
        self.assertIn('self.d["seed_lora_init"] = C.P3C["arms"]["seed_lora_init"]', src)
        self.assertIn("class Runner3c(d3b_run.Runner3b)", src); self.assertNotIn("def new_model", src)     # inherited: 0.92 cap
        self.assertIn("B.weighted_nll_kl(pm, core, ids, att, lab, Wm, grad=True, chunk=chunk)", open(os.path.join(HERE, "d3b_run.py")).read())


def list_steps():
    r = subprocess.run(["bash", DRIVER, "chain1"], env=dict(os.environ, D3C_LIST="1"), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return [l.split("|") for l in r.stdout.strip().splitlines()]


class Cli(unittest.TestCase):
    def test_every_driver_call_path_parses(self):
        seen = set()
        for name, kind, est, to, req, args in list_steps():
            self.assertIn(kind, ("gpu", "cpu")); self.assertIn(req, ("req", "opt")); int(est); self.assertLessEqual(int(to), 2700)
            if args.strip() == "TESTS":
                seen.add("TESTS"); continue
            self.assertEqual(d3c_run.main(["--parse-only"] + args.split()), 0, (name, args)); seen.add(args.split()[0])
        self.assertEqual(seen, {"TESTS", "split3c", "memprobe", "train", "eval", "verdict"})
        n = [s[0] for s in list_steps()]
        self.assertEqual(n[0], "tests_chain1"); self.assertLess(n.index("memprobe"), n.index("trainA2_1M"))
        self.assertLess(n.index("base_q5rp"), n.index("trainA2_1M")); self.assertLess(n.index("K2_4M_gates"), n.index("verdict"))
        self.assertTrue(all(s[4] == "opt" for s in list_steps()[n.index("verdict") + 1:]))

    def test_invalid_command_lines(self):
        for bad in (["eval", "--model", "base", "--part", "gates"], ["eval", "--model", "base", "--ckpt", "4M", "--part", "q5rp"],
                    ["eval", "--model", "A2", "--ckpt", "1M", "--part", "q5rp"], ["eval", "--model", "K2", "--part", "q5rp"],
                    ["eval", "--model", "K2", "--ckpt", "4M", "--part", "envcheck"], ["--smoke", "split3c"], ["--smoke", "--ref", "x", "verdict"]):
            self.assertEqual(d3c_run.main(["--parse-only"] + bad), 2, bad)
        for bad in (["train", "--arm", "A", "--until", "4M"], ["train", "--arm", "K10", "--until", "4M"], ["eval", "--model", "K10", "--ckpt", "4M", "--part", "q5rp"],
                    ["eval", "--model", "K2", "--ckpt", "4M", "--part", "q5c"], ["ship"]):
            with self.assertRaises(SystemExit):
                d3c_run.main(["--parse-only"] + bad)

    def test_cli_subprocess_precondition(self):
        py = sys.executable
        r = subprocess.run([py, os.path.join(HERE, "d3c_run.py"), "--parse-only", "train", "--arm", "K2", "--until", "4M"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        with tempfile.TemporaryDirectory() as d:   # train without memprobe.json -> precondition exit 3 (not exception 1)
            r = subprocess.run([py, os.path.join(HERE, "d3c_run.py"), "--out", d, "--device", "cpu", "train", "--arm", "A2", "--until", "1M"],
                               capture_output=True, text=True, timeout=120, env=dict(os.environ, LOCALFT_CPU="1"))
            self.assertEqual(r.returncode, 3, r.stdout + r.stderr); self.assertIn("memprobe", r.stderr)

    def test_lockcheck_contract(self):
        J = json.load(open(os.path.join(D3.LINE, "prereg_d3c.json")))
        self.assertIn("status not FROZEN", KC.lockcheck(dict(J, status="DRAFT")))
        Q = dict(J, status="FROZEN test"); Q["locked_sha256"] = KC.locked_sha(Q); Q["code_sha256"] = KC.code_sha()
        self.assertEqual(KC.lockcheck(Q), [])
        Q2 = json.loads(json.dumps(Q)); Q2["gates"]["q5_loop_max_rise_count"] = 6; self.assertIn("locked blocks changed since THRESHOLD-LOCK", KC.lockcheck(Q2))
        Q3 = json.loads(json.dumps(Q)); Q3["code_sha256"]["scripts/d3c_run.py"] = "0" * 64; self.assertIn("code changed: scripts/d3c_run.py", KC.lockcheck(Q3))
        for f in ("scripts/d3b_run.py", "scripts/d3b_lib.py", "prereg_d3b.json", "scripts/d3_run.py", "scripts/ft_lib.py", "prereg_d3.json"):
            self.assertIn(f, KC.CODE_FILES)


class Driver(unittest.TestCase):
    STUB = r'''name=$1; out=$2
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

    def run_d(self, d, cap=10800, extra=None, dry=True):
        stub = os.path.join(d, "stub.sh"); open(stub, "w").write(self.STUB)
        env = dict(os.environ, D3C_OUT=os.path.join(d, "out"), D3C_CAP=str(cap), D3C_DRY_CMD=stub, D3C_LOCKS=os.path.join(d, "locks"),
                   D3C_PREREG=os.path.join(d, "prereg.json"), D3C_PY="/bin/false")
        os.makedirs(env["D3C_LOCKS"], exist_ok=True)
        if not os.path.exists(env["D3C_PREREG"]):
            json.dump(dict(status="DRAFT"), open(env["D3C_PREREG"], "w"))
        if dry:
            env["D3C_DRY"] = "1"
        env.update(extra or {})
        return subprocess.run(["bash", DRIVER, "chain1"], env=env, capture_output=True, text=True, timeout=120)

    def out(self, d, *p):
        return os.path.join(d, "out", *p)

    def ran(self, d):
        f = self.out(d, "ran.txt")
        return open(f).read().split() if os.path.exists(f) else []

    def used(self, d):
        return [l.split() for l in open(self.out(d, "chain1_used.log")).read().splitlines()]

    def test_lock_strings_and_syntax(self):
        t = open(DRIVER).read()
        self.assertIn("flock $LOCKS/gpu.lock flock $LOCKS/cpu.lock timeout --signal=KILL", t)
        self.assertIn("flock $LOCKS/cpucompute.lock timeout --signal=KILL", t)
        self.assertIn("-m unittest test_d3c test_d3b test_d3 test_ft", t); self.assertIn("d3c_lock.py check", t)
        self.assertEqual(subprocess.run(["bash", "-n", DRIVER]).returncode, 0)
        self.assertEqual(subprocess.run(["bash", DRIVER, "chain2"], capture_output=True).returncode, 2)

    def test_guards(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d(d, dry=False); self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
            open(self.out(d, "APPROVED_chain1"), "w")
            r = self.run_d(d, dry=False); self.assertEqual(r.returncode, 5); self.assertIn("not FROZEN", r.stdout)
            json.dump(dict(status="FROZEN test"), open(os.path.join(d, "prereg.json"), "w"))
            r = self.run_d(d, dry=False, extra=dict(D3C_PY=sys.executable)); self.assertEqual(r.returncode, 5); self.assertIn("lockcheck failed", r.stdout)
            self.assertEqual(self.ran(d), [])

    def test_real_prereg_lock_state(self):
        pre = os.path.join(D3.LINE, "prereg_d3c.json"); J = json.load(open(pre))
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "d3c_lock.py"), "check", pre], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0 if J["status"].startswith("FROZEN") else 1, r.stdout)

    def test_ok_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d(d); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(self.ran(d), [s[0] for s in list_steps()])
            n = len(self.used(d)); r = self.run_d(d); self.assertEqual(r.returncode, 0); self.assertEqual(len(self.used(d)), n)
            self.assertTrue(os.path.exists(self.out(d, "chain1.done")))

    def test_stop_42_and_optional_skip(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d(d, cap=150 * 12 // 10 - 1); self.assertEqual(r.returncode, 42); self.assertEqual(self.ran(d), [])
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(self.out(d, "done"))
            for s in [l[0] for l in list_steps() if l[4] == "req"]:
                open(self.out(d, "done", s + ".done"), "w")
            open(self.out(d, "chain1_used.log"), "w").write("seed %d 0\n" % (10800 - 500))       # 500 left: 150/100-s steps fit, 400/600 do not
            r = self.run_d(d); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(self.ran(d)[:2], ["A2_4M_klbase", "K2_4M_klbase"]); self.assertIn("skip optional", open(self.out(d, "launch.log")).read())

    def test_exception_1_timeout_43_kill_1_stdin(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d(d, extra=dict(FAIL_AT="trainK2_2M")); self.assertEqual(r.returncode, 1)
            u = self.used(d); self.assertEqual((u[-1][0], u[-1][2]), ("trainK2_2M", "1")); self.assertFalse(os.path.exists(self.out(d, "chain1.inflight")))
        with tempfile.TemporaryDirectory() as d:
            t0 = time.time(); r = self.run_d(d, extra=dict(SLEEP_AT="split3c", D3C_DRY_TIMEOUT="1")); self.assertEqual(r.returncode, 43, r.stdout)
            self.assertIn(self.used(d)[-1][2], ("124", "137")); self.assertLess(time.time() - t0, 10)
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d(d, extra=dict(KILL_AT="split3c")); self.assertEqual(r.returncode, 1); self.assertIn("killed externally", open(self.out(d, "launch.log")).read())
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d(d, extra=dict(READ_STDIN_AT="split3c")); self.assertEqual(r.returncode, 0); self.assertEqual(self.ran(d)[-1], "verdict_final")

    def test_memprobe_fail_and_train_oom_retry(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d(d, extra=dict(MEMPROBE_FAIL="1")); self.assertEqual(r.returncode, 1); self.assertNotIn("trainA2_1M", self.ran(d))
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d(d, extra=dict(TRAIN_OOM="trainK2_2M")); self.assertEqual(r.returncode, 0, r.stdout)
            self.assertEqual([l[2] for l in self.used(d) if l[0] == "trainK2_2M"], ["6", "0"])
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d(d, extra=dict(TRAIN_OOM="trainA2_4M", OOM_TWICE="1")); self.assertEqual(r.returncode, 1)
            self.assertEqual([l[2] for l in self.used(d) if l[0] == "trainA2_4M"], ["6", "6"])
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d(d, extra=dict(TRAIN_OOM="envcheck")); self.assertEqual(r.returncode, 1)          # exit 6 outside training = failure

    def test_inflight_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(self.out(d)); open(self.out(d, "chain1.inflight"), "w").write("trainK2_4M %d 2700\n" % (time.time() - 100))
            r = self.run_d(d); self.assertEqual(r.returncode, 0)
            u = self.used(d); self.assertEqual((u[0][0], u[0][2]), ("trainK2_4M", "RECOVERED")); self.assertTrue(99 <= int(u[0][1]) <= 110)

    def test_budget_fits_one_chain(self):
        st = list_steps(); req = sum(int(s[2]) for s in st if s[4] == "req"); tot = sum(int(s[2]) for s in st)
        self.assertEqual(req, C.P3C["budget"]["worst_case_required_s"]); self.assertEqual(tot, C.P3C["budget"]["with_optional_s"])
        self.assertLess(req * 1.0, 10800); self.assertLess(tot, 10800)


# ===================================================================================== synthetic trees with the REAL json structure
def _meta(arm, lam):
    return dict(arm=arm, lam=lam, seed_train=2, seed_lora_init=1, chunk=256, chunk128_resume=None, nominal="4M", step=1315, total_steps=1315,
                real_tokens=4003000, supervised_tokens=2900000, train_seconds=2200.0, lr_last=0.0, mean_wloss_last20=1.9, mean_wkl_last20=0.1,
                mean_nll_last20=1.9, mean_gnorm_last20=0.5, peak_gib=5.1)


def loops_at(k, offset=0):
    return range(offset, offset + k)


def write_tree(root, sc):
    """sc: base_loops, a1 (seed-1 A loops), k1, a2, k2 (int or (n, offset)), optional k2_rate, drop (files to remove). REAL structure."""
    ref, ref3b, out = (os.path.join(root, x) for x in ("ref", "ref3b", "out"))
    sp3 = json.load(open(D3SPLIT)); jw(sp3, ref, "split.json")
    sp3b = json.load(open(D3BSPLIT)); jw(sp3b, ref3b, "split.json")
    rng = lambda v: loops_at(*v) if isinstance(v, tuple) else loops_at(v)
    jw(_q5_file(sp3b["q5_d3b_idx"], rng(sc.get("a1", 13)), range(15), 1.1), ref3b, "eval", "A_4M", "q5_rp.json")
    jw(_q5_file(sp3b["q5_d3b_idx"], rng(sc.get("k1", 2)), range(3), 1.1), ref3b, "eval", "K10_4M", "q5_rp.json")
    jw(_nll_file(500, 0.4931, 1, 459 / 500), ref, "eval", "base", "q1.json"); jw(_nll_file(300, 0.33, 2), ref, "eval", "base", "alpaca.json")
    accs = (("belebele_th", .42), ("xcopa_th", .50), ("xnli_th", .32), ("belebele_en", .59), ("mmlu_1000", .44))
    for k, (nm, acc) in enumerate(accs):
        jw(_mc_file(nm, acc, 10 + k), ref, "eval", "base", nm + ".json")
    q5d = sorted(random.Random(9).sample(range(len(DT["te_I"])), N_Q5))
    jw(dict(q1_test_idx=sp3["q1_test_idx"], alpaca_idx=sp3["alpaca_idx"], q5_d3d_idx=q5d, q5_d3_idx=q5d, q5_key_note="x", previous_q5_idx=[],
            n_candidates=2543, q5_d3d_sha256="x"), out, "split.json")
    jw(_q5_file(q5d, range(sc["base_loops"]), range(4), 1.1), out, "eval", "base", "q5_rp.json")
    jw(dict(n=25, n_same=25, drift=False, positions=list(range(25)), _seconds=1.0, versions={}), out, "eval", "base", "envcheck.json")
    for arm, lam, key, rate in (("A2", 0.0, "a2", 0.414), ("K2", 1.0, "k2", sc.get("k2_rate", 0.431))):
        jw(_q5_file(q5d, rng(sc[key]), range(4), 1.1), out, "eval", f"{arm}_4M", "q5_rp.json")
        jw(_nll_file(500, rate, 1, 459 / 500), out, "eval", f"{arm}_4M", "q1.json"); jw(_nll_file(300, 0.305, 2), out, "eval", f"{arm}_4M", "alpaca.json")
        for k, (nm, acc) in enumerate(accs):
            jw(_mc_file(nm, acc, 10 + k), out, "eval", f"{arm}_4M", nm + ".json")
        jw(_kl_file(0.3 if lam == 0 else 0.1), out, "eval", f"{arm}_4M", "klbase.json")
        jw(_meta(arm, lam), out, "arms", arm, "ckpt_4M", "meta.json")
    for f in sc.get("drop", []):
        os.remove(os.path.join(out, f))
    return ref, ref3b, out


def run_verdict(ref, ref3b, out, real=False):
    rc = d3c_run.main(["--out", out, "--ref", ref, "--ref3b", ref3b, "--device", "cpu"] + ([] if real else ["--smoke"]) + ["verdict"])
    assert rc == 0
    return json.load(open(os.path.join(out, "verdict.json")))


@unittest.skipUnless(REAL, "needs the real D3/D3b splits")
class ScorerEndToEnd(unittest.TestCase):
    def test_structure_matches_real_d3b_seed1_files(self):
        r = json.load(open(os.path.join(B.DEFAULT_OUT, "eval", "K10_4M", "q5_rp.json"))); s = _q5_file(range(N_Q5), [], [], 1.1)
        self.assertEqual(set(r), set(s)); self.assertEqual(set(r["gens"][0]), set(s["gens"][0])); self.assertEqual(len(r["gens"]), N_Q5)
        m = json.load(open(os.path.join(B.DEFAULT_OUT, "arms", "K10", "ckpt_4M", "meta.json")))
        self.assertTrue(set(m) - {"mean_total_last20"} <= set(_meta("K2", 1.0)))                               # D3c meta = D3b meta + seeds

    def test_replicated(self):
        with tempfile.TemporaryDirectory() as d:
            v = run_verdict(*write_tree(d, dict(base_loops=0, a2=12, k2=2)))
            self.assertEqual(v["outcome"], "REPLICATED"); self.assertTrue(v["counts_as_replication"]); self.assertEqual(v["label_after"], "KL-FIXES-2SEED")
            self.assertEqual(v["status_K2_4M"], "PASS"); self.assertEqual(v["factor_seed2"]["zone"], "KL-BETTER")
            self.assertEqual((v["factor_seed1_recomputed"]["point"], v["factor_pooled"]["point"]), (11, 21)); self.assertGreater(v["factor_pooled"]["lo"], 0)
            self.assertEqual(v["status_A2_4M"], "FAIL"); self.assertIn("retained_q1_fraction", v); self.assertEqual(v["cells"]["K2_4M"]["meta"]["seed_lora_init"], 1)
            for p in ("P1", "P2", "P3", "P4", "P5", "P6"):
                self.assertIn(p, v["predictions_observed"])

    def test_weaker_not_replicated_inconclusive(self):
        with tempfile.TemporaryDirectory() as d:
            v = run_verdict(*write_tree(d, dict(base_loops=0, a2=12, k2=7)))
            self.assertEqual(v["status_K2_4M"], "FAIL"); self.assertEqual(v["factor_seed2"]["zone"], "KL-BETTER"); self.assertEqual(v["outcome"], "WEAKER")
            self.assertFalse(v["counts_as_replication"])
        with tempfile.TemporaryDirectory() as d:
            v = run_verdict(*write_tree(d, dict(base_loops=0, a2=6, k2=8))); self.assertEqual(v["outcome"], "NOT-REPLICATED")
        with tempfile.TemporaryDirectory() as d:   # weak seed 1 + weak seed 2 on disjoint prompts: pooled interval includes 0
            v = run_verdict(*write_tree(d, dict(base_loops=0, a1=5, k1=(4, 100), a2=5, k2=(4, 100))))
            self.assertEqual(v["status_K2_4M"], "PASS"); self.assertEqual(v["outcome"], "INCONCLUSIVE"); self.assertFalse(v["counts_as_replication"])
            self.assertIn("A2-ALSO-PASSES", v["flags"]); self.assertIn("K2-PASS-POINT", v["flags"])

    def test_invalid_incomplete_costly_and_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(run_verdict(*write_tree(d, dict(base_loops=21, a2=30, k2=22)))["outcome"], "INVALID-BASE")
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(run_verdict(*write_tree(d, dict(base_loops=0, a2=12, k2=2, drop=["eval/K2_4M/mmlu_1000.json"])))["outcome"], "INCOMPLETE")
        with tempfile.TemporaryDirectory() as d:
            v = run_verdict(*write_tree(d, dict(base_loops=0, a2=12, k2=2, k2_rate=0.47))); self.assertEqual(v["outcome"], "REPLICATED"); self.assertIn("COSTLY", v["flags"])
        with tempfile.TemporaryDirectory() as d:
            v = run_verdict(*write_tree(d, dict(base_loops=0, a2=12, k2=2)), real=True)
            self.assertFalse(v["reference_integrity"]["ok"]); self.assertEqual(len(v["reference_integrity"]["mismatched"]), 9); self.assertEqual(v["outcome"], "INCOMPLETE")


@unittest.skipUnless(os.environ.get("D3C_SMOKE_TEST") == "1" and REAL, "slow end-to-end tiny-model smoke (set D3C_SMOKE_TEST=1)")
class Smoke(unittest.TestCase):
    def test_every_command_tiny(self):
        import d3_run, d3b_run
        with tempfile.TemporaryDirectory() as d:
            ref, ref3b, out = (os.path.join(d, x) for x in ("ref", "ref3b", "out"))
            for a in (["split"], ["train", "--arm", "A", "--until", "4M"], ["eval", "--model", "base", "--part", "gates"], ["eval", "--model", "base", "--part", "q5rp"]):
                self.assertEqual(d3_run.main(["--out", ref, "--smoke"] + a), 0, a)
            b3 = ["--out", ref3b, "--ref", ref, "--smoke"]
            for a in (["split3b"], ["memprobe"], ["train", "--arm", "K10", "--until", "4M"], ["eval", "--model", "A", "--ckpt", "4M", "--part", "q5rp"],
                      ["eval", "--model", "K10", "--ckpt", "4M", "--part", "q5rp"]):
                self.assertEqual(d3b_run.main(b3 + a), 0, a)
            base = ["--out", out, "--ref", ref, "--ref3b", ref3b, "--smoke"]
            seq = [["split3c"], ["eval", "--model", "base", "--part", "envcheck"], ["eval", "--model", "base", "--part", "q5rp"], ["memprobe"]]
            for a in seq:
                self.assertEqual(d3c_run.main(base + a), 0, a)
            os.environ["D3C_FAKE_OOM_STEP"] = "3"
            try:
                self.assertEqual(d3c_run.main(base + ["train", "--arm", "A2", "--until", "4M"]), 6)
                self.assertEqual(d3c_run.main(base + ["train", "--arm", "A2", "--until", "4M"]), 0)
            finally:
                del os.environ["D3C_FAKE_OOM_STEP"]
            seq = [["train", "--arm", "K2", "--until", c] for c in ("1M", "2M", "4M")]
            seq += [["eval", "--model", m, "--ckpt", "4M", "--part", p] for m in ("A2", "K2") for p in ("q5rp", "gates", "klbase", "klgen", "q5greedy")]
            seq += [["eval", "--model", "base", "--part", "q5greedy"], ["verdict"]]
            for a in seq:
                self.assertEqual(d3c_run.main(base + a), 0, a)
            v = json.load(open(os.path.join(out, "verdict.json")))
            self.assertIn(v["outcome"], ("INVALID-BASE", "INCOMPLETE", "REPLICATED", "WEAKER", "NOT-REPLICATED", "INCONCLUSIVE"))
            ma = json.load(open(os.path.join(out, "arms", "A2", "ckpt_4M", "meta.json"))); mk = json.load(open(os.path.join(out, "arms", "K2", "ckpt_4M", "meta.json")))
            self.assertEqual((ma["lam"], ma["seed_lora_init"], ma["seed_train"], ma["chunk"], ma["mean_wkl_last20"]), (0.0, 1, 2, 128, 0.0))
            self.assertEqual(ma["chunk128_resume"]["oom_at_step"], 3); self.assertEqual((mk["lam"], mk["chunk"]), (1.0, 256)); self.assertGreaterEqual(mk["mean_wkl_last20"], 0.0)
            self.assertEqual(set(mk), set(_meta("K2", 1.0)))
            s_ = _q5_file(range(N_Q5), [], [], 1.1)
            for f in (("K2_4M", "q5_rp.json"), ("A2_4M", "q5_rp.json"), ("base", "q5_rp.json")):
                q = json.load(open(os.path.join(out, "eval", *f))); self.assertEqual(set(q), set(s_)); self.assertEqual(set(q["gens"][0]), set(s_["gens"][0]))
            for f, s in (("q1", _nll_file(5, .4, 0)), ("xcopa_th", _mc_file("xcopa_th", .5, 0)), ("klbase", _kl_file(.1))):
                self.assertEqual(set(json.load(open(os.path.join(out, "eval", "K2_4M", f + ".json")))), set(s), f)
            a2 = torch.load(os.path.join(out, "arms", "A2", "ckpt_4M", "adapter.pt")); a1 = torch.load(os.path.join(ref, "arms", "A", "ckpt_4M", "adapter.pt"))
            k = next(n for n in a2 if "lora_A" in n); self.assertFalse(torch.equal(a2[k], a1[k]))                        # different init/order


if __name__ == "__main__":
    unittest.main()
