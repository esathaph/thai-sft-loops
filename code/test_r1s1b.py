"""Fast CPU tests for LOCAL-FT R1 Step 1b. Run: /home/user/flyproj/.venv/bin/python -m unittest test_r1s1b (from scripts/).
Covers: the json vs the frozen prereg sec. 14 block, budgets vs the driver table, the edit decomposition (exact split, orthogonality, sign
invariance, edit tensors built with r1s1_lib.edit_tensor and the ART v), the decomposition on the real R1S1 files (u_A, THINK rank-1, base
and THINK checkpoints, read-only), the reading rule, the end-to-end verdict on synthetic trees (SHARED-AXIS-CAUSAL / NOT-SHOWN /
INCOMPLETE, tampered sidecar, editcheck not ok, pinned inputs, ENV-DRIFT flags), CLI parse of every driver call path, precondition exit 3,
the lock script, and the driver (guards 2/6/4/5, resume, STOP 42, exception 1, precondition 3 -> 1, timeout 43, external kill 1, stdin
isolation, in-flight recovery). The tiny-model smoke of every Step 1b command runs only with R1S1B_SMOKE_TEST=1."""
import os, sys, json, glob, random, subprocess, tempfile, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["LOCALFT_CPU"] = "1"
import numpy as np
import d3_lib as D3
import r1s1_lib as S
import r1s1b_lib as SB
import r1s1b_run as RUN

LINE = S.LINE
DRIVER = os.path.join(HERE, "queue_r1s1b.sh")
PY = sys.executable
R1 = os.path.join(LINE, "results", "r1s1")
HUB = os.path.expanduser("~/.cache/huggingface/hub")


def steps():
    r = subprocess.run(["bash", DRIVER, "step1b"], env=dict(os.environ, R1S1B_LIST="1"), capture_output=True, text=True, timeout=30)
    return [l.split("|") for l in r.stdout.strip().splitlines()]


class Constants(unittest.TestCase):
    def test_json_matches_frozen_section14(self):
        P = json.load(open(os.path.join(LINE, "prereg_r1s1.json")))
        par = SB.P1B["parent"]
        self.assertEqual(par["step1b_block_verbatim"], {k: P["step1b"][k] for k in ("trigger", "arms", "reading", "budget")})
        self.assertEqual(S.P1S["status"][:6], "FROZEN")
        import d3_lock as K
        self.assertEqual(K.sha_file(os.path.join(LINE, "prereg_r1s1.json")), par["prereg_sha256"])
        self.assertEqual(K.sha_file(os.path.join(LINE, "PREREG_R1S1_2026-11-16.md")), par["prereg_text_sha256"])
        self.assertIn("**SHARED-AXIS-CAUSAL iff AT-par is ARM-BETTER vs AT-perp AND vs ART** (greedy loops,\npaired 95%)", open(os.path.join(LINE, "PREREG_R1S1_2026-11-16.md")).read())

    def test_arms_edits_contrasts(self):
        A = SB.P1B["arms"]
        self.assertEqual(A["list"], RUN.ARMS); self.assertEqual(set(A["adapter"]), set(A["list"])); self.assertEqual(set(A["edit"]), set(A["list"]))
        self.assertEqual(A["edit"]["A2T"], S.ARMS["edit"]["AT"]); self.assertEqual(A["edit"]["A2R"], S.ARMS["edit"]["ART"])
        self.assertEqual(A["edit"]["A2R"], f"rand_think_s{S.EDITS['random']['primary_seed']}")
        self.assertEqual(SB.P1B["edits"]["layers"], S.EDITS["think"]["layers"])
        self.assertEqual(sorted(n for n in A["edit"].values() if n and n.startswith("think_")), sorted(SB.NEW_EDITS))
        rc = {c["id"]: c for c in SB.P1B["reported_contrasts"]}
        self.assertEqual((rc["R1"]["ref"], rc["R1"]["arm"]), ("ATperp", "ATpar")); self.assertEqual((rc["R2"]["ref"], rc["R2"]["arm"]), ("ART", "ATpar"))
        self.assertEqual([c["id"] for c in SB.P1B["reported_contrasts"] if c["role"] == "reading"], ["R1", "R2"])
        self.assertEqual(SB.LEVEL, 0.95); self.assertEqual(D3.P3["bootstrap"]["q5_counts"], dict(B=10000, seed=0, unit=D3.P3["bootstrap"]["q5_counts"]["unit"]))
        for c in SB.P1B["reported_contrasts"]:
            self.assertTrue({c["ref"], c["arm"]} <= set(A["list"]) | set(A["reused_from_step1"]), c)

    def test_budget_matches_driver(self):
        Bd = SB.P1B["budget"]; st = steps()
        self.assertEqual([s[0] for s in st], ["tests_step1b", "edit1b", "editcheck1b"] + [f"{a}_q5greedy" for a in RUN.ARMS] + ["verdict1b"])
        key = lambda n: "tests" if n.startswith("tests") else ("q5_adapter_n400" if n.endswith("_q5greedy") else n)
        for name, est, to, _ in st:
            self.assertEqual(int(est), Bd["estimates_s"][key(name)], name); self.assertEqual(int(to), Bd["timeouts_s"][key(name)], name)
            self.assertLessEqual(int(to), 2700)                                     # no held step > 45 min
        self.assertEqual(sum(int(s[1]) for s in st), Bd["step1b_required_s"]); self.assertLess(Bd["step1b_required_s"] * 1.2, Bd["cap_s"] + 2000)
        self.assertLessEqual(Bd["step1b_required_s"], 10800)
        self.assertEqual(Bd["estimates_s"]["q5_adapter_n400"], 1100)               # prereg sec. 14: about 6 arms x 1,100 s

    def test_pins_cover_every_reused_input(self):
        pins = SB.P1B["pinned_inputs_sha256"]
        for arm in ("base", "A_4M", "AT_4M", "ART_4M"):
            self.assertIn(f"results/r1s1/eval/{arm}/q5_greedy.json", pins)
        for f in ("split.json", "editcheck.json", "edits/think.safetensors", "edits/rand_think_s1.safetensors", "edits/think_rank1.npz", "edits/lp_solutions.npz"):
            self.assertIn("results/r1s1/" + f, pins)
        self.assertEqual(pins[SB.P1B["arms"]["a2_adapter"]], SB.P1B["arms"]["a2_adapter_sha256"])
        import d3_lock as K
        for rel, h in pins.items():                                                  # the real files on disk still match (read-only)
            f = os.path.join(LINE, rel)
            if os.path.exists(f):
                self.assertEqual(K.sha_file(f), h, rel)


class Decomposition(unittest.TestCase):
    def test_exact_split_orthogonal_sign_invariant(self):
        rng = np.random.default_rng(0)
        ut, ua = rng.standard_normal(64), rng.standard_normal(64)
        d = SB.decompose(ut, ua); u = S.unit(ut)
        self.assertLess(np.abs(d["par"] + d["perp"] - u).max(), 1e-12)
        self.assertLess(abs(d["perp"] @ S.unit(ua)), 1e-12)
        self.assertAlmostEqual(abs(S.unit(d["par"]) @ S.unit(ua)), 1.0, places=12)
        self.assertAlmostEqual(d["norm_par"] ** 2 + d["norm_perp"] ** 2, 1.0, places=12); self.assertAlmostEqual(d["norm_par"], abs(d["c"]), places=12)
        d2 = SB.decompose(ut, -ua)
        self.assertLess(np.abs(d2["par"] - d["par"]).max(), 1e-12); self.assertAlmostEqual(d2["c"], -d["c"])
        d3 = SB.decompose(3 * ut, 0.1 * ua); self.assertLess(np.abs(d3["perp"] - d["perp"]).max(), 1e-12)   # unit-normalised inputs

    def test_tensors_use_edit_tensor_and_art_v(self):
        import torch
        rng = np.random.default_rng(1)
        W0 = torch.tensor(rng.standard_normal((32, 48)) * 0.05, dtype=torch.float32).to(torch.bfloat16)
        ut, ua = S.unit(rng.standard_normal(32)), S.unit(rng.standard_normal(32))
        sv = np.zeros(48); sv[[3, 7, 11]] = [0.9, -0.4, 0.3]
        T, d = SB.step1b_tensors(W0, ut, sv, ua)
        self.assertTrue(torch.equal(T["think_par"], S.edit_tensor(W0, d["c"] * S.unit(ua), sv)))
        self.assertTrue(torch.equal(T["think_perp"], S.edit_tensor(W0, S.unit(ut) - d["c"] * S.unit(ua), sv)))
        self.assertTrue(torch.equal(T["think_x2"], S.edit_tensor(W0, S.unit(ut), 2 * sv)))
        for n, w in T.items():
            self.assertEqual(w.dtype, torch.bfloat16); ch = (w != W0).any(0)
            self.assertTrue(set(np.flatnonzero(ch.numpy())) <= {3, 7, 11}, n)            # same columns as v (ART's support)
        dpar = T["think_par"].double() - W0.double(); dperp = T["think_perp"].double() - W0.double()
        full = S.edit_tensor(W0, ut, sv).double() - W0.double()
        self.assertLess(float((dpar + dperp - full).norm() / full.norm()), 0.02)      # sums to the rank-1 delta up to bf16 rounding
        dx2 = T["think_x2"].double() - W0.double(); self.assertLess(float((dx2 - 2 * full).norm() / (2 * full.norm())), 0.02)

    def test_real_files_decomposition(self):
        """Read-only check on the real R1S1 files and checkpoints: c(l) equals the R1S1 reader/overlap cos, tensors are well-formed."""
        fz, fa, fl = (os.path.join(R1, "edits", f) for f in ("think_rank1.npz", "lp_solutions.npz", "lp_layers.json"))
        bd = glob.glob(os.path.join(HUB, "models--Qwen--Qwen3.5-0.8B/snapshots/*/model.safetensors*.safetensors"))
        if not (os.path.exists(fz) and os.path.exists(fa) and bd):
            self.skipTest("R1S1 files or base checkpoint not on disk")
        from safetensors import safe_open
        Zt, Za, lp = np.load(fz), np.load(fa), json.load(open(fl))
        fb = safe_open(bd[0], "pt")
        for l in (15, 19):
            d = SB.decompose(Zt[f"u{l}"], Za[f"u{l}"])
            self.assertAlmostEqual(d["c"], lp["think_overlap"][str(l)], places=5); self.assertAlmostEqual(d["c"], lp["think_reader"][str(l)]["cos_u_think_u_a"], places=5)
            W0 = fb.get_tensor(f"model.language_model.layers.{l}.mlp.down_proj.weight")
            T, _ = SB.step1b_tensors(W0, Zt[f"u{l}"], Zt[f"v{l}"], Za[f"u{l}"])
            fro_t = float(np.linalg.norm(Zt[f"v{l}"]))
            for n, w in T.items():
                ei = S.edit_info(W0, w); self.assertEqual(ei["changed_columns"], 64, (l, n))
                exp = dict(think_par=abs(d["c"]), think_perp=np.sqrt(1 - d["c"] ** 2), think_x2=2.0)[n]
                self.assertAlmostEqual(ei["delta_fro"] / fro_t, exp, delta=0.02 * exp)


class Reading(unittest.TestCase):
    def test_rule(self):
        z = lambda zone: dict(zone=zone)
        self.assertEqual(SB.reading(True, z("ARM-BETTER"), z("ARM-BETTER"))["label"], "SHARED-AXIS-CAUSAL")
        for a, b in (("ARM-BETTER", "INCONCLUSIVE"), ("INCONCLUSIVE", "ARM-BETTER"), ("REF-BETTER", "ARM-BETTER"), ("INCONCLUSIVE", "INCONCLUSIVE")):
            r = SB.reading(True, z(a), z(b)); self.assertEqual(r["label"], "SHARED-AXIS-NOT-SHOWN"); self.assertFalse(r["shared_axis_causal"])
        self.assertEqual(SB.reading(False, z("ARM-BETTER"), z("ARM-BETTER"))["label"], "INCOMPLETE")
        self.assertEqual(SB.reading(True, None, z("ARM-BETTER"))["label"], "INCOMPLETE")
        self.assertIn("one random seed", SB.wording("SHARED-AXIS-CAUSAL")); self.assertIn("not evidence", SB.wording("SHARED-AXIS-NOT-SHOWN"))


# ---------------------------------------------------------------------- end-to-end verdict on synthetic trees (real JSON structure)
def gen(loop, hit, n_new, seed, period=12):
    rng = random.Random(seed)
    if loop:
        ids = [rng.randrange(100000, 200000) for _ in range(30)]; cyc = [rng.randrange(1000, 2000) for _ in range(period)]
        while len(ids) < n_new:
            ids += cyc
        ids = ids[:n_new]
    else:
        ids = [rng.randrange(200000, 240000) for _ in range(n_new)]
    return dict(ids=ids, text="x", hit_limit=bool(hit), n_new=len(ids), cap=1024, thai_ratio=0.9, loop=bool(loop), tail_repeat=bool(loop))


class FakeR:
    def __init__(self, out, real=False):
        self.out, self.real = out, real

    def p(self, *x): return os.path.join(self.out, *x)
    def e1b(self, *x): return os.path.join(self.out, "edits1b", *x)

    def jmaybe(self, f):
        if not os.path.exists(f):
            return None
        with open(f) as h:
            return json.load(h)


def write_tree(d, loops, n=400, tamper=None, ec_ok=True, drift=False, drop=(), randomize=None):
    """loops: {arm: number of looping prompts}; the first k prompts loop (or a random subset if randomize = seed)."""
    jd = lambda o, *p: (os.makedirs(os.path.dirname(os.path.join(d, *p)), exist_ok=True), json.dump(o, open(os.path.join(d, *p), "w")))
    s1 = {nm: dict(sha_edited={"15": "a" + nm, "19": "b" + nm}) for nm in ("think", "rand_think_s1", "rand_think_s2")}
    jd(dict(ok=True, edits=s1), "editcheck.json")
    e1b = {nm: dict(sha_edited={"15": "p" + nm, "19": "q" + nm}, ok=True) for nm in SB.NEW_EDITS}
    e1b.update({nm: dict(s1[nm], ok=True) for nm in ("think", "rand_think_s1")})
    jd(dict(ok=ec_ok, edits=e1b, step1_tensors_equal=dict(think=True, rand_think_s1=True), a_path_parity=dict(n=25, n_same=24 if drift else 25, env_drift=drift),
            a2_path_parity=dict(n=25, n_same=25, env_drift=False), overlay_revert_generation=dict(ok=True)), "editcheck_1b.json")
    jd(dict(layers={}, time="t"), "edits1b", "step1b_edits.json")
    idx = list(range(1000, 1000 + n))
    for arm, k in loops.items():
        if arm in drop:
            continue
        sel = set(random.Random(randomize + len(arm)).sample(range(n), k)) if randomize is not None else set(range(k))
        gg = [gen(i in sel, i in sel, 1024 if i in sel else 200, i * 7 + len(arm)) for i in range(n)]
        tag = "base" if arm == "base" else f"{arm}_4M"
        jd(dict(max_new=1024, rep_penalty=1.0, prompts_idx=idx, gens=gg, summary=D3.summarize(gg)), "eval", tag, "q5_greedy.json")
        nm = SB.EDIT_1B.get(arm) if arm in SB.ADAPTER_1B else S.ARMS["edit"].get(arm)
        if nm:
            src = e1b if arm in SB.ADAPTER_1B else s1
            sha = src[nm]["sha_edited"] if tamper != arm else {"15": "x", "19": "y"}
            jd(dict(edit=nm, sha_edited=sha), "eval", tag, "overlay_q5greedy.json")


class VerdictEndToEnd(unittest.TestCase):
    LOOPS = dict(base=24, A=240, AT=167, ART=234, ATpar=150, ATperp=230, ATx2=120, A2=230, A2T=160, A2R=228)

    def run_v(self, real=False, **kw):
        with tempfile.TemporaryDirectory() as d:
            write_tree(d, kw.pop("loops", self.LOOPS), **kw)
            return SB.verdict(FakeR(d, real))

    def test_shared_axis_causal(self):
        v = self.run_v()
        self.assertEqual(v["reading"]["label"], "SHARED-AXIS-CAUSAL"); self.assertTrue(v["reading"]["shared_axis_causal"])
        self.assertTrue(v["reference_integrity"]["ok"]); self.assertTrue(v["complete_all_arms"])
        c = v["contrasts"]["loop"]
        self.assertEqual((c["R1"]["point"], c["R1"]["level"], c["R1"]["zone"]), (80, 0.95, "ARM-BETTER")); self.assertEqual(c["R2"]["point"], 84)
        self.assertEqual(c["D2"]["point"], 47); self.assertEqual(c["E2"]["zone"], "ARM-BETTER"); self.assertEqual(c["E1"]["zone"], "REF-BETTER")
        self.assertTrue(c["B4"]["two_sided"]); self.assertFalse(c["R1"]["two_sided"])
        self.assertIn("hit_limit", v["contrasts"]); self.assertIn("not_clean", v["contrasts"])
        self.assertAlmostEqual(v["fraction_removed"]["ATpar"]["point"], 90 / 216); self.assertAlmostEqual(v["fraction_removed"]["A2T_of_A2_excess"]["point"], 70 / 206)
        self.assertIn("ATperp_minus_ATpar", v["onset_persistence"]); self.assertIn("ATpar", v["p5"]); self.assertIn("collateral_on_ref_nonloop", v["degenerate_rows"]["ATpar"])
        self.assertEqual(v["atpar_vs_random_seeds"]["n_seeds"], 1); self.assertEqual(v["reading"]["flags"], [])
        gr = v["reading"]["guard_rows"]; self.assertEqual(gr["R1_not_clean"], "ARM-BETTER"); self.assertEqual(gr["R2_hit_limit"], "ARM-BETTER")
        self.assertEqual(gr["share_short_ATpar"], 0.0); self.assertFalse(gr["r2_cross_environment"])
        json.dumps(v)

    def test_not_shown_and_incomplete(self):
        v = self.run_v(loops=dict(self.LOOPS, ATpar=200, ATperp=195), randomize=3)
        self.assertEqual(v["reading"]["label"], "SHARED-AXIS-NOT-SHOWN"); self.assertNotEqual(v["reading"]["vs_ATperp"], "ARM-BETTER")
        v = self.run_v(loops=dict(self.LOOPS, ATperp=100))                          # perp better than par
        self.assertEqual(v["reading"]["label"], "SHARED-AXIS-NOT-SHOWN"); self.assertEqual(v["reading"]["vs_ATperp"], "REF-BETTER")
        v = self.run_v(drop=("ATperp",)); self.assertEqual(v["reading"]["label"], "INCOMPLETE")
        v = self.run_v(drop=("A2", "A2T", "A2R", "ATx2")); self.assertEqual(v["reading"]["label"], "SHARED-AXIS-CAUSAL"); self.assertFalse(v["complete_all_arms"])
        v = self.run_v(tamper="ATpar"); self.assertEqual(v["reading"]["label"], "INCOMPLETE"); self.assertFalse(v["reference_integrity"]["ok"])
        v = self.run_v(tamper="ART"); self.assertEqual(v["reading"]["label"], "INCOMPLETE")
        v = self.run_v(tamper="ATx2"); self.assertEqual(v["reading"]["label"], "SHARED-AXIS-CAUSAL")      # report-only arm: listed, no INCOMPLETE
        self.assertTrue(v["reference_integrity"]["ok"]); self.assertEqual(len(v["reference_integrity"]["report_only_problems"]), 1); self.assertFalse(v["complete_all_arms"])
        v = self.run_v(ec_ok=False); self.assertEqual(v["reading"]["label"], "INCOMPLETE")
        v = self.run_v(drift=True); self.assertEqual(v["reading"]["flags"], ["ENV-DRIFT-A"]); self.assertEqual(v["reading"]["label"], "SHARED-AXIS-CAUSAL")
        self.assertTrue(v["reading"]["guard_rows"]["r2_cross_environment"]); self.assertIn("cross-environment", v["reading"]["wording"])
        v = self.run_v(real=True)                                                    # synthetic tree != pinned real inputs -> INCOMPLETE
        self.assertEqual(v["reading"]["label"], "INCOMPLETE"); self.assertTrue(any("pinned input" in p for p in v["reference_integrity"]["problems"]))


class Cli(unittest.TestCase):
    def test_every_driver_call_path_parses(self):
        for name, _, _, args in steps():
            if args == "TESTS":
                continue
            self.assertEqual(RUN.main(["--parse-only"] + args.split()), 0, name)

    def test_invalid_command_lines(self):
        for bad in (["eval", "--arm", "AT", "--part", "q5greedy"], ["eval", "--arm", "ATpar", "--part", "gates"], ["eval", "--arm", "A2"], ["verdict"]):
            with self.assertRaises(SystemExit):
                RUN.build_parser().parse_args(bad)
        self.assertEqual(RUN.main(["--smoke", "--adapter-a", "x", "edit1b"]), 2)

    def test_precondition_exit_3(self):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([PY, os.path.join(HERE, "r1s1b_run.py"), "--device", "cpu", "--out", d, "eval", "--arm", "ATpar", "--part", "q5greedy"],
                               capture_output=True, text=True, timeout=300, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
            self.assertEqual(r.returncode, 3, r.stderr[-800:]); self.assertIn("split.json", r.stderr)
            r = subprocess.run([PY, os.path.join(HERE, "r1s1b_run.py"), "--device", "cpu", "--out", d, "editcheck1b"],
                               capture_output=True, text=True, timeout=300, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
            self.assertEqual(r.returncode, 3, r.stderr[-800:])

    def test_lockcheck_state(self):
        J = json.load(open(os.path.join(LINE, "prereg_r1s1b_code.json")))
        r = subprocess.run([PY, "-I", os.path.join(HERE, "r1s1b_lock.py"), "check"], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0 if J["status"].startswith("FROZEN") else 1, r.stdout)
        import r1s1b_lock as KB
        self.assertEqual(set(KB.CODE_FILES) - set(J["code_sha256"]) if J["status"].startswith("FROZEN") else set(), set())
        J2 = dict(J, status="FROZEN x", reading=dict(J["reading"], rule="changed")); self.assertIn("locked blocks changed since the freeze", KB.lockcheck(J2))


class Driver(unittest.TestCase):
    STUB = r'''name=$1; out=$2
[ "$name" = "${FAIL_AT:-none}" ] && exit ${FAIL_RC:-1}
[ "$name" = "${SLEEP_AT:-none}" ] && sleep 5
[ "$name" = "${KILL_AT:-none}" ] && kill -9 $$
[ "$name" = "${READ_STDIN_AT:-none}" ] && cat > /dev/null
echo "$name" >> $out/ran.txt
exit 0
'''

    def run_d(self, d, cap=10800, extra=None, dry=True, ready=True):
        stub = os.path.join(d, "stub.sh"); open(stub, "w").write(self.STUB)
        out = os.path.join(d, "out"); os.makedirs(out, exist_ok=True)
        if ready and not os.path.exists(os.path.join(out, "chain1.done")):
            open(os.path.join(out, "chain1.done"), "w"); json.dump(dict(step1b_triggered=True), open(os.path.join(out, "verdict.json"), "w"), indent=1)
        env = dict(os.environ, R1S1B_OUT=out, R1S1B_CAP=str(cap), R1S1B_DRY_CMD=stub, R1S1B_LOCKS=os.path.join(d, "locks"),
                   R1S1B_PREREG=os.path.join(d, "prereg.json"), R1S1B_PY="/bin/false")
        os.makedirs(env["R1S1B_LOCKS"], exist_ok=True)
        if not os.path.exists(env["R1S1B_PREREG"]):
            json.dump(dict(status="DRAFT"), open(env["R1S1B_PREREG"], "w"))
        if dry:
            env["R1S1B_DRY"] = "1"
        env.update(extra or {})
        return subprocess.run(["bash", DRIVER, "step1b"], env=env, capture_output=True, text=True, timeout=120)

    def out(self, d, *p):
        return os.path.join(d, "out", *p)

    def ran(self, d):
        f = self.out(d, "ran.txt")
        return open(f).read().split() if os.path.exists(f) else []

    def used(self, d):
        return [l.split() for l in open(self.out(d, "step1b_used.log")).read().splitlines()]

    def test_lock_strings_and_syntax(self):
        t = open(DRIVER).read()
        self.assertIn("flock $LOCKS/gpu.lock flock $LOCKS/cpu.lock timeout --signal=KILL", t)
        self.assertIn("-m unittest test_r1s1b test_r1s1 test_d3c test_d3b test_d3 test_ft", t); self.assertIn("r1s1b_lock.py check", t)
        self.assertIn('"step1b_triggered": true', t); self.assertIn("APPROVED_$CHAIN", t)
        for w in ("pkill", "killall", "pgrep"):
            self.assertNotIn(w, t)
        self.assertEqual(subprocess.run(["bash", "-n", DRIVER]).returncode, 0)
        self.assertEqual(subprocess.run(["bash", DRIVER, "chain1"], capture_output=True).returncode, 2)
        real = json.load(open(os.path.join(R1, "verdict.json"))) if os.path.exists(os.path.join(R1, "verdict.json")) else None
        if real is not None:                                                          # the grep matches the real verdict's json.dump format
            self.assertTrue(real["step1b_triggered"]); self.assertIn('"step1b_triggered": true', open(os.path.join(R1, "verdict.json")).read())

    def test_guards(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.run_d(d, ready=False).returncode, 2)                       # chain1.done missing
            open(self.out(d, "chain1.done"), "w")
            self.assertEqual(self.run_d(d, ready=False).returncode, 6)                       # no verdict.json
            json.dump(dict(step1b_triggered=False), open(self.out(d, "verdict.json"), "w"), indent=1)
            self.assertEqual(self.run_d(d, ready=False).returncode, 6)
            json.dump(dict(step1b_triggered=True), open(self.out(d, "verdict.json"), "w"), indent=1)
            r = self.run_d(d, dry=False); self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
            open(self.out(d, "APPROVED_step1b"), "w")
            r = self.run_d(d, dry=False); self.assertEqual(r.returncode, 5); self.assertIn("not FROZEN", r.stdout)
            json.dump(dict(status="FROZEN test"), open(os.path.join(d, "prereg.json"), "w"))
            r = self.run_d(d, dry=False, extra=dict(R1S1B_PY=PY)); self.assertEqual(r.returncode, 5); self.assertIn("lockcheck failed", r.stdout)
            self.assertEqual(self.ran(d), [])

    def test_ok_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d(d); self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            names = [s[0] for s in steps()]
            self.assertEqual(self.ran(d), names); self.assertTrue(os.path.exists(self.out(d, "step1b.done")))
            r = self.run_d(d); self.assertEqual(r.returncode, 0); self.assertEqual(self.ran(d), names)
            self.assertTrue(all(len(l) == 3 for l in self.used(d)))

    def test_stop_42(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_d(d, cap=1000); self.assertEqual(r.returncode, 42, r.stdout); self.assertIn("STOP cap before ATpar_q5greedy", r.stdout)
            self.assertEqual(self.ran(d), ["tests_step1b", "edit1b", "editcheck1b"])
        with tempfile.TemporaryDirectory() as d:                                       # cumulative counter: 10,800 - 9,500 = 1,300 < 1.2 x 1,100
            os.makedirs(self.out(d), exist_ok=True); open(self.out(d, "step1b_used.log"), "w").write("pre 9500 0\n")
            r = self.run_d(d); self.assertEqual(r.returncode, 42, r.stdout); self.assertIn("STOP cap before ATpar_q5greedy", r.stdout)

    def test_exception_1_precondition_3_timeout_43_kill_1_stdin(self):
        for extra, rc in ((dict(FAIL_AT="ATpar_q5greedy"), 1), (dict(FAIL_AT="editcheck1b", FAIL_RC="3"), 1),
                          (dict(SLEEP_AT="edit1b", R1S1B_DRY_TIMEOUT="2"), 43), (dict(KILL_AT="edit1b"), 1), (dict(READ_STDIN_AT="edit1b"), 0)):
            with tempfile.TemporaryDirectory() as d:
                r = self.run_d(d, extra=extra); self.assertEqual(r.returncode, rc, (extra, r.stdout))
                self.assertTrue(any(l[0] == next(v for k, v in extra.items() if k.endswith("_AT")) for l in self.used(d)), extra)
                if rc == 43:
                    self.assertIn("KILLED by hard timeout", open(self.out(d, "launch.log")).read())

    def test_inflight_recovery(self):
        import time
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(self.out(d), exist_ok=True)
            open(self.out(d, "step1b.inflight"), "w").write(f"A2_q5greedy {int(time.time()) - 100} 2400\n")
            self.run_d(d)
            rec = [l for l in self.used(d) if l[-1] == "RECOVERED"]
            self.assertEqual(rec[0][0], "A2_q5greedy"); self.assertTrue(95 <= int(rec[0][1]) <= 130)


@unittest.skipUnless(os.environ.get("R1S1B_SMOKE_TEST") == "1", "tiny-model smoke of every Step 1b command (CPU, slow): set R1S1B_SMOKE_TEST=1")
class Smoke(unittest.TestCase):
    def test_every_command_tiny(self):
        import torch
        import r1s1_run as RUN1
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "out")
            a = RUN1.build_parser().parse_args(["--smoke", "--adapter-a", "x", "--adapter-k10", "y", "--out", out, "split"])
            pm = RUN1.Runner1(a).new_model()
            for nm, seed in (("A", 1), ("K10", 2), ("A2", 3)):
                g = torch.Generator().manual_seed(seed); sd = {}
                for n, q in pm.named_parameters():
                    if q.requires_grad:
                        sd[n] = (torch.randn(q.shape, generator=g) * (0.05 if "lora_B" in n else 0.2)).float()
                torch.save(sd, os.path.join(d, nm + ".pt"))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            b1 = ["--smoke", "--adapter-a", os.path.join(d, "A.pt"), "--adapter-k10", os.path.join(d, "K10.pt"), "--out", out]
            for c in [["split"], ["editthink"], ["lpfit"], ["editcheck"]] + [["eval", "--arm", x, "--part", "q5greedy"] for x in ("base", "A", "AT", "ART")]:
                r = subprocess.run([PY, os.path.join(HERE, "r1s1_run.py")] + b1 + c, capture_output=True, text=True, timeout=900, env=env)
                self.assertEqual(r.returncode, 0, (c, r.stdout[-1500:], r.stderr[-3000:]))
            fz = os.path.join(out, "edits", "lp_solutions.npz"); Za = dict(np.load(fz))
            for l in (1, 3):                                   # smoke THINK layers 15->1, 19->3; the tiny random LP may skip one: stand-in u
                if f"u{l}" not in Za:
                    Za[f"u{l}"] = S.unit(np.random.default_rng(l).standard_normal(64)).astype(np.float32)
            np.savez(fz, **Za)
            b2 = ["--smoke", "--adapter-a", os.path.join(d, "A.pt"), "--adapter-a2", os.path.join(d, "A2.pt"), "--out", out]
            cmds = [["edit1b"], ["editcheck1b"]] + [["eval", "--arm", x, "--part", "q5greedy"] for x in RUN.ARMS] + [["verdict1b"]]
            for c in cmds:
                r = subprocess.run([PY, os.path.join(HERE, "r1s1b_run.py")] + b2 + c, capture_output=True, text=True, timeout=900, env=env)
                self.assertEqual(r.returncode, 0, (c, r.stdout[-1500:], r.stderr[-3000:]))
            ed = json.load(open(os.path.join(out, "edits1b", "step1b_edits.json")))
            for l, li in ed["layers"].items():
                self.assertLess(li["recon_err"], 1e-12); self.assertLess(abs(li["cos_perp_ua"]), 1e-9); self.assertIn("cos_rand_s1_ua", li); self.assertGreater(li["rank1_cos_check"], 1 - 1e-6)
            ec = json.load(open(os.path.join(out, "editcheck_1b.json"))); self.assertTrue(ec["ok"], ec)
            self.assertTrue(all(e["ok"] for e in ec["edits"].values())); self.assertTrue(ec["a2_differs_from_a"])
            self.assertEqual(set(ec["edits"]), set(SB.NEW_EDITS) | {"think", "rand_think_s1"})
            for arm in ("ATpar", "ATperp", "ATx2", "A2T", "A2R"):
                ov = json.load(open(os.path.join(out, "eval", f"{arm}_4M", "overlay_q5greedy.json")))
                self.assertEqual({str(k): v for k, v in ov["sha_edited"].items()}, ec["edits"][SB.EDIT_1B[arm]]["sha_edited"])
            self.assertFalse(os.path.exists(os.path.join(out, "eval", "A2_4M", "overlay_q5greedy.json")))
            v = json.load(open(os.path.join(out, "verdict_step1b.json")))
            self.assertTrue(v["reference_integrity"]["ok"], v["reference_integrity"]); self.assertTrue(v["complete_all_arms"])
            self.assertIn(v["reading"]["label"], ("SHARED-AXIS-CAUSAL", "SHARED-AXIS-NOT-SHOWN")); self.assertIn("R1", v["contrasts"]["loop"])
            q = json.load(open(os.path.join(out, "eval", "A2T_4M", "q5_greedy.json"))); self.assertEqual(set(q["gens"][0]), set(gen(True, True, 50, 0)))


if __name__ == "__main__":
    unittest.main()
