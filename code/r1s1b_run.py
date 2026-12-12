"""LOCAL-FT R1 Step 1b runner: one bounded, resumable unit of work per call (queue_r1s1b.sh holds the locks).
Arms and reading: PREREG_R1S1_2026-11-16.md sec. 14 (frozen 9ba83ed); implementation choices: STEP1B_IMPL_2026-11-16.md sec. 16.
usage: python r1s1b_run.py [--out DIR] [--ref D3DIR] [--ref3b D3BDIR] [--ref3c D3CDIR] [--adapter-a P] [--adapter-a2 P] [--think-dir D]
                           [--device cuda|cpu] [--smoke] [--parse-only] CMD ...
  edit1b                     CPU: think_par / think_perp / think_x2 tensors (layers 15, 19) from the THINK rank-1 (u, sigma v) and u_A(l)
                             -> edits1b/*.safetensors + step1b_edits.json (sha256 written before any Step 1b generation)
  editcheck1b                GPU: bit-identity of the new overlays under A and of think / rand_think_s1 under A2; overlay+revert generation
                             identity; A-path (R1S1 A q5e greedy) and A2-path (D3c A2 rp) parity flags
  eval --arm ARM --part q5greedy   GPU: the frozen D3 eval path (unmerged LoRA) with the arm's overlay; ARM in ATpar ATperp ATx2 A2 A2T A2R
  verdict1b                  CPU: results/r1s1/verdict_step1b.json (reading SHARED-AXIS-CAUSAL, reported rows)
R1S1's Runner1 (r1s1_run, itself a subclass of the frozen d3b_run.Runner3b <- d3_run.Runner) is SUBCLASSED, not modified. Outputs go to
results/r1s1 (new files only: edits1b/, editcheck_1b.json, eval/<arm>_4M/ for the six new arms, verdict_step1b.json).
--smoke = tiny random model on CPU for plumbing tests only, NEVER a result.
Exit: 0 ok, 1 uncaught exception, 2 usage, 3 precondition (missing input, sha256 mismatch, bit-identity failure)."""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r1s1_run
import d3b_run

Pre = r1s1_run.Pre
ARMS = ["ATpar", "ATperp", "ATx2", "A2", "A2T", "A2R"]


def build_parser():
    ap = argparse.ArgumentParser(prog="r1s1b_run.py")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ref", default=None, help="D3 results dir (read-only; default results/d3)")
    ap.add_argument("--ref3b", default=None, help="D3b results dir (read-only; default results/d3b)")
    ap.add_argument("--ref3c", default=None, help="D3c results dir (read-only; default results/d3c)")
    ap.add_argument("--adapter-a", default=None); ap.add_argument("--adapter-a2", default=None)
    ap.add_argument("--think-dir", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--parse-only", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("edit1b")
    sub.add_parser("editcheck1b")
    s = sub.add_parser("eval"); s.add_argument("--arm", choices=ARMS, required=True); s.add_argument("--part", choices=["q5greedy"], required=True)
    sub.add_parser("verdict1b")
    return ap


def validate(a):
    if a.smoke and not (a.adapter_a and a.adapter_a2):
        return "--smoke needs --adapter-a and --adapter-a2 (tiny adapters)"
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
    R = Runner1b(a)
    return getattr(R, "cmd_" + a.cmd)()


class Runner1b(r1s1_run.Runner1):
    def __init__(self, a):
        import r1s1b_lib as SB
        a.adapter_k10 = None                     # Runner1 reads it; Step 1b never uses K10
        super().__init__(a)
        self.SB = SB
        self.ref3c = a.ref3c or os.path.join(SB.LINE, "results", "d3c")
        self.adp["A2"] = a.adapter_a2 or os.path.join(SB.LINE, SB.P1B["arms"]["a2_adapter"])

    # ---------------------------------------------------------------- helpers
    def e1b(self, *x):
        return self.p("edits1b", *x)

    def pin(self, rel):
        return self.SB.P1B["pinned_inputs_sha256"][rel]

    def check_pinned(self, path, rel):
        self.check_sha(path, self.pin(rel))         # real mode only (check_sha); smoke paths are tiny stand-ins

    def load_edit(self, name):
        if name in self.SB.NEW_EDITS:
            from safetensors.torch import load_file
            f = self.e1b(name + ".safetensors")
            if not os.path.exists(f):
                raise Pre("missing edit " + f)
            return {int(k): v for k, v in load_file(f).items()}
        return super().load_edit(name)

    def adapter_path(self):
        which = self.SB.ADAPTER_1B.get(self.a.model) if self.a.model else None
        return None if which is None else self.adp[which]

    def check_adapter(self, which):
        if which == "A2":
            self.check_sha(self.adp["A2"], self.SB.P1B["arms"]["a2_adapter_sha256"]); return
        super().check_adapter(which)

    def require_editcheck1b(self):
        ec = self.jmaybe(self.p("editcheck_1b.json"))
        if not (ec and ec.get("ok")):
            raise Pre("editcheck_1b.json missing or not ok: run editcheck1b first")
        return ec

    def base_model(self):
        """The inherited model build (memory cap 0.92, bf16 base, peft LoRA), WITHOUT Runner1's Step 1 overlay hook."""
        return super(r1s1_run.Runner1, self).new_model()

    def new_model(self):
        pm = self.base_model()
        arm = self.a.model if self.a.cmd == "eval" else None
        name = self.SB.EDIT_1B.get(arm) if arm else None
        if name:
            ec = self.require_editcheck1b()
            tensors = self.load_edit(name)
            info = self.S.Overlay(pm).apply(tensors, cast=not self.real)
            if not (info["edited_equal_stored"] and info["rest_unchanged"]):
                raise Pre("overlay bit-identity failed for " + name)
            if {str(k): v for k, v in info["sha_edited"].items()} != ec["edits"][name]["sha_edited"]:
                raise Pre("edit tensors differ from the ones editcheck1b verified: " + name)
            self.overlay_info = dict(edit=name, **info)
        return pm

    def cmd_eval(self):
        a = self.a
        if not os.path.exists(self.r("split.json")):
            raise Pre("missing results/r1s1/split.json (R1S1 chain 1)")
        self.check_pinned(self.r("split.json"), "results/r1s1/split.json")
        self.require_editcheck1b()                   # every Step 1b arm (A2 too: its adapter path is checked there) runs after editcheck1b
        self.check_adapter(self.SB.ADAPTER_1B[a.model])
        rc = d3b_run.Runner3b.cmd_eval(self)        # -> frozen d3_run.Runner.cmd_eval (q5greedy), split.json from out/, our adapter/overlay
        if rc == 0 and self.overlay_info:
            self.jdump(dict(self.overlay_info, part=a.part, time=time.strftime("%F %T")), self.p("eval", f"{a.model}_{a.ckpt}", f"overlay_{a.part}.json"))
        return rc

    # ---------------------------------------------------------------- edit1b (CPU)
    def cmd_edit1b(self):
        S, SB, np = self.S, self.SB, self.np
        from safetensors.torch import save_file
        if os.path.exists(self.e1b("step1b_edits.json")):
            print("edit1b already done"); return 0
        for f in ("think_rank1.npz", "lp_solutions.npz"):
            if not os.path.exists(self.e(f)):
                raise Pre("missing R1S1 edit file " + self.e(f))
            self.check_pinned(self.e(f), "results/r1s1/edits/" + f)
        T = self.base_think_tensors()
        ck = {str(l): S.tensor_sha(wt) for l, (_, wt) in T.items()}
        if self.real and S.P1S["reuse"]["think_tensor_sha256"] != ck:
            raise Pre("THINK tensors differ from the sha256 frozen in prereg_r1s1 reuse.think_tensor_sha256")
        Zt, Za = np.load(self.e("think_rank1.npz")), np.load(self.e("lp_solutions.npz"))
        tens = {n: {} for n in SB.NEW_EDITS}; info = dict(layers={}, source=dict(u_think_v="edits/think_rank1.npz", u_a="edits/lp_solutions.npz"))
        for l, (w0, wt) in T.items():
            if f"u{l}" not in Za.files:
                raise Pre(f"u_A({l}) not in lp_solutions.npz (layer skipped by the LP search)")
            ut, sv, ua = Zt[f"u{l}"].astype(np.float64), Zt[f"v{l}"].astype(np.float64), Za[f"u{l}"].astype(np.float64)
            rep = S.rank1_report(wt.double().numpy() - w0.double().numpy())            # recomputed: must agree with the stored vectors
            cos_u = float(S.unit(rep["u"]) @ S.unit(ut)); dv = float(np.abs(rep["sigma"] * rep["v"] - sv).max())
            if cos_u < 1 - 1e-6 or dv > 1e-6 * max(1.0, float(np.abs(sv).max())):
                raise Pre(f"THINK rank-1 recomputed at layer {l} differs from think_rank1.npz (cos {cos_u}, max |dv| {dv})")
            built, dec = SB.step1b_tensors(w0, ut, sv, ua)
            q1 = S.random_orthogonal(ut, S.EDITS["random"]["primary_seed"], l)          # ART's direction (report only, Fable should-fix 4)
            fro_t = float((wt.float() - w0.float()).norm())
            li = dict(c_uthink_ua=dec["c"], norm_par=dec["norm_par"], norm_perp=dec["norm_perp"], cos_perp_ua=dec["cos_perp_ua"],
                      recon_err=dec["recon_err"], cos_rand_s1_ua=float(q1 @ S.unit(ua)), think_delta_fro=fro_t, rank1_cos_check=cos_u, rank1_v_maxdiff=dv, sigma1=rep["sigma"], rank1_share=rep["share"])
            for n, w in built.items():
                tens[n][str(l)] = w.contiguous()
                ei = S.edit_info(w0, w); li[n] = dict(ei, fro_ratio_vs_think=ei["delta_fro"] / fro_t)
            r1 = S.edit_tensor(w0, ut, sv)                                             # rank-1 reconstruction of AT (report only)
            dpp = (built["think_par"].double() - w0.double()) + (built["think_perp"].double() - w0.double()) - (r1.double() - w0.double())
            li["rank1_recon_vs_checkpoint"] = dict(share_bitwise_equal=float((r1 == wt).float().mean()),
                                                   rel_fro_diff=float((r1.float() - wt.float()).norm() / max(fro_t, 1e-30)))
            li["par_plus_perp_vs_rank1_rel_fro"] = float(dpp.norm() / max(fro_t, 1e-30))
            x2e = (wt.double() - w0.double()) * 2 + w0.double()
            li["x2_vs_exact_2delta_rel_fro"] = float((built["think_x2"].double() - x2e).norm() / max(2 * fro_t, 1e-30))
            info["layers"][str(l)] = li
        os.makedirs(self.e1b(), exist_ok=True)
        for n in SB.NEW_EDITS:
            save_file(tens[n], self.e1b(n + ".safetensors"))
        info.update(sha256={n: {l: S.tensor_sha(t) for l, t in tens[n].items()} for n in SB.NEW_EDITS}, checkpoint_sha256=ck, time=time.strftime("%F %T"),
                    note="edit sha256 written here before any Step 1b q5e generation (chain order: edit1b -> editcheck1b -> evals)")
        self.jdump(info, self.e1b("step1b_edits.json"))
        self.log("edit1b done", {l: round(v["c_uthink_ua"], 4) for l, v in info["layers"].items()})
        return 0

    # ---------------------------------------------------------------- editcheck1b (GPU)
    def first_batch_q5e(self):
        """R1S1's first q5e greedy batch of A (same prompts and composition as d3_lib.generate's first batch)."""
        L, dt = self.L, self.data
        sp = self.jload(self.r("split.json")); ref = self.jload(self.p("eval", "A_4M", "q5_greedy.json"))
        self.check_pinned(self.p("eval", "A_4M", "q5_greedy.json"), "results/r1s1/eval/A_4M/q5_greedy.json")
        assert ref["prompts_idx"] == sp["q5_d3_idx"]
        enc = [L.prompt_ids(self.tok, str(dt["te_I"][i])) for i in sp["q5_d3_idx"]]
        first = sorted(range(len(enc)), key=lambda k: len(enc[k]))[: self.q5_bs]
        return [enc[k] for k in first], [ref["gens"][k]["ids"] for k in first], first

    def first_batch_d3c(self):
        """D3c's first rp batch of A2_4M on q5d (read-only, sha256-pinned)."""
        L, dt = self.L, self.data
        fs, fr = os.path.join(self.ref3c, "split.json"), os.path.join(self.ref3c, "eval", "A2_4M", "q5_rp.json")
        self.check_pinned(fs, "results/d3c/split.json"); self.check_pinned(fr, "results/d3c/eval/A2_4M/q5_rp.json")
        sp, ref = self.jload(fs), self.jload(fr)
        assert ref["prompts_idx"] == sp["q5_d3_idx"]
        enc = [L.prompt_ids(self.tok, str(dt["te_I"][i])) for i in sp["q5_d3_idx"]]
        first = sorted(range(len(enc)), key=lambda k: len(enc[k]))[: self.q5_bs]
        return [enc[k] for k in first], [ref["gens"][k]["ids"] for k in first], first

    def apply_revert(self, pm, name, sha0):
        S = self.S
        tens = self.load_edit(name); ov = S.Overlay(pm); info = ov.apply(tens, cast=not self.real); ov.revert()
        back = S.params_sha(pm) == sha0
        return dict(info, sha_edited={str(k): v for k, v in info["sha_edited"].items()}, revert_bitwise=back,
                    ok=bool(info["edited_equal_stored"] and info["rest_unchanged"] and back))

    def cmd_editcheck1b(self):
        S, SB = self.S, self.SB
        if os.path.exists(self.p("editcheck_1b.json")) and self.jload(self.p("editcheck_1b.json")).get("ok"):
            print("editcheck1b already done"); return 0
        ec1 = self.require_editcheck(); ed = self.jload(self.e1b("step1b_edits.json"))
        self.check_pinned(self.p("editcheck.json"), "results/r1s1/editcheck.json")
        res = dict(edits={}, step1_tensors_equal={}); ok = True; t0 = time.time()
        for name in ("think", "rand_think_s1"):           # (1) the Step 1 tensors used by A2T / A2R are the ones R1S1 editcheck verified
            self.check_pinned(self.e(name + ".safetensors"), f"results/r1s1/edits/{name}.safetensors")
            cast = (lambda t: t) if self.real else (lambda t: t.float())     # smoke: R1S1 editcheck hashed the fp32-cast overlay
            sh = {str(l): S.tensor_sha(cast(t)) for l, t in self.load_edit(name).items()}
            eq = sh == ec1["edits"][name]["sha_edited"]; res["step1_tensors_equal"][name] = eq; ok = ok and eq
        self.check_adapter("A")
        pm = self.base_model(); self.load_lora(pm, self.adp["A"]); core = pm.base_model.model
        sha0 = S.params_sha(pm)
        for name in SB.NEW_EDITS:                          # (2) new edits under A
            r = self.apply_revert(pm, name, sha0)
            r["equals_edit1b_sha"] = {str(l): S.tensor_sha(t) for l, t in self.load_edit(name).items()} == ed["sha256"][name]
            r["ok"] = bool(r["ok"] and r["equals_edit1b_sha"]); res["edits"][name] = dict(r, adapter="A"); ok = ok and r["ok"]
        enc, ref_ids, pos = self.first_batch_q5e()         # (4) overlay + revert generation identity under A; A-path parity (flag)
        cap = self.g["q5_cap"]; greedy = self.g["q5_decodings"]["greedy"]
        g1 = self.D3.generate(core, self.tok, enc, cap, greedy, len(enc), self.dev)
        ov = S.Overlay(pm); ov.apply(self.load_edit("think_par"), cast=not self.real)
        g2 = self.D3.generate(core, self.tok, enc, cap, greedy, len(enc), self.dev)
        ov.revert()
        g3 = self.D3.generate(core, self.tok, enc, cap, greedy, len(enc), self.dev)
        same_ref = [x["ids"] == y for x, y in zip(g1, ref_ids)]; same_rev = [x["ids"] == y["ids"] for x, y in zip(g1, g3)]
        res.update(params_sha_A=sha0, params_sha_A_after=S.params_sha(pm),
                   a_path_parity=dict(n=len(enc), n_same=int(sum(same_ref)), env_drift=not all(same_ref), positions=pos,
                                      reference="R1S1 eval/A_4M/q5_greedy.json first batch", rule="flag only (as R1S1 / D3b envcheck)"),
                   overlay_revert_generation=dict(n_same=int(sum(same_rev)), ok=all(same_rev), edit="think_par"),
                   par_changes_outputs=int(sum(x["ids"] != y["ids"] for x, y in zip(g1, g2))))
        ok = ok and all(same_rev) and res["params_sha_A_after"] == sha0
        self.check_adapter("A2"); self.load_lora(pm, self.adp["A2"])     # (3) Step 1 tensors under A2; A2-path parity (flag)
        sha2 = S.params_sha(pm); res["params_sha_A2"] = sha2; res["a2_differs_from_a"] = sha2 != sha0
        ok = ok and res["a2_differs_from_a"]
        for name in ("think", "rand_think_s1"):
            r = self.apply_revert(pm, name, sha2)
            r["ok"] = bool(r["ok"] and r["sha_edited"] == ec1["edits"][name]["sha_edited"]); res["edits"][name] = dict(r, adapter="A2"); ok = ok and r["ok"]
        enc2, ref2, pos2 = self.first_batch_d3c()
        g4 = self.D3.generate(core, self.tok, enc2, cap, self.g["q5_decodings"]["rp"], len(enc2), self.dev)
        same2 = [x["ids"] == y for x, y in zip(g4, ref2)]
        res["a2_path_parity"] = dict(n=len(enc2), n_same=int(sum(same2)), env_drift=not all(same2), positions=pos2,
                                     reference="D3c eval/A2_4M/q5_rp.json first batch (q5d, rp 1.1)", rule="flag only")
        res["params_sha_A2_after"] = S.params_sha(pm); ok = ok and res["params_sha_A2_after"] == sha2
        res.update(ok=bool(ok), seconds=time.time() - t0, time=time.strftime("%F %T"))
        self.jdump(res, self.p("editcheck_1b.json"))
        self.log("editcheck1b", "OK" if ok else "FAILED", "A parity", res["a_path_parity"]["n_same"], "/", len(enc), "A2 parity",
                 res["a2_path_parity"]["n_same"], "/", len(enc2), "par changes", res["par_changes_outputs"])
        if not ok:
            raise Pre("editcheck1b failed (see editcheck_1b.json)")
        return 0

    # ---------------------------------------------------------------- verdict (CPU)
    def cmd_verdict1b(self):
        out = self.SB.verdict(self)
        self.jdump(out, self.p("verdict_step1b.json"))
        print("R1S1b", out["reading"]["label"], out["reading"].get("flags"), "| arms", out["arms_present"])
        return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Pre as e:
        print("precondition:", e, file=sys.stderr); sys.exit(3)
