"""LOCAL-FT R1 Step 1b: shared logic (no GPU work). The arms and the reading rule are PREREG_R1S1_2026-11-16.md sec. 14 (frozen 9ba83ed);
implementation choices are STEP1B_IMPL_2026-11-16.md sec. 16; constants come from ../prereg_r1s1b_code.json (env R1S1B_PREREG overrides).
Edit decomposition (THINK write direction split along u_A), the reading, and the verdict (a pure function of the files on disk).
The frozen R1S1 library (r1s1_lib) is IMPORTED for edits, contrasts, fractions, onset/persistence, P5; never modified."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r1s1_lib as S

LINE = S.LINE
P1B = json.load(open(os.environ.get("R1S1B_PREREG", os.path.join(LINE, "prereg_r1s1b_code.json"))))
ARMS_1B = P1B["arms"]["list"]
ADAPTER_1B = P1B["arms"]["adapter"]
EDIT_1B = P1B["arms"]["edit"]
NEW_EDITS = ["think_par", "think_perp", "think_x2"]
REQ_READING = ["base", "A", "ART", "ATpar", "ATperp"]      # files the reading needs (AT, ATx2, A2 arms are reported rows)
LEVEL = 0.95


# ------------------------------------------------------------------ edit decomposition
def decompose(u_think, u_a):
    """THINK write direction u_T (unit) split along u_A: par = (u_T . u_A) u_A, perp = u_T - par (exact, fp64). Sign of u_A is irrelevant."""
    ut = S.unit(u_think); ua = S.unit(u_a)
    c = float(ut @ ua)
    par = c * ua; perp = ut - par
    return dict(c=c, par=par, perp=perp, norm_par=float(np.linalg.norm(par)), norm_perp=float(np.linalg.norm(perp)),
                cos_perp_ua=float(S.unit(perp) @ ua) if np.linalg.norm(perp) > 0 else 0.0, recon_err=float(np.abs(par + perp - ut).max()))


def step1b_tensors(W0_bf16, u_think, sv, u_a):
    """The three new edit tensors of one layer (sec. 14 + sec. 16): think_par = bf16(W0 + c u_A sv^T), think_perp = bf16(W0 + (u_T - c u_A) sv^T),
    think_x2 = bf16(W0 + u_T (2 sv)^T); sv = sigma1 v1 (the same v as ART). Returns ({name: tensor}, decomposition dict)."""
    dec = decompose(u_think, u_a)
    sv = np.asarray(sv, np.float64)
    ut = S.unit(u_think)
    out = dict(think_par=S.edit_tensor(W0_bf16, dec["par"], sv), think_perp=S.edit_tensor(W0_bf16, dec["perp"], sv),
               think_x2=S.edit_tensor(W0_bf16, ut, 2.0 * sv))
    return out, dec


# ------------------------------------------------------------------ reading
def reading(complete, r1, r2):
    """SHARED-AXIS-CAUSAL iff ATpar ARM-BETTER vs ATperp (r1 = contrast(ATperp -> ATpar)) AND vs ART (r2 = contrast(ART -> ATpar)),
    greedy loops, paired 95%. Otherwise SHARED-AXIS-NOT-SHOWN (not evidence against a shared axis); INCOMPLETE if files are missing."""
    if not complete or r1 is None or r2 is None:
        return dict(label="INCOMPLETE", shared_axis_causal=None)
    ok = r1["zone"] == "ARM-BETTER" and r2["zone"] == "ARM-BETTER"
    return dict(label="SHARED-AXIS-CAUSAL" if ok else "SHARED-AXIS-NOT-SHOWN", shared_axis_causal=bool(ok),
                vs_ATperp=r1["zone"], vs_ART=r2["zone"])


def wording(label):
    if label == "SHARED-AXIS-CAUSAL":
        return ("shared axis (causal): the component of the thinking edit's write along the Thai SFT-loop direction u_A lowers SFT loops more "
                "than the remainder and more than a matched random edit (one model, one A seed for the decomposition, one random seed, greedy); "
                "always printed with the guard_rows (not-clean / hit-limit zones of R1 and R2, share < 50 tokens)")
    if label == "SHARED-AXIS-NOT-SHOWN":
        return "'shared axis (causal)' may not be written; the zones of the two reading contrasts are reported (not evidence that the axis is not shared)"
    return "required files or checks missing; owner decides"


# ------------------------------------------------------------------ verdict (CPU, from files only)
def verdict(R):
    """R: the Step 1b runner (paths, sha checks, jmaybe). Missing files are reported, never guessed."""
    import d3_lock as K
    pre = os.environ.get("R1S1B_PREREG", os.path.join(LINE, "prereg_r1s1b_code.json"))
    out = dict(status="computed from files under " + R.out, step="R1 Step 1b", prereg_r1s1b_status=P1B["status"], prereg_r1s1b_sha256=K.sha_file(pre),
               rule=P1B["reading"]["rule"])
    bad, bad_reported = [], []          # bad: reading arms, pins, editcheck -> INCOMPLETE; bad_reported: report-only arms (listed only)
    ec1 = R.jmaybe(R.p("editcheck.json")); ec = R.jmaybe(R.p("editcheck_1b.json")); ed = R.jmaybe(R.e1b("step1b_edits.json"))
    out["editcheck1b"] = ec and {k: ec.get(k) for k in ("ok", "a_path_parity", "a2_path_parity", "overlay_revert_generation", "par_changes_outputs", "step1_tensors_equal")}
    out["edits"] = ed and {k: ed.get(k) for k in ("layers", "time")}
    if R.real:                                            # pinned Step 1 / D3c inputs (a changed file counts as missing)
        for rel, h in P1B["pinned_inputs_sha256"].items():
            f = os.path.join(LINE, rel)
            if rel.startswith("results/r1s1/"):
                f = os.path.join(R.out, rel[len("results/r1s1/"):])
            if not os.path.exists(f) or K.sha_file(f) != h:
                bad.append("pinned input changed or missing: " + rel)

    def verified(arm, name):
        """sha_edited verified for this arm's edit: Step 1b arms by editcheck_1b.json (which also checks that think / rand_think_s1 equal the
        tensors R1S1 editcheck.json verified); reused Step 1 arms (AT, ART, ART2-4) by R1S1 editcheck.json, as the R1S1 verdict does."""
        src = ec if arm in ADAPTER_1B else ec1
        return src and src.get("ok") and (src.get("edits") or {}).get(name, {}).get("sha_edited")

    def q5(arm):
        tag = "base" if arm == "base" else f"{arm}_4M"
        r = R.jmaybe(R.p("eval", tag, "q5_greedy.json"))
        if r is None:
            return None
        name = EDIT_1B.get(arm) if arm in ADAPTER_1B else S.ARMS["edit"].get(arm)
        if name:
            sc = R.jmaybe(R.p("eval", tag, "overlay_q5greedy.json")); exp = verified(arm, name)
            if not (sc and exp and {str(k): v for k, v in sc["sha_edited"].items()} == exp):
                (bad if arm in REQ_READING else bad_reported).append(f"{tag}/q5_greedy overlay sidecar missing or not the verified edit"); return None
        return r

    arms = ["base", "A", "AT", "ART"] + ARMS_1B + ["ART2", "ART3", "ART4"]
    G = {a: q5(a) for a in arms}
    G = {a: r for a, r in G.items() if r is not None}
    ps = {a: json.dumps(r["prompts_idx"]) for a, r in G.items()}
    if len(set(ps.values())) > 1:
        raise AssertionError("q5e prompt lists differ between arms")
    g = {a: r["gens"] for a, r in G.items()}
    out["arms_present"] = sorted(g)
    out["counts"] = {a: r["summary"] for a, r in G.items()}

    C = {}
    for key in ("loop", "hit_limit", "not_clean"):
        for c in P1B["reported_contrasts"]:
            if c["ref"] in g and c["arm"] in g:
                C.setdefault(key, {})[c["id"]] = dict(S.contrast(g[c["ref"]], g[c["arm"]], key, LEVEL, two_sided="two-sided" in c["role"]),
                                                      ref=c["ref"], arm=c["arm"], role=c["role"])
    out["contrasts"] = C
    cl = C.get("loop", {})

    Fr = {}
    if "A" in g and "base" in g:
        for arm in ("ATpar", "ATperp", "ATx2", "AT", "ART"):
            if arm in g:
                Fr[arm] = S.fraction_removed(S.flags(g["A"]), S.flags(g[arm]), S.flags(g["base"]))
    if "A2" in g and "base" in g:
        for arm in ("A2T", "A2R"):
            if arm in g:
                Fr[arm + "_of_A2_excess"] = S.fraction_removed(S.flags(g["A2"]), S.flags(g[arm]), S.flags(g["base"]))
    out["fraction_removed"] = Fr

    ON = dict(summary={a: S.onset_summary(gg) for a, gg in g.items()})
    for ref, arm in (("A", "ATpar"), ("A", "ATperp"), ("A", "ATx2"), ("ATperp", "ATpar"), ("ART", "ATpar"), ("A2", "A2T"), ("A2", "A2R"), ("A2R", "A2T")):
        if ref in g and arm in g:
            oc = S.onset_contrast(g[ref], g[arm]); ON[f"{ref}_minus_{arm}"] = dict(oc, reading=S.mech_reading(oc))
    out["onset_persistence"] = ON
    out["p5"] = {a: S.p5(gg) for a, gg in g.items()}
    DG = {}
    for arm, ref in (("ATpar", "A"), ("ATperp", "A"), ("ATx2", "A"), ("A2T", "A2"), ("A2R", "A2")):
        if arm in g and ref in g:
            DG[arm] = dict(share_short=float(S.flags(g[arm], "short").mean()), share_short_ref=float(S.flags(g[ref], "short").mean()), ref=ref,
                           collateral_on_ref_nonloop=S.collateral_nonloop(g[ref], g[arm]))
    out["degenerate_rows"] = DG
    rands = [r for r in ("ART", "ART2", "ART3", "ART4") if r in g]
    out["atpar_vs_random_seeds"] = S.specificity(g["ATpar"], [g[r] for r in rands]) if "ATpar" in g and rands else None
    if out["atpar_vs_random_seeds"]:
        out["atpar_vs_random_seeds"]["seeds"] = rands; out["atpar_vs_random_seeds"]["note"] = "reported only (sec. 14 reading uses ART seed 1)"

    out["reference_integrity"] = dict(ok=not bad, problems=bad, report_only_problems=bad_reported,
                                      note="a mismatched or unverified file counts as missing; report-only arm problems do not affect the reading")
    complete = all(a in g for a in REQ_READING) and bool(ec and ec.get("ok")) and not bad
    rd = reading(complete, cl.get("R1"), cl.get("R2"))
    fl = []
    if ec and (ec.get("a_path_parity") or {}).get("env_drift"):
        fl.append("ENV-DRIFT-A")
    if ec and (ec.get("a2_path_parity") or {}).get("env_drift"):
        fl.append("ENV-DRIFT-A2")
    guard = dict({f"{rid}_{k}": (C.get(k, {}).get(rid) or {}).get("zone") for rid in ("R1", "R2") for k in ("not_clean", "hit_limit")},
                 share_short_ATpar=float(S.flags(g["ATpar"], "short").mean()) if "ATpar" in g else None,
                 share_short_A=float(S.flags(g["A"], "short").mean()) if "A" in g else None,
                 r2_cross_environment="ENV-DRIFT-A" in fl,
                 note="printed with any 'shared axis (causal)' claim (Fable should-fix 2): loops can also fall by truncation or by running to the cap")
    out["reading"] = dict(rd, flags=fl, wording=wording(rd["label"]) + ("; R2 is cross-environment (ENV-DRIFT-A)" if "ENV-DRIFT-A" in fl else ""),
                          guard_rows=guard, R1=cl.get("R1"), R2=cl.get("R2"))
    out["complete_all_arms"] = all(a in g for a in ["base", "A", "AT", "ART"] + ARMS_1B) and complete and not bad_reported
    return out
