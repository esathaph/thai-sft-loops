"""LOCAL-FT S3 verdicts (CPU). verdict_a: S3a drift screen label, ROBUST/FRAGILE tier, entry (onset-rate) row and reported rows.
verdict_b: S3b labels for ADC (causal) and AST (steering), the chain b2 trigger, reported arms (AON, AFC, APC, AL) and readings.
Reads only results/s3 and the frozen, sha256-checked reuse files."""
import os, math, time
import numpy as np


def _q1(R, rel):
    import ft_lib as L
    return L.q1_scalar(R.jload(R.check(rel)))


def dw_fro(R, tag):
    """||dW||_F over all adapted matrices: sqrt(sum ||(alpha/r) B A||_F^2) (40_LOOP_ROOTCAUSE sec. 1e definition)."""
    import torch
    sd = torch.load(R.adapter_file(tag), map_location="cpu"); s = 0.0
    for k, v in sd.items():
        if ".lora_A." in k:
            Bm = sd[k.replace("lora_A", "lora_B")].float(); s += float(((R.S.SCALE * Bm @ v.float()) ** 2).sum())
    return math.sqrt(s)


def wording_a(label, tier, axis_specific, entry_pass):
    """The sentence S3a allows (Fable must-fixes 4-6)."""
    if label != "PASS-PREDICTOR":
        return None
    core = "drift along the base axis" if axis_specific else "activation shift on base text"
    what = "greedy loop count and loop entry (onset rate)" if entry_pass else "greedy loop count"
    s = f"{core} predicts {what} across fine-tuned checkpoints of this one base"
    if tier != "ROBUST":
        s = "a rank association across 24 non-independent checkpoints: " + s
    return s


def verdict_a(R):
    S = R.S; out = dict(prereg="PREREG_S3", stage="S3a", time=time.strftime("%F %T"))
    tags = S.SCREEN_TAGS; missing = []
    for t in ["base"] + tags:
        if not os.path.exists(R.p("eval", t, "q5greedy.json")):
            missing.append(f"{t}/q5greedy")
    for f in ("axis.json", "drift.json"):
        if not os.path.exists(R.p(f)):
            missing.append(f)
    out["missing"] = missing
    if missing:
        out["label"] = "INCOMPLETE"; out["s3b_eligible"] = False; return out
    ax = R.jload(R.p("axis.json")); dr = R.jload(R.p("drift.json")); l9 = str(R.L9)
    base_q1 = _q1(R, S.P3S["reuse"]["base_q1_file"])
    G = {t: R.jload(R.p("eval", t, "q5greedy.json"))["gens"] for t in tags}
    loops = np.array([S.flags(G[t]).sum() for t in tags], float)
    onset = np.array([S.onset_rate(G[t]) for t in tags])
    drift = np.array([dr["adapters"][t][l9]["axis"]["norm"] for t in tags])
    gain = np.array([base_q1 - _q1(R, S.screen_q1(t)) for t in tags])
    runs = [R.screen(t)["run"] for t in tags]
    label, st = S.s3a_label(True, ax["axis_valid"], loops, drift, gain, runs)
    out.update(label=label, stats=st, axis_valid=ax["axis_valid"], validity_auc=ax["validity_auc"])
    base_g = R.jload(R.p("eval", "base", "q5greedy.json"))["gens"]
    tot = np.array([dr["adapters"][t][l9]["axis"]["total_shift_norm"] for t in tags])
    dw = np.array([dw_fro(R, t) for t in tags])
    rep = dict(base_greedy_loops=int(S.flags(base_g).sum()), base_onset_rate=S.onset_rate(base_g),
               table=[dict(tag=t, run=r, loops=int(lp), onset_rate=float(o), drift=float(d), gain=float(g), dW=float(w), total_shift=float(ts))
                      for t, r, lp, o, d, g, w, ts in zip(tags, runs, loops, onset, drift, gain, dw, tot)])
    rep["spearman_gain_loops"] = S.spearman(gain, loops); rep["spearman_dW_loops"] = S.spearman(dw, loops)
    rep["spearman_totalshift_loops"] = S.spearman(tot, loops)
    rep["partial_given_totalshift"] = dict(point=S.partial_spearman(drift, loops, tot), ci=S.boot_stat(S.partial_spearman, [drift, loops, tot]))
    rep["partial_given_dW"] = dict(point=S.partial_spearman(drift, loops, dw), ci=S.boot_stat(S.partial_spearman, [drift, loops, dw]))
    axis_specific = bool(rep["partial_given_totalshift"]["ci"]["defined"] and rep["partial_given_totalshift"]["ci"]["lo"] > 0)
    rep["AXIS-SPECIFIC"] = axis_specific
    # entry row (must-fix 6): the same two rules with the flag-independent onset rate in place of the loop count
    rho_e = S.spearman(drift, onset); pr_e = S.partial_spearman(drift, onset, gain)
    ci_e = S.boot_stat(S.partial_spearman, [drift, onset, gain], level=S.RA["partial_ci_level"])
    entry_pass = bool(label == "PASS-PREDICTOR" and np.isfinite(rho_e) and rho_e >= S.RA["spearman_min"] and ci_e["defined"] and ci_e["lo"] > 0)
    rep["entry_onset_rate"] = dict(spearman=rho_e, partial=pr_e, partial_ci=ci_e, entry_rules_hold=entry_pass)
    # robustness rows (must-fix 5, should-fix 1)
    lor = {}
    for r in sorted(set(runs)):
        k = np.array([x != r for x in runs]); lor[r] = S.spearman(drift[k], loops[k])
    loro_min = float(min(lor.values()))
    k4 = np.array([R.screen(t)["nominal_M"] == "4M" for t in tags])
    s4m = S.spearman(drift[k4], loops[k4])
    fam = np.array(["D1" if r.startswith("D1") else "D3" for r in runs])
    rep.update(leave_one_run_out_spearman=lor, leave_one_run_out_min=loro_min, spearman_4M_cross_section=dict(n=int(k4.sum()), rho=s4m),
               spearman_within_run=S.within_run_spearman(drift, loops, runs),
               spearman_by_family={f: S.spearman(drift[fam == f], loops[fam == f]) for f in ("D1", "D3")},
               spearman_onset=S.spearman(drift, onset),
               spearman_by_layer={l: S.spearman([dr["adapters"][t][l]["axis"]["norm"] for t in tags], loops) for l in map(str, dr["layers"])},
               spearman_devbase_axis=S.spearman([dr["adapters"][t][l9]["devbase"]["norm"] for t in tags], loops))
    tier = S.robust_tier(label, st.get("partial_ci_cluster"), loro_min, s4m)
    out["tier"] = tier
    pc = [(t, R.screen(t).get("prior_greedy_file")) for t in tags]
    pc = [(t, f) for t, f in pc if f]
    if pc:
        prior = np.array([S.flags(R.jload(R.check(f))["gens"]).sum() for _, f in pc], float)
        dd = np.array([dr["adapters"][t][l9]["axis"]["norm"] for t, _ in pc]); nw = np.array([loops[tags.index(t)] for t, _ in pc])
        rep["EXPLORATORY_prior_counts"] = dict(n=len(pc), spearman_drift_prior_loops=S.spearman(dd, prior), spearman_new_vs_prior_loops=S.spearman(nw, prior),
                                               note="earlier counts were seen while drafting; different prompt sets; no rule")
    a = G[S.ST["a_adapter"]]
    rep["A_excess_q5f"] = int(S.flags(a).sum()) - rep["base_greedy_loops"]
    out["reported"] = rep
    out["allowed_wording"] = wording_a(label, tier, axis_specific, entry_pass)
    out["s3b_eligible"] = label == "PASS-PREDICTOR"
    if not out["s3b_eligible"]:
        out["note"] = "S3b (I4, drift cancellation / steering) is NOT tested under this prereg; a steering run after an S3a kill needs a new owner decision"
    return out


def verdict_b(R):
    import r1s1_lib as R1
    S = R.S; out = dict(prereg="PREREG_S3", stage="S3b", labels={}, reported={}, time=time.strftime("%F %T"))
    va = R.jmaybe(R.p("verdict_a.json")); s3a_pass = bool(va and va.get("label") == "PASS-PREDICTOR")
    st = R.jmaybe(R.p("steer.json"))
    if not s3a_pass or st is None:
        out.update(chain_b2_required={}, chain_b2_any=False, label_status="FINAL" if not s3a_pass else "INCOMPLETE",
                   labels={a: dict(label="NOT-ELIGIBLE" if not s3a_pass else "INCOMPLETE") for a in ("ADC", "AST")})
        return out
    ld = lambda arm, part: (R.jmaybe(R.p("eval", arm, part + ".json")) or {})
    gq = lambda arm: ld(arm, "q5greedy").get("gens")
    A, base, K10 = gq(S.ST["a_adapter"]), gq("base"), gq(S.ST["k10_adapter"])
    base_copy, a_copy = ld("base", "copy"), ld("A0", "copy")
    base_q1 = _q1(R, S.P3S["reuse"]["base_q1_file"]); gain_A = base_q1 - _q1(R, S.screen_q1(S.ST["a_adapter"]))
    base_ok = base_copy.get("ok_rate")
    copy_inf = base_ok is not None and base_ok >= S.RB["copy_min_base_ok"]
    cw = R.jmaybe(R.p("copy_window.json")) or {}
    out["reported"]["copy"] = dict(window=cw.get("window"), pilot=cw.get("pilot"), base_ok=base_ok, A_ok=a_copy.get("ok_rate"), informative=copy_inf)
    adc = R.jmaybe(R.p("adccheck.json")) or {}
    cancel_ok = bool(adc.get("cancel_ok"))
    out["reported"]["adccheck"] = adc
    fby = {}
    for arm, rset in (("ADC", "RD"), ("AST", "RS"), ("AON", None), ("AFC", None), ("APC", None), ("AL", None)):
        if arm == "ADC" and not st.get("adc_run"):
            out["labels"]["ADC"] = dict(label="KILL-CAUSE", reason="NO-DRIFT", delta_A=st.get("delta_A_q5f")); continue
        if arm in ("AST", "AON", "APC") and st.get("c_star") is None:
            if arm == "AST":
                out["labels"]["AST"] = dict(label="NOT-RUN", reason="no admissible dose on DEV")
            continue
        E = gq(arm)
        if E is None or A is None or base is None:
            if arm in ("ADC", "AST"):
                out["labels"][arm] = dict(label="INCOMPLETE", why="missing greedy file")
            continue
        f = S.fraction(A, E, base)
        if arm in ("ADC", "AST"):
            fby[arm] = f
        q1f = ld(arm, "q1"); ret = S.retained(base_q1 - q1f["q1"], gain_A) if q1f.get("q1") is not None else None
        ec = ld(arm, "copy")
        cp = S.copy_damage(a_copy["scores"], ec["scores"], base_ok) if (ec.get("scores") and a_copy.get("scores") and base_ok is not None) else None
        g = S.guards(A, E)
        band, present = None, None
        if rset:
            rg = [gq(f"{rset}{s}") for s in S.ST["random_seeds"]]
            present = all(x is not None for x in rg)
            band = S.random_band(E, rg) if present else None
        complete = ret is not None and (arm != "ADC" or bool(adc))
        lab = S.s3b_label(arm if arm in ("ADC", "AST") else "AST", complete, f, ret, cp, g, band, True, copy_inf, cancel_ok)
        oc = R1.onset_contrast(A, E)
        row = dict(label=lab, loops=int(S.flags(E).sum()), A_loops=int(S.flags(A).sum()), base_loops=int(S.flags(base).sum()), f=f, retained=ret,
                   copy=cp, copy_informative=copy_inf, guards=g, random_band=band, random_present=present, vs_A=S.contrast(A, E),
                   vs_K10=S.contrast(K10, E) if K10 else None, onset_persistence=dict(contrast=oc, reading=R1.mech_reading(oc)))
        rp_e, rp_a = ld(arm, "q5rp").get("gens"), ld(S.ST["a_adapter"], "q5rp").get("gens")
        if rp_e and rp_a:
            row["rp_vs_A"] = S.contrast(rp_a, rp_e); row["RP-DISAGREES"] = row["rp_vs_A"]["zone"] == "REF-BETTER"
        if arm in ("ADC", "AST"):
            out["labels"][arm] = row
        else:
            row["label_reported_only"] = row.pop("label"); out["reported"][arm] = row
    out["chain_b2_required"] = S.chain_b2_required(fby)
    out["chain_b2_any"] = any(out["chain_b2_required"].values())
    pres = {a: bool(out["labels"].get(a, {}).get("random_present")) for a in ("ADC", "AST")}
    out["label_status"] = "FINAL" if S.band_complete(pres, out["chain_b2_required"]) else "PROVISIONAL (chain b2 pending)"
    if "AST" in out["labels"] and "AON" in out["reported"] and out["labels"]["AST"].get("copy") and out["reported"]["AON"].get("copy"):
        r, c = S.copy_readout_reading(gq("AST"), gq("AON"), out["labels"]["AST"]["copy"], out["reported"]["AON"]["copy"])
        out["reported"]["gemini_idea5_reading"] = dict(reading=r, AON_to_AST=c)
    # frozen AFC reading (must-fix 4)
    adc_kill = out["labels"].get("ADC", {}).get("label") == "KILL-CAUSE"
    afc = out["reported"].get("AFC")
    if afc:
        afc_ok = bool(afc["f"].get("point") is not None and afc["f"]["point"] >= S.RB["f_min"] and afc["guards"]["clean_ok"]
                      and not afc["guards"]["ramble"] and not afc["guards"]["short"])
        out["reported"]["afc_reading"] = ("SHIFT-MATTERS-AXIS-DOES-NOT" if (adc_kill and afc_ok) else
                                          "MEAN-SHIFT-AT-L9-NOT-THE-LEVER" if (adc_kill and not afc_ok) else "NO-READING")
    out["steer"] = {k: st[k] for k in ("c_star", "c_rule_branch", "adc_run", "adc_reason", "norms", "separation_l9", "axis_share_of_mean_shift",
                                       "c_star_over_delta_A") if k in st}
    return out
