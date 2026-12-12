"""LOCAL-FT R1 Step 1 (DRAFT) verdict: everything computed from files only (CPU). Called by `r1s1_run.py verdict` with the runner,
which supplies paths, the frozen libraries and the sha256 checks. Pure function of the files on disk; missing files are reported,
never guessed. The label is FINAL only when every required file of chain 1 and chain 2 is present."""
import os, json
import numpy as np

REQ_GREEDY = ["base", "A", "AT", "AL", "ART", "ARL", "K10"]          # chain 1 (provisional label)
REQ_GREEDY_ALL = REQ_GREEDY + ["KT"]                                   # KT greedy is required (Fable fix 4; first GPU step of chain 2)
REQ_RP = ["base", "A", "AT", "AL", "K10"]
EDITED = ["AT", "AL", "ART", "ARL", "KT", "ART2", "ART3", "ART4", "ARL2", "ARL3", "ARL4"]
ACC = ["belebele_th", "xcopa_th", "xnli_th", "belebele_en", "mmlu_1000"]


def P1S_SHORT(S):
    return S.P1S["outcomes"]["short_margin"]


def verdict(R):
    S, L, D3, B = R.S, R.L, R.D3, R.B
    import d3_lock as K
    pre = os.environ.get("R1S1_PREREG", os.path.join(S.LINE, "prereg_r1s1.json"))
    out = dict(status="computed from files under " + R.out, prereg_status=S.P1S["status"], prereg_sha256=K.sha_file(pre))
    ec = R.jmaybe(R.p("editcheck.json")); lp = R.jmaybe(R.e("lp_layers.json")); th = R.jmaybe(R.e("think.json"))
    out["editcheck"] = ec and dict(ok=ec.get("ok"), a_path_parity=ec.get("a_path_parity"), overlay_revert_generation=ec.get("overlay_revert_generation"),
                                   think_changes_outputs=ec.get("think_changes_outputs"))
    rows_chosen = [r for r in lp["rows"] if r["layer"] in lp["chosen"]] if lp else []
    nonsel = bool(lp and any(S.lp_nonselective(r) for r in rows_chosen))
    out["lp_edit"] = lp and dict(chosen=lp["chosen"], ranking=lp["ranking"][:8], n_rows=lp["n_rows"], layers=lp["layers"],
                                 rows_chosen=rows_chosen, u_check_vs_step0=lp.get("u_check_vs_step0"), cos_u_lp_vs_u_think=lp.get("think_overlap"),
                                 selectivity={str(r["layer"]): dict(delta_over_eps=r.get("delta_over_eps"), productive_fp_rate=r.get("productive_fp_rate"),
                                                                    nonselective=S.lp_nonselective(r)) for r in rows_chosen},
                                 lp_nonselective=nonsel, think_reader=lp.get("think_reader"))
    out["think_edit"] = th and dict(layers=th["layers"], checkpoint_sha256=th["checkpoint_sha256"])
    bad = []

    # ---------------- q5 files (and the overlay sidecars of edited arms)
    def q5(arm, dec):
        tag = "base" if arm == "base" else f"{arm}_4M"
        f = R.r("eval", "base", f"q5_{dec}.json") if arm == "base" else R.p("eval", tag, f"q5_{dec}.json")
        r = R.jmaybe(f)
        if r is None:
            return None
        name = S.ARMS["edit"].get(arm)
        if name:
            part = "q5greedy" if dec == "greedy" else "q5rp"
            sc = R.jmaybe(R.p("eval", tag, f"overlay_{part}.json"))
            if not (sc and ec and {str(k): v for k, v in sc["sha_edited"].items()} == ec["edits"][name]["sha_edited"]):
                bad.append(f"{tag}/q5_{dec} overlay sidecar missing or not the verified edit"); return None
        return r

    G = {dec: {a: q5(a, dec) for a in S.ARMS["list"] + list(S.ARMS["extra_random_required_if_positive_chain3"])} for dec in ("greedy", "rp")}
    G = {dec: {a: r for a, r in d.items() if r is not None} for dec, d in G.items()}
    for dec in G:
        ps = {a: r["prompts_idx"] for a, r in G[dec].items()}
        if ps and len({json.dumps(v) for v in ps.values()}) != 1:
            raise AssertionError("q5 prompt lists differ between arms")
    gens = {dec: {a: r["gens"] for a, r in G[dec].items()} for dec in G}
    out["counts"] = {dec: {a: r["summary"] for a, r in G[dec].items()} for dec in G}

    # ---------------- contrasts
    spec = [dict(c, primary=True) for c in S.CON["primary"]] + [dict(c, primary=False) for c in S.CON["secondary"]]
    C = {}
    for dec in ("greedy", "rp"):
        for key in ("loop", "hit_limit", "not_clean"):
            for c in spec:
                g = gens[dec]
                if c["ref"] in g and c["arm"] in g:
                    lev = S.CON["level_primary"] if c["primary"] else S.CON["level_secondary"]
                    C.setdefault(dec, {}).setdefault(key, {})[c["id"]] = dict(S.contrast(g[c["ref"]], g[c["arm"]], key, lev, two_sided=bool(c.get("two_sided"))),
                                                                             ref=c["ref"], arm=c["arm"])
    out["contrasts"] = C
    cg = C.get("greedy", {}).get("loop", {}); cr = C.get("rp", {}).get("loop", {})

    # ---------------- fraction of A's excess removed
    Fr = {}
    for dec in ("greedy", "rp"):
        g = gens[dec]
        if all(x in g for x in ("A", "base")):
            for arm in ("AT", "AL", "ART", "ARL", "K10") + tuple(a for a in S.ARMS["extra_random_required_if_positive_chain3"] if a in g):
                if arm in g:
                    Fr.setdefault(dec, {})[arm] = S.fraction_removed(S.flags(g["A"]), S.flags(g[arm]), S.flags(g["base"]))
            if "KT" in g and "K10" in g:
                Fr.setdefault(dec, {})["KT_of_K10_excess"] = S.fraction_removed(S.flags(g["K10"]), S.flags(g["KT"]), S.flags(g["base"]))
    out["fraction_removed"] = Fr
    out["fraction_specific"] = {dec: {e: S.fraction_specific(S.flags(gens[dec][r]), S.flags(gens[dec][e]), S.flags(gens[dec]["A"]), S.flags(gens[dec]["base"]))
                                      for e, r in (("AT", "ART"), ("AL", "ARL")) if all(x in gens[dec] for x in (e, r, "A", "base"))} for dec in gens}
    # ---------------- flag-independent onset rate and persistence (Fable fix 1: these carry T4)
    ON = {}
    for dec in ("greedy", "rp"):
        g = gens[dec]; ON[dec] = dict(summary={a: S.onset_summary(gg) for a, gg in g.items()})
        for ref, arm in (("A", "AT"), ("A", "AL"), ("A", "ART"), ("A", "ARL"), ("A", "K10"), ("K10", "KT"), ("A", "KT")):
            if ref in g and arm in g:
                oc = S.onset_contrast(g[ref], g[arm]); ON[dec][f"{ref}_minus_{arm}"] = dict(oc, reading=S.mech_reading(oc))
    out["onset_persistence"] = ON
    # ---------------- degenerate-cure guard (Fable fix 3) and the cut-at-onset yardstick (Fable Q10)
    DG = {}
    for dec in ("greedy", "rp"):
        g = gens[dec]
        if "A" not in g:
            continue
        sh_a = float(S.flags(g["A"], "short").mean())
        for arm, ref in (("AT", "ART"), ("AL", "ARL"), ("ART", None), ("ARL", None), ("KT", None)):
            if arm not in g:
                continue
            d = dict(share_short=float(S.flags(g[arm], "short").mean()), share_short_A=sh_a,
                     short_flag=float(S.flags(g[arm], "short").mean()) - sh_a > P1S_SHORT(S),
                     collateral_on_A_nonloop=S.collateral_nonloop(g["A"], g[arm]))
            if ref and ref in g:
                d["not_clean_vs_random"] = S.contrast(g[ref], g[arm], "not_clean", 0.95)
                d["hit_vs_random"] = S.contrast(g[ref], g[arm], "hit_limit", 0.95)
                d["ramble_flag"] = d["hit_vs_random"]["zone"] == "REF-BETTER"
            DG.setdefault(dec, {})[arm] = d
        DG.setdefault(dec, {})["cut_at_onset"] = dict(A=S.cut_at_onset(g["A"]), **{arm: S.cut_at_onset(g["A"], g[arm]) for arm in ("AT", "AL", "ART", "ARL", "K10", "KT") if arm in g})
    out["degenerate_guard"] = DG
    out["p5"] = {dec: {a: S.p5(gg) for a, gg in gens[dec].items()} for dec in gens}

    # ---------------- entry hazard (own trajectories) and teacher-forced exit hazard
    E = {}
    for dec in ("greedy", "rp"):
        g = gens[dec]
        E[dec] = dict(hazard_per_1k={a: S.entry_hazard(gg) for a, gg in g.items()})
        for arm in ("AT", "AL", "ART", "ARL", "K10"):
            if "A" in g and arm in g:
                E[dec][f"A_minus_{arm}"] = S.entry_contrast(g["A"], g[arm])
        if "K10" in g and "KT" in g:
            E[dec]["K10_minus_KT"] = S.entry_contrast(g["K10"], g["KT"])
    out["entry"] = E
    X = None
    tm = R.jmaybe(R.p("tfexit_meta.json"))
    if tm:
        Z = np.load(R.p("tfexit_logp.npz")); st = {}
        for m in tm["models"]:
            st[m] = [S.exit_stats(Z[f"{m}_{k}"], t["onset"], t["period"]) for k, t in enumerate(tm["traces"])]
        keep = [k for k in range(len(tm["traces"])) if all(st[m][k] is not None for m in st)]
    if tm and not keep:
        X = dict(n_traces=0, models=tm["models"], note="no usable loop traces (onset + 3 period <= length)")
    elif tm:
        X = dict(n_traces=len(keep), models=tm["models"], mean={m: dict(exit_hazard=float(np.mean([st[m][k]["exit_hazard"] for k in keep])),
                                                                       p_continue=float(np.mean([st[m][k]["p_continue"] for k in keep]))) for m in st})
        if "A" in st:
            for m in st:
                if m != "A":
                    X[f"{m}_minus_A"] = dict(exit_hazard=S.paired_mean_ci([st[m][k]["exit_hazard"] for k in keep], [st["A"][k]["exit_hazard"] for k in keep]),
                                             p_continue=S.paired_mean_ci([st[m][k]["p_continue"] for k in keep], [st["A"][k]["p_continue"] for k in keep]))
    out["exit"] = X

    # ---------------- gates, q1 gain, retained fraction, cost, deploy
    def ref_file(arm, name):
        if arm in ("base", "A"):
            rel = f"{'base' if arm == 'base' else 'A_4M'}/{name}.json"; f = R.rf("eval", rel); h = B.P3B["reuse"]["d3_eval_sha256"].get(rel)
        else:
            rel = f"K10_4M/{name}.json"; f = R.r3b("eval", rel); h = S.P1S["reuse"]["k10_eval_sha256"].get(rel)
        if not os.path.exists(f):
            return None
        if R.real and K.sha_file(f) != h:
            bad.append("ref " + rel); return None
        return R.jmaybe(f)

    def own_file(arm, name):
        tag = f"{arm}_4M"; r = R.jmaybe(R.p("eval", tag, name + ".json"))
        if r is None:
            return None
        sc = R.jmaybe(R.p("eval", tag, "overlay_gates.json")); nm = S.ARMS["edit"].get(arm)
        if not (sc and ec and {str(k): v for k, v in sc["sha_edited"].items()} == ec["edits"][nm]["sha_edited"]):
            bad.append(f"{tag}/{name} overlay sidecar missing or not the verified edit"); return None
        return r

    load = lambda arm, name: ref_file(arm, name) if arm in ("base", "A", "K10") else own_file(arm, name)
    base_q1 = load("base", "q1"); bq = D3.P3["bootstrap"]["q1"]
    bidx = L.boot_idx(len(base_q1["ok"]), bq["B"], bq["seed"]) if base_q1 else None
    pct = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    def gvec(arm):
        v = {}
        for a_ in ACC:
            r = load(arm, a_)
            if r is None:
                return None
            v[a_] = r["acc"]
        r = load(arm, "alpaca")
        if r is None:
            return None
        v["alpaca_nll"] = L.q1_scalar(r); return v

    bgv = gvec("base"); cells = {}
    for arm in ("A", "K10", "AT", "AL", "ART", "ARL", "KT"):
        c = {}; q1 = load(arm, "q1")
        if q1 and base_q1 and len(q1["ok"]) != len(base_q1["ok"]):     # smoke runs use 12 q1 rows; a real run never differs
            if R.real:
                bad.append(f"{arm} q1 rows differ from base")
            q1 = None
        if q1 and base_q1:
            gb = L.q1_boot(base_q1, bidx) - L.q1_boot(q1, bidx)
            c.update(q1=L.q1_scalar(q1), gain=L.q1_scalar(base_q1) - L.q1_scalar(q1), gain_ci=pct(gb), _gb=gb)
        gv = gvec(arm)
        if gv and bgv:
            c["gates"] = gv; c["gate_pass"] = D3.gate_check_non_q5(gv, bgv); c["gates_ok"] = all(c["gate_pass"].values())
        if "rp" in gens and arm in gens["rp"] and "base" in gens["rp"]:
            c["deploy_q5"] = S.deploy_gate(gens["rp"][arm], gens["rp"]["base"])
            if "gates_ok" in c and "gain_ci" in c:
                c["deploy_pass"] = bool(c["deploy_q5"]["point_pass"] and c["gates_ok"] and c["gain_ci"][0] > 0)
        cells[arm] = c
    cA = cells["A"]
    for arm in ("K10", "AT", "AL", "ART", "ARL", "KT"):
        c = cells[arm]
        if "_gb" in c and "_gb" in cA:
            c["retained_fraction"] = B.retained_fraction(c["_gb"], cA["_gb"], c["gain"], cA["gain"])
            c["edit_cost"] = B.kl_cost(c["_gb"], cA["_gb"], c["gain"], cA["gain"])
    out["cells"] = {a: {k: v for k, v in c.items() if not k.startswith("_")} for a, c in cells.items()}
    out["reference_integrity"] = dict(ok=not bad, problems=bad, note="a mismatched or unverified file counts as missing")

    # ---------------- labels
    base_rp = out["counts"].get("rp", {}).get("base", {}).get("loop")
    complete_g = all(a in gens.get("greedy", {}) for a in REQ_GREEDY) and bool(ec and ec.get("ok")) and not bad
    complete_all = complete_g and "KT" in gens.get("greedy", {}) and all(a in gens.get("rp", {}) for a in REQ_RP) and X is not None and all(
        "gates_ok" in cells[a] and "gain_ci" in cells[a] for a in ("AT", "AL", "ART", "ARL"))
    out["label_status"] = "FINAL" if complete_all else ("PROVISIONAL (chain-2 files pending: KT greedy, rp, gates, exit)" if complete_g else "INCOMPLETE")
    labels = {}
    fg = Fr.get("greedy", {}); dg = DG.get("greedy", {})
    for edit, arm, cid, rid, c34 in (("think", "AT", "C1", "C8", "C3"), ("lp", "AL", "C2", "C9", "C4")):
        if not complete_g:
            labels[edit] = dict(label="INCOMPLETE", flags=[], reading="required greedy files or editcheck missing"); continue
        c = cells[arm]; f = fg.get(arm); d = dg.get(arm, {})
        lab, fl = S.edit_label(True, base_rp, cg["C10"], cg[cid], f, random_vs_a=cg.get(rid), cost=c.get("edit_cost"), gates_ok=c.get("gates_ok"),
                               rp_vs_a=cr.get(c34), deploy=c.get("deploy_pass"), notclean=d.get("not_clean_vs_random"),
                               ramble=bool(d.get("ramble_flag")), short=bool(d.get("short_flag")), nonselective=(edit == "lp" and nonsel))
        if cr.get(cid) and cr[cid]["zone"] == "REF-BETTER":
            fl.append("RP-DISAGREES-VS-RANDOM")
        oc = ON.get("greedy", {}).get(f"A_minus_{arm}")
        t4_old = None
        if X and f"{arm}_minus_A" in X and f"A_minus_{arm}" in E.get("greedy", {}):
            t4_old = S.t4_reading(X[f"{arm}_minus_A"]["exit_hazard"], E["greedy"][f"A_minus_{arm}"])
        rands = [gens["greedy"][r] for r in ([("ART" if arm == "AT" else "ARL")] + [("ART" if arm == "AT" else "ARL") + str(k) for k in (2, 3, 4)]) if r in gens["greedy"]]
        labels[edit] = dict(label=lab, flags=fl, reading=S.reading(edit, lab), counts_as_evidence=S.counts_as_evidence(lab),
                            primary=cg[cid], not_clean_vs_random=d.get("not_clean_vs_random"), fraction_removed=f,
                            fraction_specific=out["fraction_specific"].get("greedy", {}).get(arm),
                            T3=S.t3_zone(f) if edit == "think" else None, T5=S.t5_zone(f, (c.get("retained_fraction") or {}).get("point"), c.get("gates_ok")),
                            T4=S.t4_behavioural(oc) if oc else None, T4_mechanism=oc and oc["reading"],
                            T4_carrier="behavioural persistence P(flagged or hit | onset) + flag-independent onset rate (greedy); the flag-based entry hazard and the teacher-forced exit hazard are reported rows only",
                            T4_old_rows_reading=t4_old, vs_K10=cg.get("C5" if edit == "think" else "C6"),
                            specificity=S.specificity(gens["greedy"][arm], rands) if rands else None)
    out["labels"] = labels
    out["chain3_required"] = bool(complete_g and (cg["C1"]["zone"] == "ARM-BETTER" or cg["C2"]["zone"] == "ARM-BETTER"))
    out["step1b_triggered"] = labels.get("think", {}).get("label") in ("CURES", "HELPS-PARTIAL")
    out["replicate_once"] = bool(complete_g and S.replicate_once(labels["think"]["label"], labels["lp"]["label"]))
    out["kl_reference"] = dict(fraction_removed_greedy=fg.get("K10"), fraction_removed_rp=Fr.get("rp", {}).get("K10"),
                               mechanism_greedy=ON.get("greedy", {}).get("A_minus_K10", {}).get("reading"), mechanism_rp=ON.get("rp", {}).get("A_minus_K10", {}).get("reading"))
    if "KT" in gens.get("greedy", {}):
        comp = bool(cg.get("C7", {}).get("zone") == "ARM-BETTER" and cg.get("C11", {}).get("zone") == "ARM-BETTER")
        out["complementarity"] = dict(C7=cg.get("C7"), C11=cg.get("C11"), COMPLEMENTARY=comp, fraction_of_K10_excess=fg.get("KT_of_K10_excess"))
    out["base_greedy_loops"] = out["counts"].get("greedy", {}).get("base", {}).get("loop")

    # ---------------- predictions (Fable's odds, review 6423569; scored only when computable)
    pr = {}
    if "C1" in cg: pr["P1"] = cg["C1"]["zone"] == "ARM-BETTER"
    if "C2" in cg: pr["P2"] = cg["C2"]["zone"] == "ARM-BETTER"
    if labels.get("think", {}).get("label") not in (None, "INCOMPLETE"):
        pr["P3"] = labels["think"]["label"] == "CURES"; pr["P4"] = labels["lp"]["label"] == "CURES"
        pr["P5"] = any(set(labels[e]["flags"]) & {"RAMBLE", "SHORT"} and cg["C1" if e == "think" else "C2"]["zone"] == "ARM-BETTER" for e in ("think", "lp"))
        pr["P6"] = labels["think"]["label"] == "HARMS"
    if "C8" in cg and "C9" in cg: pr["P7"] = cg["C8"]["zone"] == "INCONCLUSIVE" and cg["C9"]["zone"] == "INCONCLUSIVE"
    best = None
    if fg.get("AT") and fg.get("AL") and fg["AT"]["point"] is not None and fg["AL"]["point"] is not None:
        best = "AT" if fg["AT"]["point"] >= fg["AL"]["point"] else "AL"
        rf = cells[best].get("retained_fraction")
        if rf: pr["P8"] = rf["point"] >= 0.95
        cc = cg.get("C5" if best == "AT" else "C6")
        if cc: pr["P9"] = cc["zone"] == "ARM-BETTER"
        lb = labels.get("think" if best == "AT" else "lp", {})
        if lb.get("T4") and lb.get("label") in ("CURES", "HELPS-PARTIAL"): pr["P11"] = lb["T4"] == "HOLDS"
    if "complementarity" in out: pr["P10"] = out["complementarity"]["COMPLEMENTARY"]
    if "C10" in cg: pr["P12"] = cg["C10"]["lo"] > 0
    out["better_edit"] = best
    out["predictions_observed"] = pr
    return out
