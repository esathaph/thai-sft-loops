"""LOCAL-FT D3b secondary deliverable gate: source-masked human-readability read (prepared, not run). Not 'blind': base outputs are
longer than fine-tuned ones on the same prompt most of the time, so length can unmask the source; the length AUC is recorded.
usage: python d3b_human.py [--out DIR] build                 CPU: only if verdict.json says PENDING-HUMAN: page.html + key.json + manifest.json
       python d3b_human.py [--out DIR] score --answers FILE  CPU: answers exported by the page -> human/human_result.json (one pass)
The page shows 60 items (30 outputs of the eligible KL cell + 30 base outputs on the same 30 frozen q5b positions, rp 1.1, 4M), order
shuffled with random.Random(7), opaque ids, source hidden. The owner opens human/page.html only; key.json maps ids to sources and must
not be opened before scoring. Detector floor: items flagged loop or hit-limit by the frozen detectors count as not usable whatever the
rater says. Pass line (prereg_d3b human_gate): all 60 scored, KL usable >= 24/30 and base usable - KL usable <= 3 (after the floor).
Exit: 0 ok (or not eligible: nothing built), 2 usage, 3 precondition (missing files, invalid/incomplete answers, page/key mismatch,
already scored)."""
import os, sys, json, hashlib, random, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LINE = os.path.normpath(os.path.join(HERE, ".."))
SCHEMA = "d3b-human-v1"
LABELS = ("usable", "not_usable")


class Pre(Exception):
    pass


def jload(p):
    if not os.path.exists(p):
        raise Pre("missing " + p)
    with open(p) as f:
        return json.load(f)


def jdump(obj, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(p + ".tmp", p)


def sha(s):
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


def make_items(cell, sp, kl_q5, base_q5, prompts_by_idx, seed):
    """Pure: the 60 shuffled items and the key. prompts_by_idx: test index -> instruction text."""
    if not (kl_q5["prompts_idx"] == base_q5["prompts_idx"] == sp["q5_d3b_idx"]):
        raise Pre("q5 prompt lists differ between the KL cell, the base and split.json")
    raw = []
    for pos in sp["blind_positions"]:
        i = sp["q5_d3b_idx"][pos]
        for src, q in (("kl", kl_q5), ("base", base_q5)):
            g = q["gens"][pos]
            raw.append(dict(src=src, pos=pos, q5_idx=i, prompt=str(prompts_by_idx[i]), text=g["text"], loop=bool(g["loop"]),
                            hit_limit=bool(g["hit_limit"]), chars=len(g["text"])))
    random.Random(seed).shuffle(raw)
    items, key = [], {}
    for n, it in enumerate(raw, 1):
        iid = f"i{n:02d}"
        items.append(dict(id=iid, prompt=it["prompt"], text=it["text"]))
        key[iid] = dict(src=it["src"], pos=it["pos"], q5_idx=it["q5_idx"], loop=it["loop"], hit_limit=it["hit_limit"], chars=it["chars"])
    page_id = sha(json.dumps(items, ensure_ascii=False, sort_keys=True))[:16]
    return items, dict(page_id=page_id, cell=cell, items=key, length_auc=length_auc_of(key))


def length_auc_of(key):
    import d3b_lib as B
    v = list(key.values())
    return B.length_auc([x["chars"] for x in v if x["src"] == "base"], [x["chars"] for x in v if x["src"] == "kl"])


PAGE = r"""<!doctype html>
<html lang="th"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Source-masked Read D3b</title>
<style>
:root{--bg:#f7f6f2;--card:#ffffff;--ink:#1f1f1c;--muted:#6b6a63;--line:#dedcd4;--ok:#1f7a4d;--no:#a3361f;--sel:#eef3ff;--accent:#2f5bd3}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#171715;--card:#22221f;--ink:#ecebe6;--muted:#a3a29a;--line:#3a3934;--ok:#5cc28f;--no:#ef8a6f;--sel:#26304a;--accent:#8aa8ff}}
:root[data-theme="dark"]{--bg:#171715;--card:#22221f;--ink:#ecebe6;--muted:#a3a29a;--line:#3a3934;--ok:#5cc28f;--no:#ef8a6f;--sel:#26304a;--accent:#8aa8ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 system-ui,"Noto Sans Thai","Sarabun",sans-serif}
main{max-width:860px;margin:0 auto;padding:16px}
header{position:sticky;top:0;background:var(--bg);padding:12px 0;border-bottom:1px solid var(--line);z-index:2}
h1{font-size:20px;margin:0 0 4px}.muted{color:var(--muted);font-size:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:14px 0}
.card.done{border-color:var(--accent)}.lab{font-size:13px;color:var(--muted);margin:6px 0 2px}
.prompt{font-weight:600;white-space:pre-wrap;word-break:break-word}
.resp{white-space:pre-wrap;word-break:break-word;max-height:420px;overflow:auto;border:1px solid var(--line);border-radius:8px;padding:10px}
.btns{display:flex;gap:10px;margin-top:10px;flex-wrap:wrap}
button{font:inherit;padding:8px 14px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
button.on.usable{background:var(--ok);color:#fff;border-color:var(--ok)}button.on.not_usable{background:var(--no);color:#fff;border-color:var(--no)}
textarea{width:100%;min-height:120px;font:13px/1.4 ui-monospace,monospace;background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:8px}
</style></head><body><main>
<header><h1>อ่านแบบซ่อนที่มา (source-masked read) D3b</h1>
<div class="muted">ให้คะแนนทีละข้อ: <b>ใช้ได้</b> = รับคำตอบนี้เป็นคำตอบของผู้ช่วยต่อคำถามนี้ได้ โดยแก้ไม่เกินไม่กี่คำ. <b>ไม่ต้องตัดสินความถูกต้องของข้อเท็จจริง</b>.
<b>ใช้ไม่ได้</b> = นอกเรื่อง ปฏิเสธ ผิดภาษา วนซ้ำ ข้อความขยะ หรือถูกตัดกลางคัน/จบไม่เรียบร้อย.
ไม่ต้องเดาว่าคำตอบมาจากโมเดลไหน ให้คะแนนรอบเดียว ห้ามเปิดไฟล์ key.json.<br>
Usable = you would accept it as the assistant's reply with at most a few words edited. Factual accuracy is NOT judged. Not usable: off-topic,
refusal, wrong language, repeated loop, garbage text, or cut off / not ending properly. One pass; do not open key.json.</div>
<div><b id="prog">0 / 0</b> <button id="exp">Export answers</button></div></header>
<div id="list"></div>
<div class="card"><div class="lab">Export (copy this JSON if the download does not start; send it to the orchestrator)</div><textarea id="out" readonly></textarea></div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
/*EXPORT-BEGIN*/
function buildExport(pageId, answers, ids) {
  var out = {schema: "d3b-human-v1", page_id: pageId, answers: {}};
  ids.forEach(function (id) { if (answers[id] === "usable" || answers[id] === "not_usable") { out.answers[id] = answers[id]; } });
  out.n_answered = Object.keys(out.answers).length;
  return JSON.stringify(out);
}
/*EXPORT-END*/
(function () {
  var D = JSON.parse(document.getElementById("data").textContent);
  var KEY = "d3b-human-" + D.page_id, ans = {};
  try { ans = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { ans = {}; }
  var ids = D.items.map(function (it) { return it.id; });
  function save() { try { localStorage.setItem(KEY, JSON.stringify(ans)); } catch (e) {} }
  function prog() { var n = ids.filter(function (i) { return ans[i]; }).length; document.getElementById("prog").textContent = n + " / " + ids.length; }
  var list = document.getElementById("list");
  D.items.forEach(function (it, k) {
    var c = document.createElement("div"); c.className = "card"; c.id = "c-" + it.id;
    var h = document.createElement("div"); h.className = "lab"; h.textContent = "ข้อ " + (k + 1) + " / " + D.items.length + "  (" + it.id + ")";
    var p = document.createElement("div"); p.className = "prompt"; p.textContent = it.prompt;
    var l = document.createElement("div"); l.className = "lab"; l.textContent = "คำตอบ";
    var r = document.createElement("div"); r.className = "resp"; r.textContent = it.text;
    var b = document.createElement("div"); b.className = "btns";
    [["usable", "ใช้ได้ (usable)"], ["not_usable", "ใช้ไม่ได้ (not usable)"]].forEach(function (o) {
      var x = document.createElement("button"); x.className = o[0]; x.textContent = o[1];
      x.onclick = function () { ans[it.id] = o[0]; save(); paint(it.id); prog(); };
      b.appendChild(x);
    });
    [h, p, l, r, b].forEach(function (e) { c.appendChild(e); }); list.appendChild(c); paint(it.id);
  });
  function paint(id) {
    var c = document.getElementById("c-" + id); if (!c) return;
    c.classList.toggle("done", !!ans[id]);
    c.querySelectorAll("button").forEach(function (x) { x.classList.toggle("on", x.classList.contains(ans[id] || "-")); });
  }
  prog();
  document.getElementById("exp").onclick = function () {
    var s = buildExport(D.page_id, ans, ids);
    document.getElementById("out").value = s;
    if (JSON.parse(s).n_answered < ids.length && !confirm("Not all items are scored. Export anyway? (the scorer refuses incomplete answers)")) return;
    try { var a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([s], {type: "application/json"}));
          a.download = "d3b_human_answers.json"; document.body.appendChild(a); a.click(); a.remove(); } catch (e) {}
  };
})();
</script></body></html>
"""


def render_page(items, page_id):
    data = json.dumps(dict(page_id=page_id, items=items), ensure_ascii=False).replace("</", "<\\/")
    return PAGE.replace("__DATA__", data)


def cmd_build(out):
    v = jload(os.path.join(out, "verdict.json"))
    if v.get("deliverable_verdict") != "PENDING-HUMAN":
        print("human gate not applicable: deliverable", v.get("deliverable_verdict"), "- nothing built"); return 0
    import d3b_lib as B
    import ft_lib as L
    cell = v["human_cell"]
    sp = jload(os.path.join(out, "split.json"))
    kl = jload(os.path.join(out, "eval", cell, "q5_rp.json")); base = jload(os.path.join(out, "eval", "base", "q5_rp.json"))
    _, te = L.load_wangchan()
    items, key = make_items(cell, sp, kl, base, {i: te.Instruction.iloc[i] for i in sp["q5_d3b_idx"]}, B.HG["shuffle_seed"])
    hd = os.path.join(out, "human")
    old = os.path.join(hd, "key.json")
    if os.path.exists(old) and jload(old)["page_id"] != key["page_id"]:
        raise Pre("a different page already exists in " + hd + " (never overwrite a page the owner may be scoring)")
    html = render_page(items, key["page_id"])
    os.makedirs(hd, exist_ok=True)
    with open(os.path.join(hd, "page.html"), "w") as f:
        f.write(html)
    jdump(key, old)
    jdump(dict(page_id=key["page_id"], cell=cell, n_items=len(items), length_auc=key["length_auc"], page_sha256=sha(html), key_sha256=sha(json.dumps(key, sort_keys=True)),
               built=time.strftime("%F %T"), note="open page.html only; key.json must stay closed until scoring"), os.path.join(hd, "manifest.json"))
    print("built", os.path.join(hd, "page.html"), "cell", cell, "items", len(items)); return 0


def score_answers(key, ans):
    """Pure: validate an exported answers object against the key and count. Raises Pre on any structural problem."""
    if not isinstance(ans, dict) or ans.get("schema") != SCHEMA:
        raise Pre("answers schema is not " + SCHEMA)
    if ans.get("page_id") != key["page_id"]:
        raise Pre("answers belong to another page")
    a = ans.get("answers")
    if not isinstance(a, dict) or set(a) != set(key["items"]):
        missing = sorted(set(key["items"]) - set(a or {})); extra = sorted(set(a or {}) - set(key["items"]))
        raise Pre(f"answers incomplete or foreign: missing {missing[:10]} extra {extra[:10]}")
    if any(x not in LABELS for x in a.values()):
        raise Pre("answers must be 'usable' or 'not_usable'")
    cnt = {"kl": [0, 0, 0], "base": [0, 0, 0]}   # floored usable, n, raw usable
    over = 0
    for iid, it in key["items"].items():
        raw = a[iid] == "usable"; flagged = bool(it["loop"] or it["hit_limit"])
        cnt[it["src"]][0] += raw and not flagged; cnt[it["src"]][1] += 1; cnt[it["src"]][2] += raw
        over += raw and flagged
    return dict(kl_usable=cnt["kl"][0], n_kl=cnt["kl"][1], base_usable=cnt["base"][0], n_base=cnt["base"][1],
                kl_usable_raw=cnt["kl"][2], base_usable_raw=cnt["base"][2], detector_floor_overrides=over)


def cmd_score(out, answers_path):
    import d3b_lib as B
    hd = os.path.join(out, "human")
    key = jload(os.path.join(hd, "key.json")); raw = open(answers_path, "rb").read() if os.path.exists(answers_path) else None
    if raw is None:
        raise Pre("missing answers file " + answers_path)
    res_p = os.path.join(hd, "human_result.json")
    if os.path.exists(res_p):
        if jload(res_p)["answers_sha256"] == sha(raw):
            print("already scored (same answers)"); return 0
        raise Pre("already scored with different answers (one pass, no re-scoring)")
    try:
        ans = json.loads(raw)
    except ValueError as e:
        raise Pre("answers are not valid JSON: " + str(e))
    c = score_answers(key, ans)
    ok = B.human_pass(c["kl_usable"], c["base_usable"], c["n_kl"], c["n_base"])
    res = dict(cell=key["cell"], page_id=key["page_id"], **c, base_minus_kl=c["base_usable"] - c["kl_usable"], **{"pass": ok},
               length_auc=key.get("length_auc"), read="source-masked (not blind)",
               rule=B.HG["pass_rule"], answers_sha256=sha(raw), key_sha256=sha(json.dumps(key, sort_keys=True)), scored=time.strftime("%F %T"))
    jdump(res, res_p)
    print("human gate", "PASS" if ok else "FAIL", c); return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="d3b_human.py")
    ap.add_argument("--out", default=os.path.join(LINE, "results", "d3b"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    s = sub.add_parser("score"); s.add_argument("--answers", required=True)
    a = ap.parse_args(argv)
    return cmd_build(a.out) if a.cmd == "build" else cmd_score(a.out, a.answers)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Pre as e:
        print("precondition:", e, file=sys.stderr); sys.exit(3)
