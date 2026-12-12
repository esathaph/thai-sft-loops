"""LOCAL-FT D3c lock helpers (no torch import). Same contract as d3_lock.py / d3b_lock.py, own block/file lists; those are imported, not modified.
usage: python -I d3c_lock.py check [PREREG]   -> exit 0 iff status FROZEN, locked_sha256 matches, every code_sha256 entry matches, AND the
                                                 frozen D3b and D3 locks still check; else prints why, exit 1
       python -I d3c_lock.py locked [PREREG] | code"""
import os, sys, json, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d3_lock as K3
import d3b_lock as KB

LINE = K3.LINE
DEFAULT_PREREG = os.path.join(LINE, "prereg_d3c.json")
LOCKED_BLOCKS = ["reuse", "data", "frozen_draws", "arms", "training", "memory", "gates", "factor_test", "outcome_labels", "reported_no_rule",
                 "predictions_ours", "budget", "exit_codes"]
CODE_FILES = ["scripts/d3c_lib.py", "scripts/d3c_run.py", "scripts/d3c_lock.py", "scripts/queue_d3c.sh", "scripts/test_d3c.py",
              # frozen dependencies (imported / read, never edited): D3b, D3, D1
              "scripts/d3b_lib.py", "scripts/d3b_run.py", "scripts/d3b_lock.py", "scripts/test_d3b.py", "prereg_d3b.json",
              "scripts/d3_lib.py", "scripts/d3_run.py", "scripts/d3_lock.py", "scripts/ft_lib.py", "prereg_d3.json", "prereg.json"]
sha_file = K3.sha_file


def locked_sha(J):
    return hashlib.sha256(json.dumps({k: J[k] for k in LOCKED_BLOCKS}, sort_keys=True).encode()).hexdigest()


def code_sha():
    return {f: sha_file(os.path.join(LINE, f)) for f in CODE_FILES}


def lockcheck(J):
    why = []
    if not str(J.get("status", "")).startswith("FROZEN"):
        why.append("status not FROZEN")
    if J.get("locked_sha256") != locked_sha(J):
        why.append("locked blocks changed since THRESHOLD-LOCK")
    cs = J.get("code_sha256") or {}
    if not cs:
        why.append("no code_sha256")
    for f, h in cs.items():
        if sha_file(os.path.join(LINE, f)) != h:
            why.append("code changed: " + f)
    wb = KB.lockcheck(json.load(open(KB.DEFAULT_PREREG)))
    if wb:
        why.append("frozen D3b lock broken: " + "; ".join(wb))
    return why


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    pre = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_PREREG
    if cmd == "check":
        why = lockcheck(json.load(open(pre)))
        print("lockcheck OK" if not why else "lockcheck FAIL: " + "; ".join(why))
        sys.exit(0 if not why else 1)
    if cmd == "locked":
        print(locked_sha(json.load(open(pre)))); sys.exit(0)
    if cmd == "code":
        print(json.dumps(code_sha(), indent=1)); sys.exit(0)
    print(__doc__); sys.exit(2)
