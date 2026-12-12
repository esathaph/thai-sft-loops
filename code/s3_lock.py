"""LOCAL-FT S3 lock helpers (no torch import). Same contract as r1s1_lock.py / d3c_lock.py; those are imported, not modified.
usage: python -I s3_lock.py check [PREREG]   -> exit 0 iff status FROZEN, locked_sha256 matches, every code_sha256 entry matches, the four
                                                draw sha256 are set, AND the frozen R1S1 lock still checks; else prints why, exit 1
       python -I s3_lock.py locked [PREREG] | code"""
import os, sys, json, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d3_lock as K3
import r1s1_lock as K1

LINE = K3.LINE
DEFAULT_PREREG = os.path.join(LINE, "prereg_s3.json")
LOCKED_BLOCKS = ["reuse", "data", "copy", "frozen_draws", "screen", "axis", "drift", "s3a_rules", "steering", "arms_b", "s3b_rules",
                 "predictions", "power", "budget", "exit_codes"]
CODE_FILES = ["PREREG_S3_2026-11-16.md",           # the human text is hashed too (Fable should-fix 7)
              "scripts/s3_lib.py", "scripts/s3_run.py", "scripts/s3_verdict.py", "scripts/s3_power.py", "scripts/s3_lock.py",
              "scripts/queue_s3.sh", "scripts/test_s3.py", "s3/preview_split.json", "s3/power_s3a.json",
              # frozen dependencies (imported / read, never edited)
              "scripts/r1s1_lib.py", "prereg_r1s1.json", "scripts/r1s1_lock.py", "scripts/d3c_lib.py", "prereg_d3c.json", "scripts/d3b_lib.py",
              "scripts/d3b_run.py", "scripts/d3b_lock.py", "prereg_d3b.json", "scripts/d3_lib.py", "scripts/d3_run.py", "scripts/d3_lock.py",
              "scripts/ft_lib.py", "prereg_d3.json", "prereg.json"]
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
        if not os.path.exists(os.path.join(LINE, f)) or sha_file(os.path.join(LINE, f)) != h:
            why.append("code changed: " + f)
    for k in ("q5f_sha256", "dev_sha256", "copy_draws_sha256"):
        if not J.get("frozen_draws", {}).get(k):
            why.append(k + " not frozen")
    w1 = K1.lockcheck(json.load(open(K1.DEFAULT_PREREG)))
    if w1:
        why.append("frozen R1S1 lock broken: " + "; ".join(w1))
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
