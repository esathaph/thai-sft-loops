"""LOCAL-FT R1 Step 1b lock helpers (no torch import). Same contract as r1s1_lock.py (imported, not modified).
usage: python -I r1s1b_lock.py check [PREREG1B]  -> exit 0 iff prereg_r1s1b_code.json status FROZEN, its locked blocks match locked_sha256,
                                                    every code_sha256 entry matches the file on disk, AND the frozen R1S1 lock still checks
                                                    (which also checks the D3b/D3 locks); else prints why, exit 1
       python -I r1s1b_lock.py locked [PREREG1B] | code"""
import os, sys, json, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r1s1_lock as K1

LINE = K1.LINE
DEFAULT_PREREG = os.path.join(LINE, "prereg_r1s1b_code.json")
UNLOCKED = ("status", "locked_sha256", "code_sha256")
CODE_FILES = ["scripts/r1s1b_lib.py", "scripts/r1s1b_run.py", "scripts/r1s1b_lock.py", "scripts/queue_r1s1b.sh", "scripts/test_r1s1b.py",
              "STEP1B_IMPL_2026-11-16.md",
              # frozen parents (imported / read, never edited): the R1S1 prereg (text + json) and the R1S1 code the runner subclasses
              "PREREG_R1S1_2026-11-16.md", "prereg_r1s1.json", "scripts/r1s1_lib.py", "scripts/r1s1_run.py", "scripts/r1s1_lock.py"]
sha_file = K1.sha_file


def locked_sha(J):
    return hashlib.sha256(json.dumps({k: v for k, v in J.items() if k not in UNLOCKED}, sort_keys=True).encode()).hexdigest()


def code_sha():
    return {f: sha_file(os.path.join(LINE, f)) for f in CODE_FILES}


def lockcheck(J):
    why = []
    if not str(J.get("status", "")).startswith("FROZEN"):
        why.append("status not FROZEN")
    if J.get("locked_sha256") != locked_sha(J):
        why.append("locked blocks changed since the freeze")
    cs = J.get("code_sha256") or {}
    if not cs:
        why.append("no code_sha256")
    for f in CODE_FILES:
        if f not in cs:
            why.append("code_sha256 lacks " + f)
    for f, h in cs.items():
        if not os.path.exists(os.path.join(LINE, f)) or sha_file(os.path.join(LINE, f)) != h:
            why.append("code changed: " + f)
    w1 = K1.lockcheck(json.load(open(K1.DEFAULT_PREREG)))
    if w1:
        why.append("frozen R1S1 lock broken: " + "; ".join(w1))
    return why


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    pre = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_PREREG
    if cmd == "check":
        why = lockcheck(json.load(open(pre)))
        print("lockcheck1b OK" if not why else "lockcheck1b FAIL: " + "; ".join(why))
        sys.exit(0 if not why else 1)
    if cmd == "locked":
        print(locked_sha(json.load(open(pre)))); sys.exit(0)
    if cmd == "code":
        print(json.dumps(code_sha(), indent=1)); sys.exit(0)
    print(__doc__); sys.exit(2)
