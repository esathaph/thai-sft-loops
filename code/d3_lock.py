"""LOCAL-FT D3 lock helpers (no torch import, so the driver can call it in a second).
usage: python -I d3_lock.py check [PREREG]   -> exit 0 iff status FROZEN, locked_sha256 matches the locked blocks and every
                                               code_sha256 entry matches the file on disk; else prints why, exit 1
       python -I d3_lock.py sha  [PREREG]   -> prints the sha256 of the prereg file (logged in launch.log / verdict.json)
       python -I d3_lock.py locked [PREREG] -> prints locked_sha256 computed now (used to write the THRESHOLD-LOCK)
       python -I d3_lock.py code             -> prints the code_sha256 map computed now (used to write the FREEZE)"""
import os, sys, json, hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
LINE = os.path.normpath(os.path.join(HERE, ".."))
DEFAULT_PREREG = os.path.join(LINE, "prereg_d3.json")
LOCKED_BLOCKS = ["data", "frozen_draws", "self_distillation", "training", "generation", "quality_vector", "gates", "bootstrap",
                 "arm_status", "factor_test", "a_vs_d1", "outcome_labels", "kill_lines", "kill_lines_params", "neither_next_step",
                 "seed2", "env_drift", "d1_reference", "predictions_ours", "budget", "exit_codes"]
CODE_FILES = ["scripts/d3_lib.py", "scripts/d3_run.py", "scripts/d3_lock.py", "scripts/queue_d3.sh", "scripts/test_d3.py",
              "scripts/ft_lib.py", "prereg.json"]   # the last two are frozen D1 dependencies (imported / read), never edited


def sha_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def list_sha(xs):
    return hashlib.sha256(json.dumps([int(x) for x in xs]).encode()).hexdigest()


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
    return why


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    pre = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_PREREG
    if cmd == "check":
        why = lockcheck(json.load(open(pre)))
        print("lockcheck OK" if not why else "lockcheck FAIL: " + "; ".join(why))
        sys.exit(0 if not why else 1)
    if cmd == "sha":
        print(sha_file(pre)); sys.exit(0)
    if cmd == "locked":
        print(locked_sha(json.load(open(pre)))); sys.exit(0)
    if cmd == "code":
        print(json.dumps(code_sha(), indent=1)); sys.exit(0)
    print(__doc__); sys.exit(2)
