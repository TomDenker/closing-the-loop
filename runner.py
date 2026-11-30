"""
runner.py - starts ANY training script the Researcher wrote, with a hard time limit and a budget ledger.

  python3 runner.py --script my_train.py --run-dir runs/run_007 --data data/research/pathmnist_trainval.npz \
                    --ledger budget.json --time-limit 120 --events events.jsonl

What it does, in plain steps:
 1. Refuses to start if script, run folder, data path or arguments point at exam data (incl. the exam folder outside the
    project, see exam_guard.py), if the script text mentions it, or if the ledger has no seconds left.
 2. Starts the script as a separate process:  python3 <script> --run-dir <dir> --data <path> [extra args].
    The process gets a copy of the environment WITHOUT anything that looks like a key or token.
 3. If the script runs longer than the time limit (or longer than the seconds left in the ledger),
    the whole process group is killed.
 4. Writes the run result: if the script did not write result.json (crash, kill), the runner writes one
    with status "failed" and the last lines of the script's output ("error_tail").
 5. Adds the used seconds to the ledger and logs run_started / run_finished to events.jsonl.
Exit code 0 = run finished, 1 = run failed, 2 = refused to start.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

from frame import events, ledger

SECRET_WORDS = ("KEY", "TOKEN", "SECRET", "PASSWORD")


from exam_guard import points_at_exam, refusal_reason  # noqa: E402,F401  (points_at_exam stays importable from here)

HERE = os.path.dirname(os.path.abspath(__file__))


def clean_environment():
    """Environment for the training process: no keys or tokens, but the project folder on the import path
    (so a script in a scratch folder can still `from frame.run_logger import RunLogger`)."""
    env = {k: v for k, v in os.environ.items() if not any(word in k.upper() for word in SECRET_WORDS)}
    env["PYTHONPATH"] = HERE + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def read_tail(path, n_lines=15):
    if not os.path.exists(path):
        return ""
    with open(path, errors="replace") as handle:
        return "".join(handle.readlines()[-n_lines:])


def best_val_from_metrics(run_dir):
    path = os.path.join(run_dir, "metrics.jsonl")
    best = None
    if os.path.exists(path):
        for line in open(path):
            try:
                best = max(best or 0.0, json.loads(line)["val_acc"])
            except (ValueError, KeyError, TypeError):
                pass
    return best


def run_script(script, run_dir, data, ledger_path, time_limit, events_path=None, extra_args=(), hypothesis=""):
    """Run one training script. Returns the result dict (status finished / failed / refused)."""
    reason = refusal_reason(script, run_dir, data, extra_args)
    if reason:
        return {"status": "refused", "error_tail": reason, "reason": reason}
    seconds_left, _ = ledger.remaining(ledger_path)
    if seconds_left <= 0:
        return {"status": "refused", "error_tail": "budget ledger has no seconds left"}
    limit = min(time_limit, seconds_left)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "stdout.log")
    run_name = os.path.basename(os.path.normpath(run_dir))
    if events_path:
        events.log_event(events_path, "runner", "run_started",
                         {"run": run_name, "script": os.path.basename(script), "time_limit_s": limit,
                          "hypothesis": hypothesis})
    started = time.time()
    status, killed = "finished", False
    with open(log_path, "w") as log:
        process = subprocess.Popen([sys.executable, script, "--run-dir", run_dir, "--data", data, *extra_args],
                                   stdout=log, stderr=subprocess.STDOUT, env=clean_environment(),
                                   start_new_session=True)
        try:
            process.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)       # kills the script AND anything it started
            process.wait()
            killed = True
    seconds = round(time.time() - started, 1)
    result_path = os.path.join(run_dir, "result.json")
    if killed or process.returncode != 0 or not os.path.exists(result_path):
        status = "failed"
        reason = f"killed after {limit:.0f} s time limit" if killed else f"exit code {process.returncode}"
        result = {"status": "failed", "reason": reason, "seconds": seconds,
                  "best_val_acc": best_val_from_metrics(run_dir), "hypothesis": hypothesis,
                  "error_tail": read_tail(log_path)}
        json.dump(result, open(result_path, "w"), indent=2)
    else:
        result = json.load(open(result_path))
        result["status"] = result.get("status", "finished")
    ledger.add_seconds(ledger_path, seconds)
    if events_path:
        metrics_path = os.path.join(run_dir, "metrics.jsonl")
        if os.path.exists(metrics_path):          # replay the epoch lines so the page can draw curves from events.jsonl alone
            for line in open(metrics_path):
                if line.strip():
                    events.log_event(events_path, "runner", "epoch", {"run": run_name, **json.loads(line)})
        events.log_event(events_path, "runner", "run_finished",
                         {"run": run_name, "status": status, "seconds": seconds,
                          "best_val_acc": result.get("best_val_acc"), "reason": result.get("reason")})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--script", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--time-limit", type=float, default=120, help="seconds, hard limit")
    parser.add_argument("--events", default=None)
    parser.add_argument("--hypothesis", default="")
    parser.add_argument("extra", nargs="*", help="extra arguments passed to the script (after --)")
    args = parser.parse_args()
    outcome = run_script(args.script, args.run_dir, args.data, args.ledger, args.time_limit,
                         args.events, args.extra, args.hypothesis)
    print(json.dumps({k: outcome.get(k) for k in ("status", "reason", "best_val_acc", "seconds")}))
    sys.exit({"finished": 0, "failed": 1}.get(outcome["status"], 2))
