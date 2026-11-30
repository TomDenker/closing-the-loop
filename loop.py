"""
loop.py - the AGENT LOOP. Each round: ask an agent for the next config, train it, log it, check the stop rule.

  python3 loop.py --dry-run --max-rounds 4 --run-time-limit 40 --runs-dir runs_dry   # no Claude call, built-in rule proposer
  python3 loop.py --max-rounds 8 --budget-min 60                                      # real: Claude proposes via `claude -p`

The agent sees ONLY training/validation numbers (what is in runs/log.jsonl). It cannot touch the test
set: this file never imports or calls final_test.py, and the only thing it executes is train.py.

Stop rule (any one): no validation gain of >= 0.2 percentage points in 3 rounds in a row,
OR the wall-clock budget is used up, OR the maximum number of rounds is reached.
"""
import argparse, json, os, re, subprocess, sys, tempfile, time

import space

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_GAIN = 0.002        # 0.2 percentage points of validation accuracy
PATIENCE = 3            # rounds in a row without such a gain
START_CONFIG = os.path.join(HERE, "configs", "baseline.json")


# ----------------------------------------------------------------------------
# EXTEND HERE: the one place where an agent is called.
# Swap this function for the Claude Agent SDK, or for several role agents
# (proposer + critic, see README "Extensions"). Contract: prompt text in,
# raw reply text out (it must contain the JSON object described in the prompt).
# ----------------------------------------------------------------------------
def propose_with_claude(prompt, model=None, timeout_s=240):
    command = ["claude", "-p", "--tools", "", "--disable-slash-commands", "--no-session-persistence",
               "--system-prompt", "You are the search agent of an AutoML experiment. Answer with one JSON object only, no other text."]
    if model:
        command += ["--model", model]
    # Run in an empty temp folder so no project files / CLAUDE.md are loaded; tools are switched off.
    with tempfile.TemporaryDirectory() as empty_dir:
        done = subprocess.run(command, input=prompt, capture_output=True, text=True, timeout=timeout_s, cwd=empty_dir)
    if done.returncode != 0:
        raise RuntimeError(f"claude CLI failed (exit {done.returncode}): {done.stderr[-500:] or done.stdout[-500:]}")
    return done.stdout


# ----------------------------------------------------------------------------
# Offline proposer for --dry-run: a fixed list of sensible moves, applied to the best config so far.
# ----------------------------------------------------------------------------
RULE_MOVES = [
    ({"aug_color": True}, "Colour augmentation mimics stain differences between hospitals, so it may help generalisation. Everything else stays the same."),
    ({"arch": "deeper_cnn"}, "A deeper network has more capacity for tissue texture. Same optimiser settings, so any change is due to the architecture."),
    ({"width": 64}, "Wider layers add capacity without extra depth; tests whether model size is the limit."),
    ({"lr": 0.006}, "Learning rate may be too low for this schedule; doubling it tests that cheaply."),
    ({"epochs": 10}, "Longer training; the curves may not have flattened yet."),
    ({"dropout": 0.2}, "A little dropout against over-fitting to the training hospital."),
    ({"arch": "resnet18_small", "lr": 0.002}, "ResNet-18 is the published reference architecture; try it with a moderate learning rate."),
]


def propose_rule_based(log):
    best = max(log, key=lambda r: r["val_acc"] or 0)["config"] if log else dict(space.DEFAULT_CONFIG)
    tried = [{k: v for k, v in r["config"].items() if k in space.SPACE} for r in log]
    for change, reason in RULE_MOVES:
        candidate = {**{k: v for k, v in best.items() if k in space.SPACE}, **change}
        if candidate not in tried:
            return candidate, reason
    candidate = {**{k: v for k, v in best.items() if k in space.SPACE}, "lr": round(best["lr"] * 0.5, 5)}
    return candidate, "All planned moves are used up; halving the learning rate of the best config as a last refinement."


# ----------------------------------------------------------------------------
# Prompt and reply handling
# ----------------------------------------------------------------------------
def history_text(log):
    if not log:
        return "(no rounds yet)"
    lines = []
    for r in log:
        cfg = {k: v for k, v in r["config"].items() if k in space.SPACE}
        lines.append(f"round {r['round']}: val_acc={r['val_acc']:.4f} val_auc={r['val_auc']:.4f} "
                     f"time={r['run_seconds']:.0f}s status={r['status']} config={json.dumps(cfg)}"
                     f"\n    reason given: {r['reason']}")
    return "\n".join(lines)


def build_prompt(log, remaining_min, run_limit_s, error=None):
    best = max((r["val_acc"] or 0) for r in log) if log else 0
    text = f"""You are the search agent of an AutoML experiment on PathMNIST (colorectal cancer histology tiles, 9 tissue classes).
Goal: find the config with the highest VALIDATION accuracy. The final test set comes from a different hospital and is hidden from you; do not try to guess it.
Each round you propose ONE config, it is trained, and you see the validation result next round.
Stop rule: the search ends after 3 rounds in a row without a validation gain of 0.2 percentage points, or when time runs out.
Time left: about {remaining_min:.0f} minutes. Every run is cut after {run_limit_s:.0f} seconds (status time_limit means it was cut, so fewer epochs or a smaller model is better then).
Best validation accuracy so far: {best:.4f}.

SEARCH SPACE (your config must stay inside it, give ALL keys):
{space.describe_space()}

HISTORY OF ALL EARLIER ROUNDS:
{history_text(log)}

Change a few things at a time so you can learn what helped. Reply with exactly one JSON object:
{{"config": {{...all keys...}}, "reason": "two sentences: what you change and why, in plain words"}}"""
    if error:
        text += f"\n\nYOUR PREVIOUS ANSWER WAS REJECTED: {error}\nPlease answer again with a valid JSON object."
    return text


def parse_reply(text):
    """Pull the JSON object out of the reply and validate it. Raises ValueError with a readable reason."""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("no JSON object found in the reply")
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError as err:
        raise ValueError(f"reply is not valid JSON: {err}")
    if not isinstance(obj, dict) or "config" not in obj:
        raise ValueError('JSON must look like {"config": {...}, "reason": "..."}')
    cfg = space.validate_config(obj["config"])      # raises ValueError if outside the search space
    reason = str(obj.get("reason", "")).strip()
    if not reason:
        raise ValueError('missing "reason"')
    return cfg, reason


def get_proposal(log, args, remaining_min):
    """One proposal, with the guard rail: a rejected answer is shown back to the model once."""
    if args.dry_run:
        cfg, reason = propose_rule_based(log)
        return space.validate_config(cfg), reason, "rule", []
    rejected, error = [], None
    for attempt in range(2):
        prompt = build_prompt(log, remaining_min, args.run_time_limit, error)
        try:
            cfg, reason = parse_reply(propose_with_claude(prompt, args.model))
            return cfg, reason, "claude", rejected
        except ValueError as err:                      # invalid answer -> tell the model and ask once more
            error = str(err)
            rejected.append(error)
            print(f"  proposal rejected: {error}", flush=True)
    cfg, reason = propose_rule_based(log)              # still invalid -> fall back, and say so in the log
    return space.validate_config(cfg), "FALLBACK (model answered invalid twice): " + reason, "fallback", rejected


# ----------------------------------------------------------------------------
# Bookkeeping
# ----------------------------------------------------------------------------
def read_log(path):
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path) if line.strip()]


def stop_reason(log, started, args):
    """Return a text if the search must stop now, else None."""
    best, stale = -1.0, 0
    for r in log:
        if r["val_acc"] is not None and r["val_acc"] >= best + MIN_GAIN:
            stale = 0
        else:
            stale += 1
        best = max(best, r["val_acc"] or 0)
    if stale >= PATIENCE and len(log) >= PATIENCE:
        return f"no validation gain of >= {MIN_GAIN*100:.1f} points in {PATIENCE} rounds in a row"
    if len(log) >= args.max_rounds:
        return f"maximum of {args.max_rounds} rounds reached"
    if (time.time() - started) / 60 >= args.budget_min:
        return f"time budget of {args.budget_min:.0f} minutes used up"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="no Claude call; built-in rule-based proposer")
    parser.add_argument("--runs-dir", default=os.path.join(HERE, "runs"))
    parser.add_argument("--max-rounds", type=int, default=10)
    parser.add_argument("--budget-min", type=float, default=60, help="wall-clock budget in minutes")
    parser.add_argument("--run-time-limit", type=float, default=300, help="seconds per training run")
    parser.add_argument("--model", default=None, help="Claude model name for `claude -p` (default: the CLI default)")
    args = parser.parse_args()

    os.makedirs(args.runs_dir, exist_ok=True)
    log_path = os.path.join(args.runs_dir, "log.jsonl")
    log, started = read_log(log_path), time.time()

    while True:
        why = stop_reason(log, started, args)
        if why:
            print(f"STOP: {why}")
            break
        n = len(log) + 1
        remaining_min = args.budget_min - (time.time() - started) / 60
        t0 = time.time()
        print(f"--- round {n} ({remaining_min:.0f} min left)", flush=True)
        if n == 1:
            cfg, reason, source, rejected = json.load(open(START_CONFIG)), "Fixed starting point: the baseline config.", "start", []
        else:
            cfg, reason, source, rejected = get_proposal(log, args, remaining_min)
        proposal_s = time.time() - t0
        cfg["time_limit_s"] = min(args.run_time_limit, max(20, remaining_min * 60))   # agent cannot change this
        cfg = space.validate_config(cfg)
        print(f"  [{source}] {reason}", flush=True)

        run_id = f"r{n:02d}"
        cfg_file = os.path.join(args.runs_dir, f"{run_id}_proposed.json")
        json.dump(cfg, open(cfg_file, "w"), indent=2)
        done = subprocess.run([sys.executable, os.path.join(HERE, "train.py"), cfg_file, "--id", run_id,
                               "--runs-dir", args.runs_dir], capture_output=True, text=True)
        metrics_file = os.path.join(args.runs_dir, run_id, "metrics.json")
        if done.returncode != 0 or not os.path.exists(metrics_file):
            print("  training failed:", done.stderr[-400:])
            entry = {"val_acc": None, "val_auc": None, "best_epoch": None, "run_seconds": time.time() - t0, "status": "failed"}
        else:
            m = json.load(open(metrics_file))
            best_i = m["best_epoch"] - 1
            entry = {"val_acc": m["best_val_acc"], "val_auc": m["val_auc"][best_i], "best_epoch": m["best_epoch"],
                     "run_seconds": m["run_seconds"], "status": m["status"], "n_params": m["n_params"]}
        entry.update({"round": n, "run_id": run_id, "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "config": cfg, "reason": reason,
                      "source": source, "rejected_proposals": rejected, "proposal_seconds": round(proposal_s, 1),
                      "round_seconds": round(time.time() - t0, 1)})
        if entry["val_acc"] is None:
            entry["val_acc"], entry["val_auc"] = 0.0, 0.0      # a failed run counts as "no gain"
        with open(log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        log.append(entry)
        print(f"  val acc {entry['val_acc']:.4f}  auc {entry['val_auc']:.4f}  ({entry['round_seconds']} s round, "
              f"{entry['proposal_seconds']} s for the proposal)", flush=True)
    best = max(log, key=lambda r: r["val_acc"])
    print(f"BEST by validation: round {best['round']} ({best['run_id']}) val acc {best['val_acc']:.4f}")
    print(f"Next: python3 final_test.py --runs-dir {args.runs_dir}   (the one and only test-set evaluation)")


if __name__ == "__main__":
    main()
