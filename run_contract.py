"""
run_contract.py - what a finished training run MUST have written, and the check that enforces it.

Why it exists: in the first real API run the Researcher's script put its numbers into the wrong fields, the page showed
"0.0 %" for the run, and the leaderboard could not rank it. Now every run folder is checked right after the run; the
Researcher is told EXACTLY which fields are missing and gets one retry per round to fix its script.

The contract (plain words):
 - result.json   must hold: status "finished", best_val_acc, final_val_acc (ordinary validation accuracy) and
                 imit_acc (accuracy on the held-out staining group = the stand-in for a new hospital). All three are
                 numbers between 0 and 1. n_params is a single whole number (or null) - NOT a place for other numbers.
 - metrics.jsonl one line per epoch with: epoch, val_acc and imit_acc (numbers between 0 and 1); train_loss and seconds are welcome.
 - config.json   must exist.
Both accuracy numbers are required because the search is judged on the held-out staining group, while ordinary validation
only shows whether training worked at all. frame/run_logger.py writes all of this correctly if you pass imit_acc.

Also here: time_report(), the facts about time that the Researcher is told after each run (so it can see that a script
spent its whole limit on set-up). The limits themselves are never changed here; --time-limit stays the single knob.
"""
import json
import os

CONTRACT_TEXT = (
    "RUN CONTRACT (checked after every run). result.json must contain: status='finished', best_val_acc, final_val_acc "
    "(ordinary validation accuracy) and imit_acc (accuracy on the held-out staining group), all numbers between 0 and 1; "
    "n_params must be one whole number or null. metrics.jsonl needs one line per epoch with epoch, val_acc and imit_acc "
    "(numbers 0-1). config.json must exist. BOTH accuracy numbers are required: a run without imit_acc cannot be ranked "
    "or handed over. frame.run_logger.RunLogger does this for you: logger.epoch(epoch, loss, val_acc, imit_acc=...) and "
    "logger.finish(n_params). EXPECTED (not checked): plots/ in the run folder with at least a confusion matrix PNG on the held-out staining group, "
    "and the script accepts --seed N (default 0). OPTIONAL files the live page draws pictures from: confusion.json and wrong_tiles.json in the run folder "
    "(frame.viz.save_confusion_json(run_dir, y_true, y_predicted) and frame.viz.save_wrong_tiles_json(run_dir, tile_index, y_true, y_predicted) "
    "for the held-out group's tiles)."
)


def _is_fraction(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0.0 <= value <= 1.0


def _read_json(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def check_run(run_dir):
    """List of plain-language problems with a run folder; an empty list = the run keeps the contract."""
    problems = []
    result = _read_json(os.path.join(run_dir, "result.json"))
    if not isinstance(result, dict):
        return ["result.json is missing or not valid JSON"]
    if result.get("status") != "finished":
        return [f"status is {result.get('status')!r}, not 'finished'"]
    for field, what in (("best_val_acc", "best ordinary validation accuracy"),
                        ("final_val_acc", "ordinary validation accuracy after the last epoch"),
                        ("imit_acc", "accuracy on the held-out staining group")):
        if field not in result or result[field] is None:
            problems.append(f"result.json has no {field} ({what})")
        elif not _is_fraction(result[field]):
            problems.append(f"result.json {field} must be a number between 0 and 1, got {str(result[field])[:60]}")
    n_params = result.get("n_params")
    if n_params is not None and (not isinstance(n_params, int) or isinstance(n_params, bool)):
        problems.append("result.json n_params must be one whole number (or null); other numbers belong in their own fields, not inside n_params")
    if not os.path.exists(os.path.join(run_dir, "config.json")):
        problems.append("config.json is missing")
    epoch_rows = []
    try:
        for line in open(os.path.join(run_dir, "metrics.jsonl")):
            row = json.loads(line) if line.strip() else None
            if isinstance(row, dict) and "epoch" in row:
                epoch_rows.append(row)
    except (OSError, ValueError):
        problems.append("metrics.jsonl is missing or has a line that is not valid JSON")
        return problems
    if not epoch_rows:
        problems.append("metrics.jsonl has no epoch line (each line needs epoch, val_acc, imit_acc)")
    for row in epoch_rows:
        missing = [f for f in ("val_acc", "imit_acc") if not _is_fraction(row.get(f))]
        if missing:
            problems.append(f"metrics.jsonl epoch {row.get('epoch')} lacks a valid {' and '.join(missing)} (numbers 0-1)")
            break
    return problems


def time_report(run_dir, result, time_limit, seconds_left_in_budget):
    """Facts about time for the Researcher: how much of the limit was used and how many epochs fitted in."""
    epochs, first_epoch_at = 0, None
    try:
        for line in open(os.path.join(run_dir, "metrics.jsonl")):
            row = json.loads(line) if line.strip() else {}
            if isinstance(row, dict) and "epoch" in row:
                epochs += 1
                first_epoch_at = first_epoch_at if first_epoch_at is not None else row.get("seconds")
    except (OSError, ValueError):
        pass
    return {"run_seconds": result.get("seconds"), "per_run_limit_seconds": time_limit,
            "epochs_completed": epochs, "seconds_until_first_epoch_was_logged": first_epoch_at,
            "budget_seconds_left_after_this_run": round(seconds_left_in_budget, 1)}
