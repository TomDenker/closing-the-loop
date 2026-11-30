"""
ledger.py - the budget ledger: ONE json file that says how many seconds and dollars are spent.

File layout (budget.json):
  {"total_seconds": 3600, "spent_seconds": 0, "total_usd": 20.0, "spent_usd": 0.0}
Training seconds are added by runner.py after every run; dollars (model calls) are added by
whoever makes the calls, with add_usd(). Everything that wants to start work asks remaining() first.
"""
import json
import os
import tempfile


def create(path, total_seconds, total_usd):
    _write(path, {"total_seconds": float(total_seconds), "spent_seconds": 0.0,
                  "total_usd": float(total_usd), "spent_usd": 0.0})


def read(path):
    with open(path) as handle:
        return json.load(handle)


def remaining(path):
    """Return (seconds_left, usd_left); never negative."""
    ledger = read(path)
    return (max(0.0, ledger["total_seconds"] - ledger["spent_seconds"]),
            max(0.0, ledger["total_usd"] - ledger["spent_usd"]))


def add_seconds(path, seconds):
    ledger = read(path)
    ledger["spent_seconds"] = round(ledger["spent_seconds"] + seconds, 2)
    _write(path, ledger)


def add_usd(path, usd):
    ledger = read(path)
    ledger["spent_usd"] = round(ledger["spent_usd"] + usd, 4)
    _write(path, ledger)


def _write(path, ledger):
    # write to a temporary file first, then swap: a reader never sees a half-written file
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    handle, tmp_path = tempfile.mkstemp(dir=directory, suffix=".tmp")
    with os.fdopen(handle, "w") as tmp:
        json.dump(ledger, tmp, indent=2)
    os.replace(tmp_path, path)
