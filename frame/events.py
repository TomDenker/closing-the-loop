"""
events.py - the ONE event-log format of the project (events.jsonl).

Every part of the system (local loop, runner, examiner, a later cloud adapter) appends
one JSON line per event to the same file; the web page reads only this file.

One line = {"ts": ISO time, "role": who, "kind": what happened, "payload": {...}}
Allowed roles: supervisor, researcher, examiner, runner, human, system
Allowed kinds: hypothesis, run_started, epoch, run_finished, note, decision, hint, forecast, exam
"""
import json
import os
import time

ROLES = {"supervisor", "researcher", "examiner", "runner", "human", "system"}
KINDS = {"hypothesis", "run_started", "epoch", "run_finished", "note", "decision", "hint", "forecast", "exam",
         "file_written", "tool_call", "analysis", "looked_at", "reasoning"}


def log_event(events_path, role, kind, payload=None):
    """Append one event. Raises ValueError for an unknown role or kind (keeps the page's input clean)."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}; allowed: {sorted(ROLES)}")
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; allowed: {sorted(KINDS)}")
    line = json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "role": role, "kind": kind,
                       "payload": payload or {}}, ensure_ascii=False) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(events_path)), exist_ok=True)
    # one O_APPEND write per line: safe when several processes append at the same time
    fd = os.open(events_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line.encode("utf-8"))
    finally:
        os.close(fd)


def read_events(events_path):
    """Return all events as a list of dicts (empty list if the file does not exist yet)."""
    if not os.path.exists(events_path):
        return []
    with open(events_path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
