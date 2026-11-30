"""
state_view.py - reads the files of one search folder and turns them into the table the leaderboard and the supervisor use.

A search folder S looks like:   S/events.jsonl  S/budget.json  S/runs/run_001/{config,result,cost}.json  S/work/  S/forecast.json
Used by orchestrator.py (to give the Supervisor the leaderboard) and server.py (to feed the page).
"""
import difflib
import json
import os
import re
import time

import run_contract

PNG_RELATIVE = re.compile(r"^(analyses/[A-Za-z0-9_\-]{1,60}/[A-Za-z0-9_\-\.]{1,80}\.png|runs/run_\d{3}/(?:plots|nn)/[A-Za-z0-9_\-\.]{1,80}\.png)$")
SCRIPT_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,60}\.py$")


def _read_json(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def _epoch_rows(folder):
    """The epoch lines of one run (learning curve and metrics for the page)."""
    rows = []
    try:
        for line in open(os.path.join(folder, "metrics.jsonl")):
            row = json.loads(line)
            rows.append({k: row.get(k) for k in ("epoch", "train_loss", "val_acc", "imit_acc", "balanced_acc", "macro_f1", "recall_per_class")})
    except (OSError, ValueError, AttributeError):
        pass
    return rows


def load_runs(runs_dir):
    """One row per run, oldest first. 'score' = accuracy on the held-out staining group (the imitation hospital), the
    number the team optimises; 'val_acc' = ordinary validation accuracy. Failed runs have score None, and so have
    runs that finished but broke the run contract (status "invalid": numbers missing, see run_contract.py) - the score is NEVER
    replaced by the ordinary validation accuracy. Runs that hold out a different staining group are marked comparable=False
    (their number answers 'is the gap stable?', it cannot beat the others)."""
    rows, reference_holdout = [], None
    if not os.path.isdir(runs_dir):
        return rows
    for name in sorted(n for n in os.listdir(runs_dir) if n.startswith("run_")):
        folder = os.path.join(runs_dir, name)
        result, config, cost = (_read_json(os.path.join(folder, f)) for f in ("result.json", "config.json", "cost.json"))
        result = result or {}
        failed = result.get("status") not in (None, "finished")
        problems = run_contract.check_run(folder) if result.get("status") == "finished" else []
        invalid = bool(problems)
        holdout = (config or {}).get("holdout_rank", [0])
        holdout = holdout if isinstance(holdout, list) else [holdout]     # scripts write 0 or [0]; both mean the same group
        if reference_holdout is None:
            reference_holdout = holdout            # the first run fixes which staining group is "the" imitation hospital
        rows.append({
            "holdout": holdout, "comparable": holdout == reference_holdout,   # a run on another held-out group is a check, not a rival
            "run": name, "status": "invalid" if invalid else result.get("status", "running"), "contract_problems": problems,
            "hypothesis": result.get("hypothesis") or (config or {}).get("hypothesis", ""),
            "what_changed": result.get("what_changed", ""),
            "val_acc": result.get("final_val_acc") if not failed else None,
            "imit_acc": result.get("imit_acc") if not (failed or invalid) else None,
            "score": result.get("imit_acc") if not (failed or invalid) else None,
            "curve": _epoch_rows(folder), "confusion": (_read_json(os.path.join(folder, "confusion.json")) or {}).get("matrix"),
            "seconds": result.get("seconds"), "n_params": result.get("n_params"),
            "usd": (cost or {}).get("usd", 0.0), "config": config or {},
        })
    return rows


def best_run(rows):
    scored = [r for r in rows if r["score"] is not None and r["comparable"]]
    return max(scored, key=lambda r: r["score"]) if scored else None


def choose_handover(rows):
    """The model that goes to the exam: the run with the best accuracy on the held-out staining group (the search's stand-in for a
    new hospital) - never the best ordinary validation. Runs without valid numbers cannot be chosen.
    Returns (row or None, the Supervisor's plain-language note saying which run and why)."""
    best = best_run(rows)
    if best is None:
        return None, "No run has valid numbers for the held-out staining group, so no model can be handed over."
    lines = [f"Handing over {best['run']}: {best['score']:.1%} on the held-out staining group (the stand-in for a new hospital), "
             f"ordinary validation {best['val_acc']:.1%}. The choice is made by the held-out-group number, not by ordinary validation."]
    for row in rows:
        if row["run"] == best["run"]:
            continue
        if row["status"] in ("failed", "running"):
            lines.append(f"{row['run']}: {row['status']}, cannot be chosen.")
        elif row["status"] == "invalid":
            lines.append(f"{row['run']}: numbers missing ({'; '.join(row['contract_problems'])[:140]}), cannot be chosen.")
        elif not row["comparable"]:
            lines.append(f"{row['run']}: held out a different staining group (a check, not a rival), not chosen.")
        else:
            why = "lower on the held-out group" + (", although its ordinary validation is higher" if (row["val_acc"] or 0) > (best["val_acc"] or 0) else "")
            lines.append(f"{row['run']}: {row['score']:.1%} held-out group, validation {row['val_acc']:.1%}; not chosen ({why}).")
    return best, " ".join(lines)


def safe_png_path(search_dir, relative):
    """Absolute path of a PNG the page may show, or None. ONLY analyses/<name>/<file>.png and runs/run_NNN/plots/<file>.png inside the
    search folder; the name pattern, the real (link-resolved) location and the file type are all checked."""
    if not isinstance(relative, str) or ".." in relative or not PNG_RELATIVE.match(relative):
        return None
    root = os.path.realpath(search_dir)
    path = os.path.realpath(os.path.join(root, relative))
    allowed_root = os.path.join(root, relative.split("/")[0])
    if not path.startswith(allowed_root + os.sep) or not os.path.isfile(path) or not path.endswith(".png"):
        return None
    return path


def read_file_version(search_dir, name, version=None):
    """Text of one version of a script the Researcher wrote (kept in work/_versions/), plus a unified diff against the previous
    version of the same file. Limited to work/_versions/ and to plain script names. Returns None if unknown."""
    if not isinstance(name, str) or not SCRIPT_NAME.match(name):
        return None
    folder = os.path.realpath(os.path.join(search_dir, "work", "_versions"))
    numbers = sorted(int(n.rsplit(".", 1)[1]) for n in (os.listdir(folder) if os.path.isdir(folder) else [])
                     if n.startswith(name + ".") and n.rsplit(".", 1)[1].isdigit())
    if not numbers:
        return None
    version = numbers[-1] if version in (None, "latest") else int(version)
    if version not in numbers:
        return None
    read = lambda v: open(os.path.join(folder, f"{name}.{v}"), errors="replace").read()
    text = read(version)
    diff = ""
    if version - 1 in numbers:
        diff = "\n".join(difflib.unified_diff(read(version - 1).splitlines(), text.splitlines(), f"{name} v{version - 1}", f"{name} v{version}", lineterm="", n=2))
    return {"name": name, "version": version, "versions": numbers, "text": text, "diff": diff}


def _gallery(search_dir, events):
    """Every picture the page can show, newest first: analysis figures and run plots, with the Researcher's one-line caption, and whether the
    Researcher actually LOOKED at it (a `looked_at` event) or it was only made for the audience."""
    looked = {(e["payload"].get("analysis"), f) for e in events if e["kind"] == "looked_at" for f in e["payload"].get("files", [])}
    items = []
    sources = []
    analyses = os.path.join(search_dir, "analyses")
    for folder in sorted(os.listdir(analyses)) if os.path.isdir(analyses) else []:
        sources.append(("analysis", folder, os.path.join(analyses, folder), f"analyses/{folder}", _read_json(os.path.join(analyses, folder, "analysis.json")) or {}))
    runs = os.path.join(search_dir, "runs")
    for run in sorted(n for n in (os.listdir(runs) if os.path.isdir(runs) else []) if n.startswith("run_")):
        sources.append(("run", run, os.path.join(runs, run, "plots"), f"runs/{run}/plots", {}))
    for kind, name, folder, relative, record in sources:
        if not os.path.isdir(folder):
            continue
        captions = _read_json(os.path.join(folder, "captions.json")) or {}
        for file in sorted(f for f in os.listdir(folder) if f.endswith(".png")):
            if safe_png_path(search_dir, f"{relative}/{file}") is None:
                continue
            items.append({"kind": kind, "name": name, "file": file, "rel": f"{relative}/{file}",
                          "caption": captions.get(file) or (record.get("caption") if kind == "analysis" else "") or "",
                          "mtime": os.path.getmtime(os.path.join(folder, file)), "seen": (name, file) in looked})
    return sorted(items, key=lambda i: -i["mtime"])


CARD_PIC_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,60}\.(svg|png)$")


def safe_card_picture_path(search_dir, name):
    """File of a Communicator picture (S/communicator/<name>.svg|png) or None. Plain names only, real location checked."""
    if not isinstance(name, str) or not CARD_PIC_NAME.match(name):
        return None
    root = os.path.realpath(os.path.join(search_dir, "communicator"))
    path = os.path.realpath(os.path.join(root, name))
    return path if os.path.dirname(path) == root and os.path.isfile(path) else None


def read_cards(search_dir):
    """The Communicator's cards (S/communicator.jsonl), oldest first, each with the url of its picture (+ file time, so live pictures reload)."""
    cards = []
    try:
        lines = open(os.path.join(search_dir, "communicator.jsonl"), encoding="utf-8").read().splitlines()
    except OSError:
        return cards
    for line in lines:
        try:
            card = json.loads(line)
        except ValueError:
            continue
        pic = card.get("pic")
        path = safe_card_picture_path(search_dir, pic["name"]) if pic else None
        card["pic_url"] = f"/api/cpic?name={pic['name']}&v={int(os.path.getmtime(path) * 1000)}" if path else None
        cards.append(card)
    return cards


def network_look(search_dir):
    """The newest look into a network (runs/run_NNN/nn/live.json, written by frame/speedrun.py): {"run", ...} or None."""
    root = os.path.join(search_dir, "runs")
    for name in sorted(os.listdir(root) if os.path.isdir(root) else [], reverse=True):
        look = _read_json(os.path.join(root, name, "nn", "live.json"))
        if look:
            return {"run": name, **look, "blueprint": _read_json(os.path.join(root, name, "blueprint.json")), "config": _read_json(os.path.join(root, name, "config.json"))}
    return None


def read_show(search_dir, last=40):
    """The newest lines of the live show (S/show.jsonl, written by show.py)."""
    beats = []
    try:
        for line in open(os.path.join(search_dir, "show.jsonl"), encoding="utf-8"):
            beats.append(json.loads(line))
    except (OSError, ValueError):
        pass
    return beats[-last:]


def live_epochs(runs_dir):
    """Epochs of the runs that are training right now (events only arrive when a run has ended)."""
    out = {}
    for name in sorted(os.listdir(runs_dir)) if os.path.isdir(runs_dir) else []:
        folder = os.path.join(runs_dir, name)
        if not re.match(r"^run_\d{3}$", name) or os.path.exists(os.path.join(folder, "result.json")):
            continue
        rows = []
        try:
            for line in open(os.path.join(folder, "metrics.jsonl")):
                rows.append(json.loads(line))
        except (OSError, ValueError):                      # no epoch yet, or a half-written last line
            pass
        out[name] = [{k: r.get(k) for k in ("epoch", "val_acc", "imit_acc", "train_loss", "balanced_acc", "macro_f1")} for r in rows]
    return out


def read_state(search_dir):
    """Everything the page needs in one dict."""
    from frame import events
    return {"events": events.read_events(os.path.join(search_dir, "events.jsonl")),
            "budget": _read_json(os.path.join(search_dir, "budget.json")),
            "runs": load_runs(os.path.join(search_dir, "runs")),
            "cards": read_cards(search_dir), "communicator_cost": _read_json(os.path.join(search_dir, "communicator_cost.json")),
            "gallery": _gallery(search_dir, events.read_events(os.path.join(search_dir, "events.jsonl"))),
            "wrong_tiles": {run[2:-5]: _read_json(os.path.join(search_dir, "communicator", run)) for run in
                            (sorted(os.listdir(os.path.join(search_dir, "communicator"))) if os.path.isdir(os.path.join(search_dir, "communicator")) else [])
                            if re.match(r"^w_run_\d{3}\.json$", run)},
            "display": _read_json(os.path.join(search_dir, "display.json")), "nn": network_look(search_dir),
            "finale": _read_json(os.path.join(search_dir, "finale.json")), "meta": _read_json(os.path.join(search_dir, "meta.json")),
            "cost": _read_json(os.path.join(search_dir, "cost.json")), "show_cost": _read_json(os.path.join(search_dir, "show_cost.json")),
            "intro": _read_json(os.path.join(search_dir, "intro.json")),
            "show": read_show(search_dir), "live": _read_json(os.path.join(search_dir, "live.json")), "team": _read_json(os.path.join(search_dir, "team.json")),
            "live_epochs": live_epochs(os.path.join(search_dir, "runs")), "now": time.time(),
            "forecast": _read_json(os.path.join(search_dir, "forecast.json")),
            "exam_result": _read_json(os.path.join(search_dir, "EXAM_RESULT.json"))}
