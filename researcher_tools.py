"""
researcher_tools.py - the ONLY four things the Researcher may do (for the dry brain and the API brain alike):

  write_file(filename, content)   write a python file into the Researcher's scratch folder (the "work folder"); every version is kept
  start_run(script, hypothesis, what_changed, repeat=False)   start one training run of a script from the work folder, through runner.py;
                                  repeat=True runs the same script a second time with seed 1 (the cheapest way to see the run-to-run spread)
  run_analysis(script, name, caption, show=[])   run a short ANALYSIS script (research data only, hard limit 45 s, no training); it prints a
                                  text summary and may save PNG figures; up to 2 of them can be handed back to the Researcher as pictures
  read_metrics(run)               read the per-epoch metrics and the result of a finished run

Every call is logged as a `tool_call` event (tool, target, seconds) and every written file as a `file_written` event, so the page can show
what the Researcher actually did and wrote.

No shell, no other path, no other file type. Every input is validated BEFORE anything happens; a refused input
raises ToolInputError, which the API brain returns to the model as an error message.
Rules: plain file names (letters, digits, _ and -, ending .py), no folders, no ".."; content size limit; nothing that
names the exam folder or exam arrays (also checked again by runner.py); at most `max_runs_per_round` runs per round.
"""
import base64
import difflib
import io
import json
import os
import re
import signal
import subprocess
import sys
import time

import exam_guard
import run_contract
import runner
from frame import events, ledger

FILENAME_PATTERN = re.compile(r"^[A-Za-z0-9_\-]{1,60}\.py$")
ANALYSIS_NAME_PATTERN = re.compile(r"^[a-z0-9_]{1,40}$")
PNG_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_\-\.]{1,80}\.png$")
ANALYSIS_TIME_LIMIT = 45            # seconds, hard limit of one analysis script
ANALYSIS_TEXT_CAP = 3500            # characters of printed output handed back to the Researcher
PICTURE_LONGEST_SIDE = 768          # pixels; pictures handed to the model are downscaled to this
RUN_PATTERN = re.compile(r"^run_\d{3}$")
MAX_FILE_BYTES = 60_000


class ToolInputError(ValueError):
    """The tool input was refused (wrong shape, path outside the work folder, exam folder, limit reached)."""


class ResearcherTools:
    def __init__(self, work_dir, runs_dir, data_path, ledger_path, events_path, time_limit, max_runs_per_round=3,
                 analyses_dir=None, groups_file=None, max_analyses_per_round=6):
        self.work_dir, self.runs_dir = os.path.realpath(work_dir), os.path.realpath(runs_dir)
        self.analyses_dir = os.path.realpath(analyses_dir or os.path.join(os.path.dirname(self.work_dir), "analyses"))
        self.versions_dir = os.path.join(self.work_dir, "_versions")
        self.data_path, self.ledger_path, self.events_path = data_path, ledger_path, events_path
        self.groups_file = groups_file or os.path.join(self.work_dir, "explore", "stain_groups.npz")
        self.time_limit, self.max_runs_per_round = time_limit, max_runs_per_round
        self.max_analyses_per_round = max_analyses_per_round
        self.runs_this_round, self.analyses_this_round, self.round = 0, 0, 0
        self.contract_retries_left = 1
        for folder in (self.work_dir, self.runs_dir, self.analyses_dir, self.versions_dir):
            os.makedirs(folder, exist_ok=True)

    def new_round(self, round_number=None):
        self.runs_this_round = 0
        self.analyses_this_round = 0
        self.contract_retries_left = 1             # one retry per round after a run that broke the run contract
        if round_number is not None:
            self.round = round_number

    def _log_call(self, tool, target, started, ok=True, note=""):
        """One compact line per tool call for the page: which tool, on what, how long."""
        events.log_event(self.events_path, "researcher", "tool_call",
                         {"round": self.round, "tool": tool, "target": str(target)[:80], "seconds": round(time.time() - started, 1),
                          "ok": ok, "note": str(note)[:160]})

    # --- helpers -----------------------------------------------------------------
    def _work_path(self, filename):
        if not isinstance(filename, str) or not FILENAME_PATTERN.match(filename):
            raise ToolInputError("filename must be a plain name like 'train_v2.py' (letters, digits, _ or -, ending .py; no folders)")
        path = os.path.realpath(os.path.join(self.work_dir, filename))
        if os.path.dirname(path) != self.work_dir:
            raise ToolInputError("path leaves the work folder")
        if exam_guard.inside_exam_dir(path):
            raise ToolInputError("path points into the exam folder")
        return path

    def next_run_name(self):
        numbers = [int(n[4:]) for n in os.listdir(self.runs_dir) if RUN_PATTERN.match(n)]
        return f"run_{(max(numbers) + 1 if numbers else 1):03d}"

    # --- tool 1: write_file --------------------------------------------------------
    def write_file(self, filename, content):
        started = time.time()
        try:
            path = self._work_path(filename)
            if not isinstance(content, str) or len(content.encode("utf-8")) > MAX_FILE_BYTES:
                raise ToolInputError(f"content must be text of at most {MAX_FILE_BYTES} bytes")
            word = exam_guard.script_mentions_exam_text(content)
            if word:
                raise ToolInputError(f"content mentions {word!r}: the exam folder and exam arrays are off limits")
        except ToolInputError as error:
            self._log_call("write_file", filename, started, ok=False, note=error)
            raise
        previous = open(path).read() if os.path.exists(path) else None
        with open(path, "w") as handle:
            handle.write(content)
        version = 1 + len([n for n in os.listdir(self.versions_dir) if n.startswith(filename + ".")])
        with open(os.path.join(self.versions_dir, f"{filename}.{version}"), "w") as handle:      # every version stays readable
            handle.write(content)
        added = removed = 0
        changed = []
        if previous is not None:
            for line in difflib.unified_diff(previous.splitlines(), content.splitlines(), lineterm="", n=0):
                if line.startswith("+") and not line.startswith("+++"):
                    added += 1
                    changed.append(line[1:].strip())
                elif line.startswith("-") and not line.startswith("---"):
                    removed += 1
        else:
            added = len(content.splitlines())
        summary = (f"new file, {added} lines" if previous is None else f"+{added} -{removed} lines vs version {version - 1}")
        events.log_event(self.events_path, "researcher", "file_written",
                         {"round": self.round, "file": filename, "version": version, "bytes": len(content.encode("utf-8")),
                          "lines": len(content.splitlines()), "added": added, "removed": removed, "summary": summary,
                          "changed_preview": [c for c in changed if c][:3]})
        self._log_call("write_file", filename, started, note=summary)
        return f"wrote {filename} ({len(content)} characters, version {version}, {summary})"

    # --- tool 2: start_run ----------------------------------------------------------
    def start_run(self, script, hypothesis, what_changed, round_number=None, repeat=False):
        started = time.time()
        if round_number is not None:
            self.round = round_number
        try:
            first = self._start_one(script, hypothesis, what_changed, extra_args=())
            if repeat and first.get("status") in ("finished", "failed") and self.runs_this_round < self.max_runs_per_round:
                second = self._start_one(script, hypothesis + f" [repeat of {first['run']}, seed 1]",
                                         f"same script as {first['run']}, second seed (measures the run-to-run spread)", extra_args=("--seed", "1"))
                first["repeat_result"] = second
        except ToolInputError as error:
            self._log_call("start_run", script, started, ok=False, note=error)
            raise
        self._log_call("start_run", script, started, ok=first.get("status") == "finished",
                       note=first["run"] + (" +repeat " + first["repeat_result"]["run"] if first.get("repeat_result") else ""))
        return first

    def _start_one(self, script, hypothesis, what_changed, extra_args):
        path = self._work_path(script)
        if not os.path.exists(path):
            raise ToolInputError(f"{script} does not exist in the work folder; write it first")
        if not isinstance(hypothesis, str) or not hypothesis.strip() or len(hypothesis) > 450:
            raise ToolInputError("hypothesis must be one sentence (1-400 characters)")
        if not isinstance(what_changed, str) or len(what_changed) > 450:
            raise ToolInputError("what_changed must be text of at most 400 characters")
        if self.runs_this_round >= self.max_runs_per_round:
            raise ToolInputError(f"at most {self.max_runs_per_round} runs per round")
        self.runs_this_round += 1
        name = self.next_run_name()
        events.log_event(self.events_path, "researcher", "hypothesis",
                         {"round": self.round, "run": name, "text": hypothesis.strip(), "what_changed": what_changed.strip(),
                          "script": script})
        result = runner.run_script(path, os.path.join(self.runs_dir, name), self.data_path, self.ledger_path,
                                   self.time_limit, self.events_path, extra_args=extra_args, hypothesis=hypothesis.strip())
        result["run"] = name
        run_dir = os.path.join(self.runs_dir, name)
        if result.get("status") == "finished":              # check the run folder against run_contract.py right away
            result["contract_problems"] = run_contract.check_run(run_dir)
            if result["contract_problems"]:
                events.log_event(self.events_path, "runner", "note",
                                 {"round": self.round, "run": name, "phase": "contract",
                                  "text": f"{name} finished but broke the run contract: " + "; ".join(result["contract_problems"])})
        if result.get("status") == "finished":
            result["handover_check"] = self._check_handover(run_dir)
        seconds_left, _ = ledger.remaining(self.ledger_path)
        result["time_report"] = run_contract.time_report(run_dir, result, self.time_limit, seconds_left)
        return result

    def _check_handover(self, run_dir):
        """Self-test of the handover folder on 300 VALIDATION tiles (research data only): does predict() give 9 probabilities per tile and a sane accuracy?
        Catches a predict() that preprocesses differently from training (first rehearsal: 6.8 % on the exam while validation was 95 %)."""
        folder = os.path.join(run_dir, "handover")
        if not os.path.exists(os.path.join(folder, "predict.py")):
            return {"ok": False, "problem": "handover/predict.py is missing"}
        try:
            import numpy as np
            import examiner
            archive = np.load(self.data_path)
            x, y = archive["val_images"][:300], archive["val_labels"][:300].ravel()
            probabilities = np.asarray(examiner.load_predict(folder)(x))
            if probabilities.shape != (len(x), 9):
                return {"ok": False, "problem": f"predict() returned shape {probabilities.shape}, expected {(len(x), 9)}"}
            accuracy = float((probabilities.argmax(1) == y).mean())
            return {"ok": accuracy >= 0.6, "accuracy_on_300_validation_tiles": round(accuracy, 3),
                    "problem": None if accuracy >= 0.6 else "predict() scores far below the run's own validation accuracy: it must preprocess the tiles exactly like training (use frame.fast.prepare_numpy)"}
        except Exception as error:
            return {"ok": False, "problem": f"predict() failed: {type(error).__name__}: {str(error)[:160]}"}

    def _summary_for_model(self, result):
        out = {k: result.get(k) for k in ("run", "status", "reason", "best_val_acc", "imit_acc", "seconds", "error_tail")}
        out["time"] = result.get("time_report")
        report = result.get("time_report") or {}
        if report.get("epochs_completed") is not None and result.get("status") in ("finished", "failed"):
            out["time_note"] = (f"The run used {report.get('run_seconds')} s of a {report.get('per_run_limit_seconds')} s limit and logged "
                                f"{report.get('epochs_completed')} epoch(s); the first epoch line was written at {report.get('seconds_until_first_epoch_was_logged')} s. "
                                "Load the data once with frame.fast (device 'mps', data kept on the device) so the time goes into several epochs. The limit is fixed.")
        problems = result.get("contract_problems")
        if problems:
            if self.contract_retries_left > 0:
                self.contract_retries_left -= 1
                out["CONTRACT_FAILED"] = ("This run cannot be ranked or handed over. Fix these problems in your script and start it again now "
                                          "(this is your one retry in this round): " + "; ".join(problems) + ". " + run_contract.CONTRACT_TEXT)
            else:
                out["CONTRACT_FAILED"] = ("This run cannot be ranked or handed over, and the retry of this round is used up. Problems: "
                                          + "; ".join(problems) + ". Tell the Supervisor in your final message.")
        check = result.get("handover_check")
        if check:
            out["handover_check"] = check
            if not check["ok"]:
                out["HANDOVER_BROKEN"] = "The handover cannot be used for the exam: " + str(check["problem"]) + ". Fix predict.py in your script and run again."
        plots = os.path.join(self.runs_dir, result.get("run", ""), "plots")
        out["plots_saved"] = sorted(os.listdir(plots)) if os.path.isdir(plots) else []
        return out

    def message_for_model(self, result):
        """What the Researcher is told after start_run: result, time facts and - if needed - the exact contract problems."""
        out = self._summary_for_model(result)
        second = result.get("repeat_result")
        if second:
            out["repeat_run"] = self._summary_for_model(second)
            if result.get("imit_acc") is not None and second.get("imit_acc") is not None:
                out["spread_between_the_two_seeds"] = {"imit_acc_points": round(abs(result["imit_acc"] - second["imit_acc"]) * 100, 1),
                                                       "note": "a change only counts if it beats this spread"}
        return json.dumps(out)

    # --- tool 3: run_analysis ----------------------------------------------------------
    def run_analysis(self, script, name, caption, show=None):
        """Run an analysis script of the Researcher on the research data. Returns text, or a list of content blocks (text + pictures)."""
        started = time.time()
        try:
            path = self._work_path(script)
            if not os.path.exists(path):
                raise ToolInputError(f"{script} does not exist in the work folder; write it first")
            if not isinstance(name, str) or not ANALYSIS_NAME_PATTERN.match(name):
                raise ToolInputError("name must be lowercase letters, digits and _ (at most 40), e.g. 'class_mix_by_group'")
            if not isinstance(caption, str) or not caption.strip() or len(caption) > 200:
                raise ToolInputError("caption must be one line (1-200 characters) saying what the analysis asks")
            show = show or []
            if not isinstance(show, list) or len(show) > 2 or not all(isinstance(f, str) and PNG_NAME_PATTERN.match(f) for f in show):
                raise ToolInputError("show must be a list of at most 2 plain png file names that your script saves")
            if self.analyses_this_round >= self.max_analyses_per_round:
                raise ToolInputError(f"at most {self.max_analyses_per_round} analyses per round")
            existing = [n for n in os.listdir(self.analyses_dir) if re.match(r"^a\d{3}_", n)]
            folder = f"a{(max([int(n[1:4]) for n in existing]) + 1 if existing else 1):03d}_{name}"
            out_dir = os.path.join(self.analyses_dir, folder)
            reason = exam_guard.refusal_reason(path, out_dir, self.data_path)
            if reason:
                raise ToolInputError(reason)
        except ToolInputError as error:
            self._log_call("run_analysis", name if isinstance(name, str) else script, started, ok=False, note=error)
            raise
        self.analyses_this_round += 1
        os.makedirs(out_dir)
        command = [sys.executable, path, "--out-dir", out_dir, "--data", self.data_path]
        if os.path.exists(self.groups_file):
            command += ["--groups", self.groups_file]
        log_path = os.path.join(out_dir, "stdout.txt")
        status = "finished"
        with open(log_path, "w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=runner.clean_environment(), cwd=out_dir,
                                       start_new_session=True)
            try:
                process.wait(timeout=ANALYSIS_TIME_LIMIT)
                status = "finished" if process.returncode == 0 else "failed"
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                status = "timeout"
        seconds = round(time.time() - started, 1)
        printed = open(log_path, errors="replace").read()
        figures = sorted(f for f in os.listdir(out_dir) if f.endswith(".png"))
        record = {"name": folder, "caption": caption.strip(), "script": script, "status": status, "seconds": seconds, "figures": figures}
        json.dump(record, open(os.path.join(out_dir, "analysis.json"), "w"), indent=1)
        events.log_event(self.events_path, "researcher", "analysis", {"round": self.round, **record})
        self._log_call("run_analysis", folder, started, ok=status == "finished", note=f"{status}, {len(figures)} figure(s)")
        if status == "timeout":
            text = f"The analysis was stopped after {ANALYSIS_TIME_LIMIT} s (hard limit; analyses may not train models). Printed so far:\n{printed[:1500]}"
        elif status == "failed":
            text = "The analysis script failed. Last lines of its output:\n" + printed[-1500:]
        else:
            text = printed[:ANALYSIS_TEXT_CAP] + ("\n[output cut]" if len(printed) > ANALYSIS_TEXT_CAP else "")
        header = f"analysis {folder}: {status} in {seconds} s; figures saved: {figures or 'none'}.\n"
        blocks = []
        for file_name in show:
            if file_name not in figures:
                header += f"(requested picture {file_name} was not saved by the script)\n"
                continue
            blocks.append(self._picture_block(os.path.join(out_dir, file_name)))
        if blocks:
            shown = [f for f in show if f in figures]
            events.log_event(self.events_path, "researcher", "looked_at", {"round": self.round, "analysis": folder, "files": shown})
            header += f"The picture(s) {shown} follow below, downscaled; use them for visual questions only, decide from the numbers.\n"
        return [{"type": "text", "text": header + text}] + blocks if blocks else header + text

    @staticmethod
    def _picture_block(png_path):
        """A downscaled copy of a PNG as an image content block (longest side PICTURE_LONGEST_SIDE, JPEG)."""
        from PIL import Image
        image = Image.open(png_path).convert("RGB")
        image.thumbnail((PICTURE_LONGEST_SIDE, PICTURE_LONGEST_SIDE))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=80)
        return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                            "data": base64.standard_b64encode(buffer.getvalue()).decode("ascii")}}

    # --- tool 4: read_metrics ----------------------------------------------------------
    def read_metrics(self, run):
        started = time.time()
        if not isinstance(run, str) or not RUN_PATTERN.match(run):
            self._log_call("read_metrics", run, started, ok=False)
            raise ToolInputError("run must look like 'run_003'")
        folder = os.path.join(self.runs_dir, run)
        if not os.path.isdir(folder):
            self._log_call("read_metrics", run, started, ok=False)
            raise ToolInputError(f"{run} does not exist")
        out = {}
        for name in ("metrics.jsonl", "result.json"):
            file = os.path.join(folder, name)
            out[name] = open(file).read()[-6000:] if os.path.exists(file) else None
        self._log_call("read_metrics", run, started)
        return json.dumps(out)
