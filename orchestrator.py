"""
orchestrator.py - the research loop: Supervisor, Researcher, Examiner, one search folder, one event log.

  python3 orchestrator.py --search-dir scratch_demo --data data/research_standin/pathmnist_trainval.npz \
      --brain dry --rounds 5 --total-seconds 400 --usd 20

What it does, in plain steps:
 0. "Get to know the data" (before round 1): three small analyses on the research data - hidden staining batches,
    confused classes / suspect labels, colour shortcut. One event each.
 1. Per round:  the Supervisor reads the leaderboard, the budget and new human hints, and sets the next sub-goal
    -> the Researcher states a hypothesis, writes or changes a training script in its scratch folder and starts it
       through runner.py (time limit + budget ledger)
    -> the metrics come back; the Supervisor notes what was learned and decides: continue or stop.
 2. Stop rules (should_stop): budget used up, round limit, no gain for k rounds, or a human asks to stop.
 3. Before the end: forecast of the exam accuracy is committed (forecast.json), the Examiner checks the handover on
    20 validation tiles, then opens the exam ONCE (examiner.py, lock file). Rehearsals use the stand-in exam.
Everything is written to <search-dir>/events.jsonl in the frame's event format; the page (server.py) only reads it.

Brains: --brain dry = scripted, no model call (default). --brain api = Claude through the Anthropic SDK (UNTESTED until a key exists).
This is the only process that may hold an API key (environment variable ANTHROPIC_API_KEY); the server never sees it.
"""
import argparse
import json
import os
import sys
import time

import display
import examiner
import exam_guard
import explore
import state_view
from brains import make_brains
from frame import events, ledger
from researcher_tools import ResearcherTools

HERE = os.path.dirname(os.path.abspath(__file__))


def should_stop(rounds_done, max_rounds, best_per_round, patience, min_gain, seconds_left, usd_left, min_seconds=10, stop_requested=False):
    """Stop rules in one place (tested in tests/test_loop.py). Returns (stop?, reason)."""
    if stop_requested:
        return True, "the human asked to stop and test"
    if seconds_left < min_seconds:
        return True, f"budget: only {seconds_left:.0f} s of training time left"
    if usd_left <= 0:
        return True, "budget: no dollars left"
    if rounds_done >= max_rounds:
        return True, f"round limit ({max_rounds}) reached"
    if len(best_per_round) > patience:
        recent_gain = best_per_round[-1] - best_per_round[-1 - patience]
        if recent_gain < min_gain:
            return True, f"no gain above {min_gain:.1%} for {patience} rounds"
    return False, "continue"


class Orchestrator:
    def __init__(self, search_dir, data_path, exam_path, brain="dry", max_rounds=5, total_seconds=400, total_usd=20.0,
                 run_time_limit=90, patience=3, min_gain=0.003, pace=0.0, real_exam=False, model=None, speedrun=False):
        self.dir = os.path.abspath(search_dir)
        self.events_path = os.path.join(self.dir, "events.jsonl")
        self.ledger_path = os.path.join(self.dir, "budget.json")
        self.runs_dir, self.work_dir = os.path.join(self.dir, "runs"), os.path.join(self.dir, "work")
        self.data_path, self.exam_path = data_path, exam_path
        self.max_rounds, self.patience, self.min_gain, self.pace, self.real_exam = max_rounds, patience, min_gain, pace, real_exam
        self.total_seconds, self.total_usd = total_seconds, total_usd
        if exam_guard.inside_exam_dir(exam_path) != real_exam:
            raise ValueError("the real exam file needs --real-exam (and a stand-in exam must not be called real)")
        if exam_guard.points_at_exam(data_path):
            raise ValueError("--data must be the research file, not exam data")
        if not os.path.exists(self.ledger_path):
            ledger.create(self.ledger_path, total_seconds, total_usd)
        self.analyses_dir = os.path.join(self.dir, "analyses")
        self.tools = ResearcherTools(self.work_dir, self.runs_dir, data_path, self.ledger_path, self.events_path, run_time_limit,
                                     analyses_dir=self.analyses_dir)
        self.speedrun, self.started = speedrun, time.time()      # speedrun: short rounds, until somebody presses "Present results"
        extra = {**({"model": model} if model else {}), **({"speedrun": True} if speedrun and brain == "api" else {})}
        self.supervisor, self.researcher = make_brains(brain, ledger_path=self.ledger_path, events_path=self.events_path, **extra)
        if speedrun:
            os.makedirs(self.dir, exist_ok=True)
            json.dump({"started": self.started}, open(os.path.join(self.dir, "meta.json"), "w"))
        self.brain_kind = brain
        self.hints_seen = 0
        self.last_critique = ""                # what the Supervisor criticised; the Researcher reads it in its next round
        self.groups_file = os.path.join(self.work_dir, "explore", "stain_groups.npz")

    # --- small helpers ------------------------------------------------------------
    def log(self, role, kind, payload):
        events.log_event(self.events_path, role, kind, payload)
        if self.pace:
            time.sleep(self.pace)

    def present_requested(self):
        """True once somebody pressed "Present results" (server.py leaves this file); the search then ends with forecast and exam."""
        return os.path.exists(os.path.join(self.dir, "present.request"))

    def new_hints(self):
        hints = [e["payload"].get("text", "") for e in events.read_events(self.events_path) if e["kind"] == "hint"]
        fresh, self.hints_seen = hints[self.hints_seen:], len(hints)
        return [h for h in fresh if h]

    def state(self, round_number, hints, done_experiments, best_before_round=None):
        rows = state_view.load_runs(self.runs_dir)
        best = state_view.best_run(rows)
        seconds_left, usd_left = ledger.remaining(self.ledger_path)
        return {"round": round_number, "leaderboard": rows, "best": best, "best_config": best["config"] if best else None,
                "budget": {"seconds_left": seconds_left, "usd_left": usd_left}, "hints": hints, "explore": self.explore_results,
                "done_experiments": done_experiments, "speedrun": self.speedrun, "critique": self.last_critique, "groups_file": self.groups_file, "best_before_round": best_before_round}

    # --- the phases ---------------------------------------------------------------
    def phase_zero(self):
        self.log("system", "note", {"phase": "start", "text": f"Search started with the {self.brain_kind} brain. Research data only; the exam stays closed until the end."})
        if self.brain_kind == "api":
            return self.phase_zero_with_questions()
        self.log("supervisor", "note", {"phase": "explore", "text": "First, get to know the data: staining batches, confused classes, colour shortcut."})
        results = explore.run_all(self.data_path, os.path.join(self.work_dir, "explore"))
        for result in results:
            self.log("researcher", "note", {"phase": "explore", "analysis": result["analysis"], "text": self.researcher.comment_on(result),
                                            "details": {k: v for k, v in result.items() if k not in ("text", "analysis")}})
        for record in explore.make_pictures(self.data_path, os.path.join(self.work_dir, "explore", "stain_groups.npz"), self.analyses_dir):
            self.log("researcher", "analysis", {"round": 0, **record})        # the scripted version of 'look at the data' also leaves pictures
        self.explore_results = results

    def phase_zero_with_questions(self):
        """API brain: the stain groups are made by code (every training script needs them), then the SUPERVISOR asks 2-3 data
        questions and the RESEARCHER answers them with its own analysis scripts (tool run_analysis)."""
        groups = explore.run_all(self.data_path, os.path.join(self.work_dir, "explore"), only=("stain_batches",))
        self.explore_results = groups
        try:                                                   # sharp pictures for the page and the tiles the network is watched on
            display.prepare(self.dir, self.data_path, self.groups_file)
        except Exception as error:
            print(f"display pictures not made: {type(error).__name__}: {error}", flush=True)
        self.log("researcher", "note", {"phase": "explore", "analysis": "stain_batches", "text": groups[0]["text"],
                                        "details": {k: v for k, v in groups[0].items() if k not in ("text", "analysis")}})
        if self.speedrun:                                      # live demo: no data questions, training starts right away
            return
        try:
            questions = self.supervisor.data_questions(self.state(0, [], []))
            self.log("supervisor", "decision", {"round": 0, "phase": "data_questions", "decision": "Questions about the data, before any training",
                                                "reason": " | ".join(questions), "questions": questions})
            self.tools.new_round(0)
            answer = self.researcher.answer_data_questions(questions, self.state(0, [], []), self.tools)
        except Exception as error:
            self.log("system", "note", {"phase": "error", "text": f"Data questions failed: {type(error).__name__}: {error}"})
            return
        self.log("researcher", "note", {"phase": "explore", "analysis": "answers_to_the_data_questions", "text": answer})
        self.explore_results = groups + [{"analysis": "data_questions", "text": answer}]

    def run(self):
        os.makedirs(self.dir, exist_ok=True)
        self.explore_results = []
        self.phase_zero()
        best_per_round, done, stop_requested, round_number = [], [], False, 0
        reason = "continue"
        while True:
            round_number += 1
            if self.present_requested() and state_view.best_run(state_view.load_runs(self.runs_dir)):
                reason = "a human asked for the results"
                break
            seconds_left, usd_left = ledger.remaining(self.ledger_path)
            hints = self.new_hints()
            state = self.state(round_number, hints, done)
            try:
                plan = self.supervisor.plan(state)
            except Exception as error:                       # e.g. the model refused or the key is missing: stop cleanly
                self.log("system", "note", {"phase": "error", "text": f"Supervisor could not plan: {type(error).__name__}: {error}"})
                reason = "supervisor failed"
                break
            stop_requested = plan["stop"]
            self.log("supervisor", "decision", {"round": round_number, "phase": "plan", "decision": plan["subgoal"], "reason": plan["reason"],
                                                "hints_used": plan["hints_used"], "experiment": plan["experiment"],
                                                "expectation": plan.get("expectation", "")})
            if stop_requested:
                reason = plan["reason"]
                break
            self.tools.new_round(round_number)
            before = state["best"]["score"] if state["best"] else None
            try:
                results = self.researcher.run_round(plan, state, self.tools)
            except Exception as error:
                self.log("system", "note", {"phase": "error", "text": f"Researcher failed: {type(error).__name__}: {error}"})
                reason = "researcher failed"
                break
            done.append(plan["experiment"])
            for result in results:                            # the Researcher's own words about what it did
                if result.get("status") == "finished":
                    note = (f"Wrote and ran a training script for {result['run']}; finished in {result.get('seconds')} s, "
                            f"{(result.get('best_val_acc') or 0):.1%} best validation.")
                    if result.get("contract_problems"):
                        note += " The run did not report all required numbers: " + "; ".join(result["contract_problems"])[:200]
                else:
                    note = f"{result.get('run', 'run')} did not finish: {(result.get('reason') or result.get('error_tail') or '')[-160:]}"
                self.log("researcher", "note", {"round": round_number, "phase": "run", "text": note})
            for result in results:                            # write per-run cost next to the run (api brain fills it in; dry = 0)
                json.dump({"usd": result.get("usd", 0.0)}, open(os.path.join(self.runs_dir, result["run"], "cost.json"), "w"))
            rows = state_view.load_runs(self.runs_dir)
            by_run = {r["run"]: r for r in rows}
            enriched = [{**res, "score": by_run[res["run"]]["score"], "val_acc": by_run[res["run"]]["val_acc"], "comparable": by_run[res["run"]]["comparable"]} for res in results if res["run"] in by_run]
            if self.present_requested() and state_view.best_run(rows):      # do not let the audience wait for another review
                reason = "a human asked for the results"
                break
            review = self.supervisor.review({**state, "best": state_view.best_run(rows), "best_before_round": before}, enriched)
            best = state_view.best_run(rows)
            best_per_round.append(best["score"] if best else 0.0)
            seconds_left, usd_left = ledger.remaining(self.ledger_path)
            stop, reason = should_stop(round_number, self.max_rounds, best_per_round, self.patience, self.min_gain, seconds_left, usd_left)
            self.log("supervisor", "note", {"round": round_number, "phase": "learned", "text": review["learned"]})
            self.last_critique = review.get("critique", "")
            if self.last_critique:
                self.log("supervisor", "note", {"round": round_number, "phase": "critique", "text": self.last_critique})
            self.log("supervisor", "decision", {"round": round_number, "phase": "review", "decision": "stop" if stop else "continue", "reason": reason})
            if stop:
                break
        self.finish(reason)

    def finish(self, reason):
        rows = state_view.load_runs(self.runs_dir)
        state = self.state(0, [], [])
        best = state["best"]
        self.log("supervisor", "note", {"phase": "forecast", "text": f"Search ends: {reason}. Committing the forecast before the exam."})
        try:
            guess = self.supervisor.forecast(state)
        except Exception as error:                                # model refused / failed: fall back to the scripted recipe
            from brains import DrySupervisor
            self.log("system", "note", {"phase": "error", "text": f"Forecast by the model failed ({type(error).__name__}); using the scripted forecast."})
            guess = DrySupervisor().forecast(state)
        examiner.commit_forecast(self.dir, guess["expected"], guess["low"], guess["high"])
        self.log("supervisor", "note", {"phase": "forecast", "text": guess["text"]})
        best, handover_note = state_view.choose_handover(rows)     # chosen by held-out-staining-group accuracy, valid numbers only
        self.log("supervisor", "decision", {"phase": "handover", "decision": f"hand over {best['run']}" if best else "nothing to hand over",
                                            "reason": handover_note})
        handover = os.path.join(self.runs_dir, best["run"], "handover") if best else None
        if not handover or not os.path.exists(os.path.join(handover, "predict.py")):
            self.log("examiner", "note", {"phase": "exam", "text": "No handover folder with predict.py exists; the exam is not opened."})
            self.log("system", "note", {"phase": "done", "text": "Finished without an exam (no usable handover)."})
            return
        problem = self.check_handover(handover)
        if problem:
            self.log("examiner", "note", {"phase": "exam", "text": f"Handover check failed ({problem}); the exam is not opened."})
            self.log("system", "note", {"phase": "done", "text": "Finished without an exam (handover check failed)."})
            return
        self.log("examiner", "note", {"phase": "exam", "text": f"Handover of {best['run']} passed the 20-tile check on validation data. Opening the exam once."})
        result = examiner.run_exam(self.dir, handover, self.exam_path)
        if result["status"] == "scored":
            text = (f"Exam result: {result['accuracy']:.1%} on {result['n_images']} tiles ({'REAL exam' if result['real_exam'] else 'stand-in exam'}). "
                    f"Forecast was {result['forecast_expected']:.1%} (range {result['forecast']['low']:.1%} to {result['forecast']['high']:.1%}): "
                    f"{'inside' if result['inside_forecast_range'] else 'OUTSIDE'} the range, error {result['forecast_error']:+.1%}. "
                    f"Validation of the same model was {best['val_acc']:.1%}. One model, one other place, 28 px tiles: this number does not show how it would do in general.")
        else:
            text = f"The exam run failed: {result.get('error')}. The lock stays; the exam counts as opened."
        self.log("examiner", "note", {"phase": "exam", "text": text})
        self.log("system", "note", {"phase": "done", "text": "Search finished."})

    def check_handover(self, handover):
        """Examiner's pre-check on 20 VALIDATION tiles: predict() must return 20 x 9 rows that sum to 1."""
        try:
            import numpy as np
            archive = np.load(self.data_path)
            probabilities = np.asarray(examiner.load_predict(handover)(archive["val_images"][:20]))
            if probabilities.shape != (20, 9) or not np.allclose(probabilities.sum(1), 1, atol=1e-3):
                return f"expected shape (20, 9) with rows summing to 1, got {probabilities.shape}"
        except Exception as error:
            return f"{type(error).__name__}: {error}"
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search-dir", required=True)
    parser.add_argument("--data", default=os.path.join(HERE, "data", "research_standin", "pathmnist_trainval.npz"))
    parser.add_argument("--exam", default=examiner.STANDIN_EXAM, help="default = stand-in exam; the real file only on stage")
    parser.add_argument("--real-exam", action="store_true", help="required when --exam points into the real exam folder")
    parser.add_argument("--brain", choices=["dry", "api"], default="dry")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--total-seconds", type=float, default=400)
    parser.add_argument("--usd", type=float, default=20.0)
    parser.add_argument("--model", default=None, help="model of Supervisor and Researcher (api brain); default claude-opus-5-5, e.g. claude-sonnet-5-5 for a cheaper demo")
    parser.add_argument("--speedrun", action="store_true", help="live demo: short rounds until the page's Present results button is pressed")
    parser.add_argument("--time-limit", type=float, default=90, help="seconds per training run")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--pace", type=float, default=0.0, help="seconds to pause after each event (slows the demo so the page can be watched)")
    args = parser.parse_args()
    Orchestrator(args.search_dir, args.data, args.exam, args.brain, args.rounds, args.total_seconds, args.usd,
                 args.time_limit, args.patience, pace=args.pace, real_exam=args.real_exam, model=args.model, speedrun=args.speedrun).run()


if __name__ == "__main__":
    main()
