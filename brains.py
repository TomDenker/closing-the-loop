"""
brains.py - the "brain" behind each role. One interface, two implementations.

  dry  (this file)     scripted, deterministic choices from a short list of sensible experiments. No model call, no key.
                       The Researcher really writes a training script into its scratch folder and really trains.
  api  (brains_api.py) calls Claude through the Anthropic Python SDK with the role prompts in agents/. UNTESTED until a key exists.

Interface (what orchestrator.py calls):
  Supervisor.plan(state)                      -> {"experiment", "subgoal", "reason", "stop", "hints_used"}
  Supervisor.review(state, round_results)     -> {"learned"}                 (one or two plain sentences)
  Supervisor.forecast(state)                  -> {"expected", "low", "high", "text"}
  Researcher.comment_on(analysis)             -> short plain note about one "get to know the data" result
  Researcher.run_round(plan, state, tools)    -> list of run results (starts runs only through `tools`)

`state` is a plain dict made by the orchestrator: round, leaderboard (rows from state_view.load_runs), best (best row or None),
budget {seconds_left, usd_left}, hints (new human hints, texts), explore (results of phase 0), done_experiments (list).
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))

# name -> (hypothesis, what changes, config changes). Applied on top of the best run so far (playbook: one change per run).
EXPERIMENTS = {
    "baseline": ("Baseline: the tiny network with flips only sets the reference for ordinary validation and the imitation hospital.",
                 "nothing (starting point)", {}),
    "colour_jitter": ("Random colour jitter during training makes the model less sensitive to staining colour, so the held-out staining group improves.",
                      "added per-tile colour scale and shift (jitter 0.3)", {"jitter": 0.3}),
    "grey": ("Grey-scale input removes staining colour altogether; if structure carries the task, the gap to the held-out group shrinks.",
             "input converted to grey-scale", {"grey": True}),
    "wider": ("A wider network (64 instead of 32 channels) may raise accuracy, but could also memorise the training staining.",
              "network width 32 -> 64", {"width": 64}),
    "smaller": ("A smaller network (16 channels) may be as good on a new staining and is faster, as the human asked.",
                "network width 32 -> 16", {"width": 16}),
    "other_group": ("Hold out the SECOND most different staining group instead, to check that the gap measured so far is not specific to one group.",
                    "held-out staining group: rank 1 instead of rank 0", {"holdout_rank": [1]}),
}
DEFAULT_ORDER = ["baseline", "colour_jitter", "grey", "wider", "other_group"]
STAIN_ORDER = ["baseline", "colour_jitter", "grey", "other_group", "wider"]


class DrySupervisor:
    def __init__(self):
        self.prefer_stain = False
        self.prefer_small = False
        self.stop_requested = False

    def _read_hints(self, hints):
        used = []
        for text in hints:
            low = text.lower()
            if re.search(r"\bstop\b|test now|end the search", low):
                self.stop_requested = True
                used.append(text)
            if "stain" in low or "colour" in low or "color" in low:
                self.prefer_stain = True
                used.append(text)
            if "small" in low or "fewer" in low or "faster" in low:
                self.prefer_small = True
                used.append(text)
        return list(dict.fromkeys(used))

    def plan(self, state):
        used = self._read_hints(state["hints"])
        if self.stop_requested:
            return {"experiment": None, "subgoal": "stop searching and go to the final exam", "stop": True,
                    "reason": "the human asked to stop and test", "hints_used": used}
        order = list(STAIN_ORDER if self.prefer_stain else DEFAULT_ORDER)
        if self.prefer_small:
            order = [e for e in order if e != "wider"]
            order.insert(1 if "baseline" not in state["done_experiments"] else 0, "smaller")
        todo = [e for e in order if e not in state["done_experiments"]]
        if not todo:
            return {"experiment": None, "subgoal": "nothing sensible left on the list", "stop": True,
                    "reason": "experiment list exhausted", "hints_used": used}
        experiment = todo[0]
        why = {"baseline": "no reference yet: measure ordinary validation and the imitation hospital first",
               "colour_jitter": "attack the staining gap directly", "grey": "test whether colour is a shortcut",
               "wider": "check whether capacity helps", "smaller": "cheaper model requested", "other_group": "check the gap is stable"}[experiment]
        if used:
            why += f"; acting on the human hint ({'; '.join(used)})"
        return {"experiment": experiment, "subgoal": EXPERIMENTS[experiment][0], "stop": False, "reason": why, "hints_used": used}

    def review(self, state, round_results):
        best = state.get("best")
        parts = []
        for result in round_results:
            if result.get("status") != "finished":
                parts.append(f"{result['run']} failed ({result.get('reason') or result.get('error_tail', '')[-80:]}).")
                continue
            score, previous = result["score"], state.get("best_before_round")
            if not result.get("comparable", True):
                parts.append(f"{result['run']} (check on another held-out staining group): imitation hospital {score:.1%}, validation {result['val_acc']:.1%}; "
                             f"not comparable with the others, it only shows how stable the gap is.")
                continue
            val_text = f"validation {result['val_acc']:.1%}" if result.get("val_acc") is not None else ""
            if previous is None:
                parts.append(f"{result['run']}: imitation hospital {score:.1%}, {val_text}; this is the reference.")
            else:
                delta = score - previous
                parts.append(f"{result['run']}: imitation hospital {score:.1%} ({delta:+.1%} vs best so far), {val_text}; "
                             + ("keep and build on it." if delta > 0 else "no gain, drop it."))
        return {"learned": " ".join(parts) or "no run finished this round."}

    def forecast(self, state):
        best = state["best"]
        if best is None:
            return {"expected": 0.5, "low": 0.3, "high": 0.7, "text": "No successful run; a wide guess."}
        # honest recipe: the imitation-hospital number is the best proxy; real hospital differences are usually larger -> shave 3 points
        expected = max(0.0, best["score"] - 0.03)
        low, high = max(0.0, expected - 0.08), min(1.0, expected + 0.05)
        return {"expected": round(expected, 3), "low": round(low, 3), "high": round(high, 3),
                "text": (f"Best run {best['run']} scores {best['score']:.1%} on the held-out staining group and "
                         f"{best['val_acc']:.1%} on ordinary validation. A new hospital differs by more than one staining group, so I shave "
                         f"3 points: expect {expected:.1%}, range {low:.1%} to {high:.1%}.")}


class DryResearcher:
    def comment_on(self, analysis):
        return analysis["text"]

    def run_round(self, plan, state, tools):
        key = plan["experiment"]
        hypothesis, what_changed, change = EXPERIMENTS[key]
        base = {k: v for k, v in (state.get("best_config") or {}).items()
                if k in ("width", "epochs", "lr", "batch_size", "max_train", "jitter", "grey", "seed")}
        config = {"hypothesis": hypothesis, "what_changed": what_changed, "width": 32, "epochs": 6, "lr": 0.01, "batch_size": 256,
                  "max_train": 20000, "jitter": 0.0, "grey": False, "holdout_rank": [0], "seed": 0, **base,
                  "groups_file": state["groups_file"], **change}
        template = open(os.path.join(HERE, "dry_train_template.py")).read()
        script = re.sub(r"^CONFIG = .*# CONFIG-LINE$", lambda m: f"CONFIG = {config!r}  # CONFIG-LINE", template, flags=re.M)
        filename = f"train_round{state['round']}_{key}.py"
        tools.write_file(filename, script)
        return [tools.start_run(filename, hypothesis, what_changed, round_number=state["round"])]


def make_brains(kind, **settings):
    """Returns (supervisor, researcher). 'api' needs brains_api.py, the anthropic package and ANTHROPIC_API_KEY."""
    if kind == "dry":
        return DrySupervisor(), DryResearcher()
    if kind == "api":
        from brains_api import make_api_brains          # imported only here: dry mode never needs the SDK
        return make_api_brains(**settings)
    raise ValueError(f"unknown brain {kind!r}")
