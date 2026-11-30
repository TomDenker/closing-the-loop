"""
brains_api.py - the API brain: the three roles run on Claude through the official Anthropic Python SDK.

First real run against the API: 2026-11-29 (2 rounds, stand-in data). The dry brain (brains.py) stays the key-free path for tests.

How it works (plain steps):
 - Supervisor and forecast: one message each, answer as JSON (structured output via output_config.format), system prompt = agents/supervisor.md
   + agents/playbook_v1.md.
 - Researcher: a tool loop (manual loop, documented pattern). System prompt = agents/researcher.md + playbook. The model has exactly four
   tools (write_file, start_run, run_analysis, read_metrics), implemented by researcher_tools.ResearcherTools, which validates every input.
   No shell, no path outside the work folder. run_analysis can hand at most 2 downscaled pictures of its figures back as image content
   in the tool result (documented: ToolResultBlockParam.content accepts image blocks); decisions stay based on the printed numbers.
 - Readable reasoning: thinking is requested with display "summarized"; the SUMMARY (never the raw request, never anything with the key) is
   logged as a `reasoning` event so the page can show it, collapsed.
 - Model "claude-opus-5-5", adaptive thinking, effort "medium", server-side fallback on refusals (beta server-side-fallback-2026-07-01).
   A refusal (stop_reason "refusal") raises ApiRefusal; the orchestrator logs it and falls back to the scripted forecast / stops cleanly.
 - Dollars: tokens of every call are priced (PRICE_* below, $ per million tokens as listed in the SDK skill on 2026-11-03) and added to
   the budget ledger; no call is made when the ledger has no dollars left.
 - The key is read from the environment variable ANTHROPIC_API_KEY by the SDK itself (client = anthropic.Anthropic()). Never from a file.
The `anthropic` package is imported only when this brain is created, so the dry mode works without it.
"""
import json
import os
import time

import run_contract
from frame import ledger
from researcher_tools import ResearcherTools, ToolInputError

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "claude-opus-5-5"
EFFORT = "medium"
# USD per million tokens: (input, output, cache read, cache write = 1.25 x input), from the SDK skill's model table (2026-11-03)
PRICES = {"claude-fable-5-2": (8.00, 40.00, 0.20, 10.00), "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),"claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50)}
FAST_MODELS = {"claude-fable-5-2", "claude-opus-5-5"}      # fast mode (speed="fast"): same model, more tokens per second, double price
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_TOOL_TURNS = 14


class ApiRefusal(RuntimeError):
    """The model declined (stop_reason 'refusal')."""


def _prompt(*names):
    return "\n\n".join(open(os.path.join(HERE, "agents", n)).read() for n in names)


class LiveFeed:
    """Writes S/live.json while a model call is going, so the page can show the thinking summary and the code as they arrive.
    For viewers only: nothing in the research loop reads this file, and a problem here must never stop the research."""

    def __init__(self, search_dir):
        self.path = os.path.join(search_dir, "live.json") if search_dir else None
        self.last_write, self.info = 0.0, {}

    def write(self, force=False):
        if not self.path or (not force and time.time() - self.last_write < 0.25):      # at most 4 updates per second
            return
        self.last_write = time.time()
        try:
            with open(self.path + ".tmp", "w") as handle:
                json.dump({**self.info, "updated": self.last_write}, handle)
            os.replace(self.path + ".tmp", self.path)
        except OSError:
            pass

    def start(self, model, log):
        role, purpose, round_number = log or ("system", "", None)
        self.info = {"role": role, "purpose": purpose, "round": round_number, "model": model, "started": time.time(),
                     "state": "thinking", "tool": None, "text": ""}
        self.write(force=True)

    def on_event(self, event):
        """One raw streaming event of the API."""
        if event.type == "content_block_start":
            kind = event.content_block.type
            if kind in ("thinking", "text", "tool_use"):
                self.info.update(state={"thinking": "thinking", "text": "writing", "tool_use": "coding"}[kind],
                                 tool=event.content_block.name if kind == "tool_use" else None, text="")
        elif event.type == "content_block_delta":
            delta = event.delta
            piece = getattr(delta, "thinking", None) or getattr(delta, "text", None) or getattr(delta, "partial_json", None) or ""
            self.info["text"] = (self.info["text"] + piece)[-6000:]
        self.write()

    def stop(self):
        self.info["state"] = "idle"
        self.write(force=True)


class _Caller:
    """One place that talks to the API: counts dollars, handles refusals."""

    def __init__(self, ledger_path, events_path=None, model=MODEL, speedrun=False):
        self.effort, self.fast = ("low", model in FAST_MODELS) if speedrun else (EFFORT, False)
        import anthropic                                   # lazy import: dry mode never gets here
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set in this process (the key reaches ONE process as an environment variable)")
        self.client, self.usd_by_role = anthropic.Anthropic(), {}
        self.ledger_path, self.events_path, self.model = ledger_path, events_path, model
        if model not in PRICES:
            raise ValueError(f"no price known for {model!r}; known: {sorted(PRICES)}")
        search_dir = os.path.dirname(os.path.abspath(events_path)) if events_path else None
        self.live = LiveFeed(search_dir)
        if search_dir:                                     # tells the page which model each role runs on
            os.makedirs(search_dir, exist_ok=True)
            with open(os.path.join(search_dir, "team.json"), "w") as handle:
                json.dump({"supervisor": model, "researcher": model, "fast": self.fast, "effort": self.effort}, handle)

    def _log_reasoning(self, response, role, purpose, round_number):
        """Log the model's reasoning SUMMARY (thinking blocks with display 'summarized'); nothing else from the response is logged here."""
        if not self.events_path:
            return
        text = "\n".join(b.thinking for b in response.content if b.type == "thinking" and getattr(b, "thinking", ""))
        if text.strip():
            from frame import events
            events.log_event(self.events_path, role, "reasoning", {"round": round_number, "purpose": purpose, "text": text.strip()[:2500]})

    def call(self, system, messages, tools=None, schema=None, log=None):
        """log = (role, purpose, round) makes the reasoning summary of this call visible on the page."""
        _, usd_left = ledger.remaining(self.ledger_path)
        if usd_left <= 0:
            raise RuntimeError("dollar budget used up; no model call made")
        output_config = {"effort": self.effort}
        if schema:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        arguments = dict(model=self.model, max_tokens=16000, system=system, messages=messages,
                         thinking={"type": "adaptive", "display": "summarized"}, output_config=output_config,
                         betas=[FALLBACK_BETA], fallbacks="default", cache_control={"type": "ephemeral"})   # top-level automatic caching: the growing tool-loop prefix is re-read cheaply
        if tools:
            arguments["tools"] = tools
        if self.fast:
            arguments["speed"] = "fast"
        self.live.start(self.model, log)
        try:
            with self.client.beta.messages.stream(**arguments) as stream:      # streamed, so the page can show it while it happens
                for event in stream:
                    self.live.on_event(event)
                response = stream.get_final_message()
        finally:
            self.live.stop()
        u = response.usage
        p_in, p_out, p_read, p_write = PRICES[self.model]
        usd = (u.input_tokens * p_in + u.output_tokens * p_out + (getattr(u, "cache_read_input_tokens", 0) or 0) * p_read
               + (getattr(u, "cache_creation_input_tokens", 0) or 0) * p_write) / 1e6
        if getattr(u, "speed", None) == "fast" or self.fast:
            usd *= 2
        ledger.add_usd(self.ledger_path, usd)
        self.last_usd = usd
        if log and self.live.path:                         # dollars per role, for the page
            self.usd_by_role[log[0]] = round(self.usd_by_role.get(log[0], 0.0) + usd, 4)
            with open(os.path.join(os.path.dirname(self.live.path), "cost.json"), "w") as handle:
                json.dump(self.usd_by_role, handle)
        if log:
            self._log_reasoning(response, *log)
        if response.stop_reason == "refusal":
            raise ApiRefusal(f"refused: {getattr(response.stop_details, 'category', None)}")
        return response


def _text(response):
    return next((b.text for b in response.content if b.type == "text"), "")


def _schema(**properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


STR, NUM = {"type": "string"}, {"type": "number"}


class ApiSupervisor:
    def __init__(self, caller):
        self.caller, self.system = caller, _prompt("supervisor.md", "playbook_v1.md")

    def _ask(self, instruction, state, schema, purpose="plan"):
        brief = {k: state[k] for k in ("round", "leaderboard", "budget", "hints", "done_experiments") if k in state}
        brief["explore_findings"] = [r["text"] for r in state.get("explore", [])]
        brief["leaderboard"] = [{k: v for k, v in row.items() if k not in ("config", "curve", "confusion")} for row in brief.get("leaderboard", [])]
        best = state.get("best")               # the model that would be handed over (best on the held-out staining group)
        if state.get("speedrun"):
            instruction = SPEED_NOTE_SUPERVISOR + "\n" + instruction
        brief["model_to_hand_over"] = ({"run": best["run"], "held_out_group_acc": best["imit_acc"], "val_acc": best["val_acc"]} if best else None)
        reply = self.caller.call(self.system, [{"role": "user", "content": instruction + "\n\nState:\n" + json.dumps(brief, default=str)}], schema=schema,
                                 log=("supervisor", purpose, state.get("round", 0)))
        return json.loads(_text(reply))

    def data_questions(self, state):
        """Before any training: two or three questions about the data that the Researcher will answer with its own analysis scripts."""
        out = self._ask("Before any training, ask the Researcher TWO or THREE concrete questions about the data that decide how we train. "
                        "Good questions can be answered by a short script in under 45 seconds and say how a result would change the plan. Examples: "
                        "which staining groups exist and how do they differ in colour; is the class balance the same in every staining group; "
                        "what do the most confused classes look like; can average colour alone predict the class (a shortcut). "
                        "At least ONE question must be visual (e.g. what do the most confused classes, or tiles of the most different staining group, look like). "
                        "Each question one sentence, in plain language.", state, _schema(questions={"type": "array", "items": STR}),
                        purpose="data_questions")
        return [q for q in out["questions"] if isinstance(q, str) and q.strip()][:3]

    def plan(self, state):
        out = self._ask("Decide the next question for the Researcher. `subgoal` is ONE QUESTION that one round can answer (not an instruction list), "
                        "`expectation` is what you expect the answer to be and why (one sentence), so a surprise is visible afterwards. "
                        "Read the human hints and say which you act on. Remember the noise rule in your brief: a change counts only if it beats "
                        "the spread of at least two repeats. Set stop=true only if the search should end now.", state,
                        _schema(subgoal=STR, expectation=STR, reason=STR, hints_used={"type": "array", "items": STR}, stop={"type": "boolean"}))
        return {"experiment": None, **out}

    def review(self, state, round_results):
        out = self._ask("Round results: " + json.dumps(round_results, default=str) + "\nWrite `learned`: what was learned, in one or two plain sentences. "
                        "Write `critique`: the weakest point of the Researcher's work in this round (method, evidence or use of time) and what to do better, one or two "
                        "plain sentences to the Researcher. Only what the results show; if the work was sound, say so.",
                        state, _schema(learned=STR, critique=STR), purpose="review")
        return out

    def forecast(self, state):
        out = self._ask("Commit the forecast of the exam accuracy at the other hospital: expected, low, high (0-1) and two sentences why, "
                        "from the gap between validation and the imitation hospital. Be honest; too confident counts against the team.",
                        state, _schema(expected=NUM, low=NUM, high=NUM, text=STR), purpose="forecast")
        low, expected, high = sorted([out["low"], out["expected"], out["high"]])
        return {"expected": expected, "low": low, "high": high, "text": out["text"]}


SPEED_FACTS = (
    "SPEED FACTS (measured here): this Mac has a graphics chip PyTorch can use: torch.device('mps'). The earlier agent-written scripts never moved model and "
    "data to a device, so they trained on the CPU: about 55 s per epoch for a 5-convolution network on 77,000 tiles, i.e. ONE epoch per run. On 'mps' the same "
    "network needs about 7-8 s per epoch. `from frame import fast` is a fast in-memory loader: fast.get_device(), fast.load(data_path, groups_file, "
    "holdout_rank=0, device=..., max_train=None) -> object with train_x/train_y/val_x/val_y/imit_x/imit_y already on the device, "
    "fast.train_batches(data, batch_size=256, flips=True, jitter=0.0), fast.accuracy(model, x, y), fast.predict(model, x). "
    "IMPORTANT for handover/predict.py: it must preprocess exactly like training; use `x = fast.prepare_numpy(images)` (uint8 N x 28 x 28 x 3 numpy in) - the run result tells you if the handover fails its self-test. "
    "The per-run limit counts imports and set-up as well; plan for several epochs (4 to 8) per run. Every training script must accept an optional --seed N "
    "(default 0) so that start_run(repeat=true) can run it a second time.")

PLOT_FACTS = ("At least one confusion matrix on the held-out staining group per run is expected as a PNG in <run-dir>/plots/ "
              "(frame.viz.confusion_png(frame.viz.confusion_matrix(y, predicted), path, caption_text='...'); optional: misclassified tiles with "
              "frame.viz.tile_grid). Also save frame.viz.save_confusion_json(run_dir, y_true, y_predicted) and frame.viz.save_wrong_tiles_json(run_dir, tile_index, "
              "y_true, y_predicted) for the held-out group's tiles: the live page draws a heat map and the wrong tiles from them. Each picture needs a one-line caption (caption_text=...). Print the same facts as numbers too (per-class accuracy).")

ANALYSIS_FACTS = ("run_analysis runs a short script of yours on the research data (hard limit 45 s, no training). It is called with "
                  "--out-dir <folder> --data <research npz> --groups <stain_groups.npz> (use argparse for these three). Print a text summary "
                  "(the numbers are what you decide from) and save PNG figures into --out-dir. `from frame import viz` has load_research, load_groups, "
                  "tiles_per_class, tile_grid, confusion_png, bars_png and caption. With show=[file names] (at most 2 of your PNGs) you get "
                  "those pictures back downscaled: use them only for visual questions, such as what confused tiles look like, how staining groups differ "
                  "or whether a suspicious label looks wrong; pictures do not replace numbers.")


SPEED_NOTE_SUPERVISOR = (
    "THIS IS A FAST LIVE DEMO. Each round is ONE training run of about 10 seconds, no repeats. Round 1 is a plain small network as the reference; "
    "every later round changes ONE thing that could make the model less dependent on the staining colours. Never set stop: a human decides when to end. Do not repeat an idea that was tried. Answer briefly: every text field at "
    "most 30 words. Without repeats small differences cannot be told from chance; say so where it matters.")

SPEED_NOTE_RESEARCHER = (
    "FAST LIVE DEMO. Answer the question with ONE script and ONE run. In your FIRST response call write_file AND start_run together. No analyses, no repeat, no reading. "
    "Write at most 45 lines with short comments. frame/speedrun.py does data, training loop, both accuracy numbers, run contract and handover; your script defines only the network and the idea:\n"
    "import torch, torch.nn as nn\nfrom frame import speedrun\n"
    "def make_model(): return nn.Sequential(...)      # in N x 3 x 28 x 28 normalised to about -2..2, out N x 9; use nn.Conv2d layers as modules\n"
    "def augment(x): return x                         # optional, training only, torch ops on the device of x\n"
    "def prepare_input(x): return x                   # optional, applied in training, evaluation AND at the exam; must not depend on other tiles of the batch\n"
    "if __name__ == '__main__':\n    speedrun.run(__file__, globals(), hypothesis='...', what_changed='...', epochs=4, lr=0.005)\n"
    "Keep the __main__ guard. Keep the network below 400,000 parameters and epochs at 3 to 5 (limit 25 s per run). hypothesis and what_changed: one short sentence each.")


def _strict_schema(properties, required):
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


class ApiResearcher:
    TOOLS = [
        {"name": "write_file", "description": "Write a python script into your work folder. Plain file name like train_v2.py. Every version is kept and shown "
                                               "to the people watching, so write readable code with a plain-language header and section comments.",
         "input_schema": _schema(filename=STR, content=STR)},
        {"name": "start_run", "description": "Run a training script from the work folder through the runner (time limit + budget enforced). "
                                              "The script is called with --run-dir and --data (and --seed N when repeat is used) and must write a handover/ folder with "
                                              "predict.py and the run folder files of the run contract. " + run_contract.CONTRACT_TEXT + " " + SPEED_FACTS + " " + PLOT_FACTS +
                                              " repeat=true runs the same script a second time with seed 1 (needs two of the 3 runs of the round); "
                                              "the result then tells you the spread between the two seeds. After the run you get the contract check and the time facts.",
         "input_schema": _strict_schema({"script": STR, "hypothesis": STR, "what_changed": STR, "repeat": {"type": "boolean"}},
                                        ["script", "hypothesis", "what_changed"])},
        {"name": "run_analysis", "description": "Run a short ANALYSIS script of yours on the research data. " + ANALYSIS_FACTS,
         "input_schema": _strict_schema({"script": STR, "name": STR, "caption": STR, "show": {"type": "array", "items": STR}},
                                        ["script", "name", "caption"])},
        {"name": "read_metrics", "description": "Read metrics and result of a finished run, e.g. run_003.", "input_schema": _schema(run=STR)},
    ]
    ALLOWED = {"write_file": ({"filename", "content"}, {"filename", "content"}),
               "start_run": ({"script", "hypothesis", "what_changed"}, {"script", "hypothesis", "what_changed", "repeat"}),
               "run_analysis": ({"script", "name", "caption"}, {"script", "name", "caption", "show"}),
               "read_metrics": ({"run"}, {"run"})}

    def __init__(self, caller):
        self.caller, self.system = caller, _prompt("researcher.md", "playbook_v1.md")

    def comment_on(self, analysis):
        return analysis["text"]

    def _brief(self, state, tools):
        return {"round": state["round"], "budget": state["budget"], "supervisor_critique_of_your_last_round": state.get("critique", ""),
                "explore_findings": [r["text"] for r in state["explore"]],
                "stain_groups_file": state["groups_file"], "leaderboard": [{k: v for k, v in r.items() if k not in ("config", "curve", "confusion")} for r in state["leaderboard"]],
                "template_script": "dry_train_template.py in the project folder shows a working training script that writes the run folder",
                "per_run_time_limit_seconds": tools.time_limit, "speed_facts": SPEED_FACTS, "plot_facts": PLOT_FACTS,
                "analysis_facts": ANALYSIS_FACTS, "run_contract": run_contract.CONTRACT_TEXT}

    def answer_data_questions(self, questions, state, tools: ResearcherTools):
        """Data phase: answer the Supervisor's questions with run_analysis; returns the Researcher's final text (one answer per question)."""
        brief = {**self._brief(state, tools), "questions": questions}
        messages = [{"role": "user", "content": "Answer these questions about the research data with short analysis scripts (tool run_analysis; "
                     "write each script with write_file first). Decide from printed numbers; look at pictures only where the question is visual. "
                     "At most 3 analyses. EVERY analysis saves at least one PNG with `from frame import viz` (tile grids, bar charts) and gives it a caption; "
                     "for a visual question hand 1-2 pictures back with show=[...] and look at them. Finish with one short paragraph per question: the answer, the number behind it, what it means for training.\n"
                     + json.dumps(brief, default=str)}]
        return self._loop(messages, tools, state, [], max_turns=10, purpose="data")

    def speed_round(self, plan, state, tools: ResearcherTools):
        """Live demo: one short script (frame/speedrun.py does the routine part), one run, then done."""
        best, previous = state.get("best"), ""
        if best:
            path = os.path.join(tools.runs_dir, best["run"], "handover", "net_def.py")
            previous = open(path).read() if os.path.exists(path) else ""
        brief = {"round": state["round"], "question": plan["subgoal"], "supervisor_critique_of_your_last_round": state.get("critique", ""),
                 "leaderboard": [{k: r[k] for k in ("run", "what_changed", "val_acc", "imit_acc", "status")} for r in state["leaderboard"]],
                 "script_of_the_best_run_so_far": previous}
        messages = [{"role": "user", "content": SPEED_NOTE_RESEARCHER + "\n" + json.dumps(brief, default=str)}]
        results = []
        self._loop(messages, tools, state, results, max_turns=3, purpose="round", stop_after_run=True)
        for result in results:
            result["usd"] = round(self.caller.last_usd / max(1, len(results)), 4)
        return results

    def run_round(self, plan, state, tools: ResearcherTools):
        if state.get("speedrun"):
            return self.speed_round(plan, state, tools)
        brief = {**self._brief(state, tools), "question_for_this_round": plan["subgoal"]}
        brief["time_advice"] = ("Each run is killed at the per-run limit (it is fixed). Several epochs per run are expected (see speed_facts). "
                                "Prefer ONE run with repeat=true for the decisive comparison over several single runs: one run alone is within the noise.")
        messages = [{"role": "user", "content": "Work on the question of this round with at most 3 runs (a run with repeat=true uses two). "
                     "Look at the data or at the previous run's wrong tiles with run_analysis if that helps to choose the change.\n" + json.dumps(brief, default=str)}]
        results = []
        self._loop(messages, tools, state, results, max_turns=MAX_TOOL_TURNS, purpose="round")
        for result in results:
            result["usd"] = round(self.caller.last_usd / max(1, len(results)), 4)
        return results

    def _loop(self, messages, tools, state, results, max_turns, purpose, stop_after_run=False):
        final_text = ""
        for _ in range(max_turns):
            reply = self.caller.call(self.system, messages, tools=[{**t, "eager_input_streaming": True} for t in self.TOOLS], log=("researcher", purpose, state["round"]))
            messages.append({"role": "assistant", "content": reply.content})
            final_text = _text(reply) or final_text
            calls = [b for b in reply.content if b.type == "tool_use"]
            if reply.stop_reason != "tool_use" or not calls:
                break
            answers = []
            for call in calls:
                try:
                    answers.append({"type": "tool_result", "tool_use_id": call.id, "content": self._execute(call, tools, state, results)})
                except ToolInputError as error:
                    answers.append({"type": "tool_result", "tool_use_id": call.id, "content": f"refused: {error}", "is_error": True})
            messages.append({"role": "user", "content": answers})            # all results of one turn in ONE message
            if stop_after_run and any(r.get("status") == "finished" and not r.get("contract_problems") for r in results):
                break
        return final_text

    @classmethod
    def _execute(cls, call, tools, state, results):
        required, allowed = cls.ALLOWED.get(call.name, (set(), set()))
        if call.name not in cls.ALLOWED or not isinstance(call.input, dict) or not required <= set(call.input) <= allowed:
            raise ToolInputError(f"tool {call.name!r} needs the fields {sorted(required)} (optional: {sorted(allowed - required)})")
        for field, value in call.input.items():            # eager streaming: the API no longer checks the types, so we do
            good = isinstance(value, bool) if field == "repeat" else isinstance(value, list) and all(isinstance(v, str) for v in value) if field == "show" else isinstance(value, str)
            if not good:
                raise ToolInputError(f"field {field!r} of tool {call.name!r} has the wrong type")
        if call.name == "write_file":
            return tools.write_file(**call.input)
        if call.name == "read_metrics":
            return tools.read_metrics(**call.input)
        if call.name == "run_analysis":
            return tools.run_analysis(**call.input)
        result = tools.start_run(round_number=state["round"], **call.input)
        results.append(result)
        if result.get("repeat_result"):
            results.append(result["repeat_result"])
        return tools.message_for_model(result)


def make_api_brains(ledger_path, events_path=None, model=MODEL, speedrun=False):
    caller = _Caller(ledger_path, events_path, model, speedrun)
    return ApiSupervisor(caller), ApiResearcher(caller)
