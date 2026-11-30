# FRAME - the fixed plumbing (built before the event)

What is fixed here is the plumbing, not the science. The Researcher writes its own training code; the frame
only says where data comes from, how a run reports, how long it may take, and how the final exam works.

## Data (never in git, folder `data/`)
| file | content | who may read it |
|---|---|---|
| `data/research/pathmnist_trainval.npz` | PathMNIST 28 px, hospital 1: arrays `train_*`, `val_*` ONLY | agents |
| `~/Projekte/automl-pathologist-EXAM/pathmnist_test.npz` | hospital 2: arrays `test_*` ONLY. **Outside the project folder** (moved there 2026-11-29, sha-256 `170b2b6e...8bd2` unchanged, file mode read-only) | the Examiner, once, on stage |
| `data/research_standin/`, `data/exam_standin/` | rehearsal versions, made by `make_standin.py` from hospital 1 only (the group with the most different staining colour is the "other hospital") | rehearsals |
Images are uint8 N x 28 x 28 x 3, labels N x 1 (9 tissue classes). Dataset: PathMNIST, CC BY 4.0 (Zenodo 10519652).
Rule: the real exam file is never opened before the stage, not even to look. **Limit of this frame, stated plainly:** on one laptop the
exam file is separated by LOCATION (a folder outside the project) and by checks (`exam_guard.py`): the runner refuses any training script
whose path, run folder, data path or arguments point into that folder, or whose text names the folder or the exam arrays; the Researcher
of the API loop has only three tools (write a file in its work folder, start a run, read metrics) and no shell. This is NOT operating-system
isolation: a script that assembles the path from pieces, or a person/agent with a free shell, can still read the file. In a cloud session the
exam file simply is not mounted into the research environment. The folder can be moved with the environment variable `AUTOML_EXAM_DIR`.

## 1. Run folder (every training run writes it; `frame/run_logger.py` does it for you)
- `config.json` the settings; `metrics.jsonl` one line per epoch: `epoch, seconds, train_loss, val_acc, val_auc`;
- `result.json` `status, best_val_acc, best_epoch, final_val_acc, final_val_auc, seconds, n_params, hypothesis, what_changed`;
- plots (png) optional. A run without `result.json` counts as failed.
- **Run contract (`run_contract.py`, checked after every run):** `result.json` needs `best_val_acc`, `final_val_acc` AND `imit_acc` (held-out staining group), numbers 0-1, `n_params` one whole number or null; `metrics.jsonl` epoch lines need `epoch, val_acc, imit_acc`. A finished run that breaks it is `invalid` (no score, cannot be handed over); the Researcher is told the exact missing fields and has one retry per round.
- **Handover choice (`state_view.choose_handover`):** the run with the best `imit_acc`, never the best ordinary validation; the Supervisor's `handover` decision event says which run and why.

## 2. Runner (`runner.py`)
`python3 runner.py --script my_train.py --run-dir runs/run_007 --data data/research/pathmnist_trainval.npz --ledger budget.json --time-limit 120 --events events.jsonl`
The script is called as `python3 my_train.py --run-dir <dir> --data <path>`. Hard time limit (also capped by the seconds left
in the ledger) kills the whole process group; the run is then marked `failed` with `error_tail` (last output lines).
Refuses exam paths (also the exam folder outside the project, see `exam_guard.py`) and an empty ledger. Keys and tokens are removed from the script's environment.
**Budget ledger** = one file `budget.json`: `total_seconds, spent_seconds, total_usd, spent_usd` (`frame/ledger.py`; the runner adds
training seconds, whoever calls the model adds dollars with `ledger.add_usd`).

## 3. Examiner (`examiner.py`)
1. `python3 examiner.py forecast --search-dir S --expected 0.88 --low 0.82 --high 0.92` before the exam (writes `S/forecast.json`).
2. The Researcher hands over a folder `H/` with `predict.py` exposing `predict(images) -> probabilities N x 9`, plus its weights
   (see `baseline_predict.py` for a working example).
3. `python3 examiner.py exam --search-dir S --handover H --exam <exam npz>` writes `S/EXAM_RESULT.json` (accuracy next to the forecast,
   inside-range yes/no) and the lock `S/EXAM_LOCK`. A second exam for the same `S` is refused, also after a crash.
Rehearsal: the stand-in exam is the DEFAULT of `examiner.py exam` (`data/exam_standin/pathmnist_test.npz`); use an own search folder. Real exam: `data/exam/pathmnist_test.npz`, once.

## 4. Baseline (`baseline_train.py`, `baseline_predict.py`)
Tiny 3-block CNN, flips only. Starting point and safety net; the Researcher may rewrite it. Smoke size runs in ~5 s on the Mac.

## 5. Event log (`frame/events.py`, one file `events.jsonl`)
`{"ts", "role", "kind", "payload"}`; roles `supervisor, researcher, examiner, runner, human, system`; kinds
`hypothesis, run_started, epoch, run_finished, note, decision, hint, forecast, exam`. The runner and examiner write their events themselves;
the page reads only this file, a later cloud adapter writes the same lines.

## Check it
`python3 tests/test_frame.py` (guards, 5 s) and `./smoke_test.sh` (baseline -> forecast -> exam on STAND-IN data, ~10 s).
`final_test.py`, `loop.py`, `space.py`, `train.py` are the older starter (fixed search space, `claude -p` loop); `examiner.py` replaces `final_test.py`.

## 6. Loop and page (added on branch `loop-page`; may be replaced by what the team builds at the event)
- `orchestrator.py` the loop (phase 0 "get to know the data" with `explore.py`, then rounds of Supervisor -> Researcher -> runner -> Supervisor, stop rules,
  forecast, one-shot exam). `brains.py` = dry brain (scripted, no model call); `brains_api.py` = API brain (UNTESTED, needs a key); `researcher_tools.py` = the
  Researcher's three validated tools; `state_view.py` leaderboard rows; `staining.py` hidden staining groups; `dry_train_template.py` script the dry Researcher edits.
- `server.py` + `web/index.html`: the live page (stdlib only, 127.0.0.1 only, no key); hints become `hint` events. `bash demo_dry.sh` runs everything without a key.
- The events keep the format of section 5; extra payload fields (`round`, `phase`, `hints_used`, `run`, `analysis`) are additions the page uses. The leaderboard
  number is `imit_acc` (accuracy on the held-out staining group), next to `val_acc`.
- Check: `python3 tests/test_loop.py` (stop rules, hints, tool guards, exam-folder guard, server).
