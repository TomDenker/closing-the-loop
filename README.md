# Closing the Loop

**An AI agent team doing machine learning research in computational pathology, live.**

A Supervisor asks a research question, a Researcher writes its own training code and trains small neural networks on tissue tiles, the Supervisor
criticises the result, and that critique (plus the best script so far) goes into the next round. At the end the team commits a forecast, and only
then a closed exam set is opened, exactly once. A Communicator narrates what happens, with real tiles, learning curves, cost and the real activations
inside the networks. Built at a Claude Build Day with Claude Code; Claude Fable 5.2 runs inside it.

## Why
A model that looks excellent on images of its own hospital can fail on slides stained elsewhere. An automated researcher that can look at its test set
would fool itself. So the agents are judged on a staining group held out of training, do not get the exam tiles, and have to write down a forecast first.

## Roles
| role | runs on | does |
|---|---|---|
| Supervisor | Claude Fable 5.2 | plans rounds, reads hints from viewers, criticises, commits the forecast |
| Researcher | Claude Fable 5.2 | writes and runs training code through guarded tools (no shell) |
| Communicator | Claude Fable 5.2 | explains, presents the final slides; reads only, cannot influence the research |
| Runner, Examiner | plain programs | time and dollar limits; open the exam once |

Networks are trained locally with PyTorch (Apple graphics chip if present, else CUDA or CPU). Voice: OpenAI text-to-speech (optional) or the Mac's own voices.

## Honest limits
- All exam numbers so far come from a **stand-in exam** (the 5 % of hospital-1 tiles whose staining differs most), not from hospital 2. An early
  prototype of this project was once scored on the real PathMNIST test set (87.3 %); the agents of this system have not been given that set.
- Examples: long run 86 % forecast, 86.4 % result; two-minute demo 72.0 % forecast, 72.8 % result. Demo runs are seconds long and without repeats, so small
  differences are noise, and often the plain baseline wins.
- This is automated ML research, not a model that improves itself: Claude's weights and prompts stay fixed. It is no medical product.

## Try it
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt      # Python 3.12
source .venv/bin/activate
python3 prepare_data.py --no-exam       # PathMNIST from Zenodo (206 MB), without the hospital-2 tiles
python3 make_standin.py                 # rehearsal data
python3 tests/test_frame.py && python3 tests/test_loop.py && python3 tests/test_visible.py && python3 tests/test_guardrails.py
PACE=0 ROUNDS=3 bash demo_dry.sh        # the loop and page without any key
```
Live demo with Claude (costs a few dollars, capped at 8 + 3):
```
cp local_key.example.sh local_key.sh && chmod +x local_key.sh     # adapt it: where your key comes from
python3 prepare_display.py              # 82 MB, sharp training tiles, for display only
bash demo_live.sh                       # http://127.0.0.1:8812/  Start -> Present results -> Restart, key F = full screen
```

## Where to look
`orchestrator.py` (loop) - `brains_api.py` (the agents) - `researcher_tools.py`, `runner.py`, `exam_guard.py`, `examiner.py` (guards) - `frame/speedrun.py`
(training and the look into the network) - `show.py`, `intro.py`, `voice.py` (narration) - `server.py`, `web/index.html` (page) - `FRAME.md` (technical contract).
`loop.py`, `train.py`, `space.py`, `final_test.py`, `dashboard.py` are an older starter, kept for reference.

## Data
PathMNIST, MedMNIST v2 (Yang et al., Scientific Data 2023), Zenodo 10519652, CC BY 4.0; tiles from Kather et al., NCT-CRC-HE-100K. No data is in this repository.
