#!/bin/bash
# demo_live.sh - the live demo: opens the page with a START button. Pressing it starts the agent loop (run_speedrun.sh); it runs until
# "Present results" is pressed or 8 + 3 dollars are used up.
cd "$(dirname "$0")"
PY=.venv/bin/python; IDLE=scratch_demo_idle
if [ ! -f "$IDLE/display.json" ]; then                      # pictures for the waiting screen (code only, no model call)
  "$PY" -c "import os,explore,display; S=os.path.abspath('$IDLE'); D='data/research_standin/pathmnist_trainval.npz'; os.makedirs(S+'/work/explore',exist_ok=True); explore.run_all(D,S+'/work/explore',only=('stain_batches',)); display.prepare(S,D,S+'/work/explore/stain_groups.npz')" > /dev/null
fi
[ -f "$IDLE/intro.json" ] || ./local_key.sh "$PY" intro.py --search-dir "$IDLE" > /dev/null || "$PY" intro.py --search-dir "$IDLE" > /dev/null   # the introduction, written once
# the voice: its own process with the OpenAI key; without it the best voices of this Mac speak
# (optional) ./local_voice_key.sh runs a command with OPENAI_API_KEY set, like local_key.sh does for Anthropic
if [ -x ./local_voice_key.sh ]; then
  ./local_voice_key.sh "$PY" voice.py --prewarm "$IDLE/intro.json" > scratch_voice.out 2>&1 &
else
  "$PY" voice.py --prewarm "$IDLE/intro.json" > scratch_voice.out 2>&1 &
fi
trap 'pkill -f "voice.py --prewarm"' EXIT INT TERM
"$PY" server.py --search-dir "$IDLE" --port "${PORT:-8812}" --start-script run_speedrun.sh
