#!/bin/bash
# run_speedrun.sh <search folder> - the live demo run (short rounds until "Present results" is pressed) with Claude Fable 5.2 on REHEARSAL data (called by the Start button, see demo_live.sh).
# Caps: 8 dollars for Supervisor + Researcher, 3 dollars for the Communicator. The key reaches only these two processes (local_key.sh).
cd "$(dirname "$0")"
PY=.venv/bin/python; OUT=$1; DATA=data/research_standin/pathmnist_trainval.npz
[ -x ./local_key.sh ] || { echo "no ./local_key.sh"; exit 1; }
./local_key.sh "$PY" communicator.py --search-dir "$OUT" --data "$DATA" --brain api --usd 3 --scripted-cards --poll 0.5 > "$OUT/communicator.out" 2>&1 &
./local_key.sh "$PY" orchestrator.py --search-dir "$OUT" --brain api --model claude-fable-5-2 --rounds 60 --speedrun --total-seconds 1800 --time-limit 25 --usd 8 --patience 99 --data "$DATA" --exam data/exam_standin/pathmnist_test.npz
wait
