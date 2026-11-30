#!/bin/bash
# run_api.sh - start the live page, the Science Communicator and the agent loop WITH Claude (API), on REHEARSAL data.
#   bash run_api.sh                 6 rounds, 5 dollars, stand-in exam at the end
#   ROUNDS=4 USD=3 MODEL=claude-sonnet-5-5 bash run_api.sh      cheaper demo: Supervisor + Researcher on Sonnet 5.5 (default model: claude-opus-5-5)
# Three processes: page server (no key), Communicator + live show (claude-fable-5-2, own cap COMM_USD, default 4 dollars), loop. The key reaches ONLY the loop and the
# Communicator process, as an environment variable of that process. Never `export` the key in a shell: every Claude Code session started
# from that shell would then bill the API credit instead of the subscription.
#   - give it for this one command only:   ANTHROPIC_API_KEY=sk-... bash run_api.sh
#   - or keep a private, untracked helper `./local_key.sh` (git-ignored) that runs the command it is given with the key in
#     ANTHROPIC_API_KEY, e.g. from your password manager or keychain. Without either, the script stops.
# The real exam is NOT used here (stage only: see README "real exam"). Stop the Communicator: touch $OUT/communicator.stop
# DATA / EXAM: absolute paths when the data lives in another checkout.
set -e
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}; [ -x "$PY" ] || PY=python3
OUT=${OUT:-scratch_live_$(date +%H%M%S)}; mkdir -p "$OUT"
DATA=${DATA:-data/research_standin/pathmnist_trainval.npz}; EXAM=${EXAM:-data/exam_standin/pathmnist_test.npz}
"$PY" server.py --search-dir "$OUT" --port "${PORT:-8811}" > "$OUT/server.out" 2>&1 &
SERVER=$!; trap 'echo "page server still running (pid '$SERVER'); stop it with: kill '$SERVER'"' EXIT
sleep 1; cat "$OUT/server.out"; echo "search folder: $OUT"
MODEL_ARGS=(); [ -n "$MODEL" ] && MODEL_ARGS=(--model "$MODEL")
LOOP=("$PY" orchestrator.py --search-dir "$OUT" --brain api --rounds "${ROUNDS:-6}" --total-seconds "${SECONDS_TOTAL:-900}" --usd "${USD:-5}" --time-limit "${TIME_LIMIT:-90}" --patience 4 --pace 0 --data "$DATA" --exam "$EXAM" "${MODEL_ARGS[@]}")
COMM=("$PY" communicator.py --search-dir "$OUT" --data "$DATA" --brain api --usd "${COMM_USD:-4}")
if [ -n "$ANTHROPIC_API_KEY" ]; then
  "${COMM[@]}" > "$OUT/communicator.out" 2>&1 &
  "${LOOP[@]}"
elif [ -x ./local_key.sh ]; then
  ./local_key.sh "${COMM[@]}" > "$OUT/communicator.out" 2>&1 &
  ./local_key.sh "${LOOP[@]}"
else
  echo "No key: run as  ANTHROPIC_API_KEY=sk-... bash run_api.sh   (for this one command only), or add ./local_key.sh"; exit 1
fi
echo "--- done. Result of the rehearsal exam:"; head -20 "$OUT/EXAM_RESULT.json"
