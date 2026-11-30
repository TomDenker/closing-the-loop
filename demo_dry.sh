#!/bin/bash
# demo_dry.sh - the whole product WITHOUT a key: stand-in data, dry brains, 5 rounds of short real trainings,
# live page on a free local port, exam on the STAND-IN exam at the end. Takes about 3-4 minutes on the Mac.
#   bash demo_dry.sh            (open the printed address in a browser; send hints while it runs)
#   PACE=2 bash demo_dry.sh     (pause after every event so the page is easier to watch)
set -e
cd "$(dirname "$0")"
OUT=${OUT:-scratch_demo_$(date +%H%M%S)}
python3 -c "import numpy" 2>/dev/null || { echo "python3 with numpy/torch needed (miniforge python)"; exit 1; }
DATA=${DATA:-data/research_standin/pathmnist_trainval.npz}; EXAM=${EXAM:-data/exam_standin/pathmnist_test.npz}   # DATA / EXAM: absolute paths when the data lives in another checkout
[ -f "$DATA" ] || { echo "stand-in data missing: run  python3 make_standin.py"; exit 1; }
mkdir -p "$OUT"
python3 server.py --search-dir "$OUT" --port "${PORT:-0}" > "$OUT/server.out" 2>&1 &
SERVER=$!
python3 communicator.py --search-dir "$OUT" --data "$DATA" --brain scripted > "$OUT/communicator.out" 2>&1 &
COMM=$!
trap 'kill $SERVER $COMM 2>/dev/null' EXIT
sleep 1; cat "$OUT/server.out"
echo "search folder: $OUT"
python3 orchestrator.py --search-dir "$OUT" --brain dry --rounds "${ROUNDS:-5}" --total-seconds 400 --usd 20 --time-limit 90 --patience 4 --pace "${PACE:-1}" --data "$DATA" --exam "$EXAM"
wait $COMM 2>/dev/null
echo "--- done. EXAM_RESULT:"; cat "$OUT/EXAM_RESULT.json" | head -20
# NOTE 2026-11-30: an `if` instead of `[ ... ] && { ... }`, which made the script end with exit code 1 after a successful demo
if [ -n "$KEEP_SERVER" ]; then echo "page stays up (Ctrl-C to stop): see PAGE line above"; trap - EXIT; wait $SERVER; fi
