#!/bin/bash
# Smoke test of the whole frame on the STAND-IN data only (never the real exam file).
# Steps: ledger -> forecast -> baseline run through the runner -> one-shot exam on the stand-in exam.
# Takes under a minute on the Mac. Needs data/research_standin and data/exam_standin (python3 make_standin.py).
set -e
cd "$(dirname "$0")"
OUT=scratch_smoke_$(date +%H%M%S)
python3 -c "from frame import ledger; ledger.create('$OUT/budget.json', 600, 20)"
python3 runner.py --script baseline_train.py --run-dir $OUT/runs/baseline --data data/research_standin/pathmnist_trainval.npz \
  --ledger $OUT/budget.json --time-limit 120 --events $OUT/events.jsonl --hypothesis "baseline smoke test"
python3 examiner.py forecast --search-dir $OUT --expected 0.85 --low 0.75 --high 0.92
python3 examiner.py exam --search-dir $OUT --handover $OUT/runs/baseline/handover --exam data/exam_standin/pathmnist_test.npz
echo "--- ledger:"; cat $OUT/budget.json
echo "--- second exam must be refused:"
python3 examiner.py exam --search-dir $OUT --handover $OUT/runs/baseline/handover --exam data/exam_standin/pathmnist_test.npz || true
echo "--- events:"; cut -c1-150 $OUT/events.jsonl
