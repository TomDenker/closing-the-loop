# Playbook v1 - the short method the Researcher starts from

1. Measure first: run the baseline, note validation accuracy and the accuracy on a held-out staining-colour group (the gap is the problem).
2. Get to know the data (about 15 minutes of budget): class mix, colour groups, which classes get confused. Every claim needs a check.
3. Attack the gap before raising validation accuracy: stain and colour augmentation, grey-scale or colour-jitter tests, normalisation per tile.
4. Change one thing per run. Write the hypothesis before the run and the verdict after it.
5. Prefer validation schemes that imitate a new hospital over plain random validation; report both numbers.
6. Keep runs short (under 2 minutes); use the best idea of the round as the base of the next.
7. Stop tuning when three rounds gain less than 0.3 points; spend the rest on a stronger final training of the best idea and the handover folder.
8. Write a three-line lesson after each round (what worked, what did not, what to try next).

## How a later playbook version would be adopted (spec only, no code)
- After every few rounds the Supervisor distils the lesson notes into a proposed playbook v2 (a diff against v1 with a reason per change).
- Adoption needs a head-to-head round: the Researcher runs the same budget once under v1 and once under v2, same data and seeds, validation
  plus imitation-hospital numbers only, never the exam.
- v2 is adopted only if it beats v1 on the imitation-hospital number by more than the run-to-run noise (measure the noise by repeating v1 once).
- Otherwise v2 is dropped and the reason is logged; v1 stays.
- The page shows the diff v1 -> v2, the two numbers and the verdict (`decision` event).
- Only playbook and tools may change this way; the frame (data access, runner, ledger, examiner) never does.
- With 30-60 runs the evidence will be thin: present it as a mechanism, not as proof.
