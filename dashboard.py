"""
dashboard.py - writes ONE self-contained page, dashboard.html, from runs/log.jsonl (no internet needed).

  python3 dashboard.py --watch          # rewrites the page every 5 s while the loop runs; open it in a browser
  python3 dashboard.py                  # write it once

The page itself reloads every 5 s (meta refresh). Shows: validation accuracy per round (line), the best so far,
for every round what the agent changed and why, and - once final_test.py has run - validation / test / published
numbers side by side.
"""
import argparse, html, json, os, time

import space

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = list(space.SPACE)


def read_rows(runs_dir):
    path = os.path.join(runs_dir, "log.jsonl")
    return [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []


def what_changed(rows, i):
    """Plain-words list of the settings that differ from the previous round (round 1: the starting point)."""
    if i == 0:
        return "starting point (baseline)"
    before, now = rows[i - 1]["config"], rows[i]["config"]
    diffs = [f"{k}: {before[k]} -> {now[k]}" for k in KEYS if before.get(k) != now.get(k)]
    return "; ".join(diffs) or "no change"


def line_chart(rows):
    w, h, left, bottom, top = 760, 300, 60, 40, 20
    if not rows:
        return "<p>No rounds yet.</p>"
    accs = [r["val_acc"] for r in rows]
    lo = max(0.0, min(accs) - 0.02); hi = min(1.0, max(accs) + 0.01)
    if hi - lo < 0.02: lo = hi - 0.02
    x = lambda i: left + (w - left - 20) * (i / max(1, len(rows) - 1) if len(rows) > 1 else 0.5)
    y = lambda v: top + (h - top - bottom) * (1 - (v - lo) / (hi - lo))
    best, best_line = [], -1
    for a in accs:
        best_line = max(best_line, a); best.append(best_line)
    svg = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="validation accuracy per round">']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        svg.append(f'<line x1="{left}" x2="{w-20}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#ddd"/>'
                   f'<text x="{left-6}" y="{y(v)+4:.1f}" font-size="12" text-anchor="end">{v*100:.1f}%</text>')
    pts = " ".join(f"{x(i):.1f},{y(a):.1f}" for i, a in enumerate(accs))
    bpts = " ".join(f"{x(i):.1f},{y(a):.1f}" for i, a in enumerate(best))
    svg.append(f'<polyline points="{bpts}" fill="none" stroke="#999" stroke-width="2" stroke-dasharray="6 4"/>')
    svg.append(f'<polyline points="{pts}" fill="none" stroke="#1f77b4" stroke-width="3"/>')
    for i, a in enumerate(accs):
        svg.append(f'<circle cx="{x(i):.1f}" cy="{y(a):.1f}" r="5" fill="#1f77b4"/>'
                   f'<text x="{x(i):.1f}" y="{h-18}" font-size="12" text-anchor="middle">round {rows[i]["round"]}</text>')
    svg.append(f'<text x="{left}" y="14" font-size="12" fill="#1f77b4">validation accuracy per round</text>'
               f'<text x="{left+230}" y="14" font-size="12" fill="#777">dashed: best so far</text></svg>')
    return "".join(svg)


def final_block(runs_dir):
    path = os.path.join(runs_dir, "FINAL_TEST.json")
    if not os.path.exists(path):
        return "<p class='note'>Final test not run yet (the search may only look at validation data).</p>"
    f = json.load(open(path)); ref = f["reference"]
    row = lambda name, acc, auc, note: f"<tr><td>{name}</td><td>{acc*100:.1f} %</td><td>{auc:.3f}</td><td>{note}</td></tr>"
    return ("<table><tr><th></th><th>accuracy</th><th>AUC</th><th></th></tr>"
            + row("validation (same hospital)", f["val_acc"], f["val_auc"], "what the agent optimised")
            + row(f"TEST (other hospital, n={f['n_test']})", f["test_acc"], f["test_auc"], f"run {f['run_id']}, evaluated once")
            + row("published ResNet-18 (28 px)", ref["test_acc"], ref["test_auc"], "MedMNIST v2, test set")
            + "</table>")


def build(runs_dir):
    rows = read_rows(runs_dir)
    best = max(rows, key=lambda r: r["val_acc"]) if rows else None
    cards = []
    for i, r in enumerate(rows):
        cards.append(f"<tr><td>{r['round']}</td><td>{r['val_acc']*100:.2f} %</td><td>{html.escape(what_changed(rows, i))}</td>"
                     f"<td>{html.escape(r['reason'])}</td><td>{r['run_seconds']:.0f} s</td></tr>")
    head = (f"best so far: round {best['round']} with {best['val_acc']*100:.2f} % validation accuracy" if best else "waiting for round 1")
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="5">
<title>Autonomous AutoML pathologist</title><style>
body{{font-family:-apple-system,Helvetica,Arial,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#222}}
h1{{font-size:26px;margin-bottom:4px}} .sub{{color:#666;margin-bottom:16px}} table{{border-collapse:collapse;width:100%;margin:8px 0 24px}}
th,td{{border-bottom:1px solid #ddd;padding:6px 8px;text-align:left;vertical-align:top;font-size:15px}} th{{background:#f4f4f4}}
.note{{color:#a60}} .best{{font-size:20px;font-weight:600;margin:8px 0}}</style></head><body>
<h1>Autonomous AutoML pathologist</h1>
<div class="sub">PathMNIST tiles, 9 tissue classes. The agent sees training and validation data only; the test set (other hospital) is used once at the end. Updated {time.strftime('%H:%M:%S')}.</div>
<div class="best">{head}</div>{line_chart(rows)}
<h2>What the agent changed, and why</h2>
<table><tr><th>round</th><th>val. acc.</th><th>change</th><th>agent's reason</th><th>run time</th></tr>{''.join(cards)}</table>
<h2>Final test</h2>{final_block(runs_dir)}</body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", default=os.path.join(HERE, "runs"))
    parser.add_argument("--out", default=os.path.join(HERE, "dashboard.html"))
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        open(args.out, "w").write(build(args.runs_dir))
        if not args.watch:
            print("wrote", args.out); break
        time.sleep(5)
