"""
communicator.py - the fourth role, the "Science Communicator": the live front end. A SEPARATE process, started next to the loop.

  python3 communicator.py --search-dir S --data data/research_standin/pathmnist_trainval.npz [--brain api|scripted] [--usd 0.5]

What it does, in plain steps:
 1. It only READS: events.jsonl, the run folders (metrics.jsonl while a run is going, result.json, optional confusion.json /
    wrong_tiles.json) and the analyses. It writes ONLY its own files: S/communicator.jsonl (one "card" per line) and S/communicator/
    (the pictures). It never writes into events.jsonl, so Supervisor and Researcher never read anything of it. No exam access.
 2. Triggers: data analysis finished, run started, run finished, Supervisor question / lesson, forecast, exam. For each it builds a SMALL
    digest (plain text, only facts from files) and asks the model (MODEL below, effort low) for a headline (max 12 words),
    a text (max 35 words), an illustration from a MENU of what is available right now, and a caption (max 20 words).
    The words are checked in code: every number in the text must appear in the digest, else the scripted text is used instead.
 3. Epoch lines: NO model call. While a run is going the live curve (a picture drawn by code) is redrawn from metrics.jsonl.
 4. ILLUSTRATIONS ARE DRAWN BY CODE from files (so numbers cannot be wrong) or are tile pictures made from the research tiles:
    live curve, gap bars, confusion heat map, forecast range / exam result (SVG); tiles per class / per staining group, colour-jitter
    before/after, the last run's wrong tiles, the Researcher's own analysis figures (PNG).
 5. --brain scripted: the same cards with scripted wording, no model call, no key (the dry demo).
Stop it with:  touch S/communicator.stop   (it also ends by itself shortly after the "Search finished" note).
The key (brain api) is read from ANTHROPIC_API_KEY by the SDK, exactly like the orchestrator; the page server never gets it.
"""
import argparse
import html
import json
import os
import re
import shutil
import time

import numpy as np

import exam_guard
import show
from frame import events as event_log

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "claude-fable-5-2"                            # cards AND live show; a cheaper one: --model claude-haiku-5-5
BLUE, ORANGE = "#2a78d6", "#eb6834"                   # validated pair: ordinary validation / held-out staining group
CLASS_SHORT = ["adipose", "background", "debris", "lymphocytes", "mucus", "smooth muscle", "normal mucosa", "stroma", "tumour"]
MENU_TEXT = {
    "live_curve": "live learning curve of a run (ordinary validation vs held-out staining group, per epoch)",
    "gap_bars": "bars per finished run: ordinary validation next to held-out staining group (the gap is the point of the project)",
    "confusion_heatmap": "heat map of which tissue classes the last run mixes up on the held-out group",
    "wrong_tiles": "example tiles the last run got wrong on the held-out group",
    "tile_grid_classes": "example tiles of every tissue class (what the data looks like)",
    "tile_grid_groups": "example tiles per staining group (how the hidden 'hospitals' differ in colour)",
    "augmentation_before_after": "the same tiles before and after a colour change (what colour augmentation does)",
    "analysis_figure": "a figure the Researcher saved from its own data analysis",
    "forecast_range": "the team's forecast range for the new hospital, drawn before the exam",
    "forecast_vs_result": "forecast range next to the exam result",
}
SYSTEM = """You are the Science Communicator of a small research team of AI agents. A Supervisor asks questions, a Researcher writes and runs
machine-learning experiments on small pathology image tiles from one hospital, and at the end an Examiner tests the best model ONCE on tiles the team
never saw. You tell people who are NOT machine-learning experts what is happening, live.
Rules:
- Plain words, no jargon without a half-sentence of explanation. Say what was asked or done, what came out, what it means. Setbacks are said plainly.
- Use ONLY numbers that appear in the digest. Never estimate, never add a number of your own.
- 'Ordinary validation' = tiles like the training tiles. 'Held-out staining group' = tiles with a different staining colour, the stand-in for a new hospital.
- headline: at most 12 words. text: at most 35 words. caption: at most 20 words (what the picture shows).
- Choose ONE illustration, only from the list "available illustrations" in the digest.
- Answer with ONE JSON object and nothing else: {"headline": "...", "text": "...", "illustration": "<name>", "caption": "..."}"""


# ------------------------------------------------------------------ small helpers
def words(text, limit):
    parts = str(text or "").split()
    return " ".join(parts[:limit]) + ("..." if len(parts) > limit else "")


def pct(x):
    return "-" if x is None else f"{x * 100:.1f}"


def read_json(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


NUMBER = re.compile(r"\d+(?:\.\d+)?")


def number_forms(token):
    """Spellings of one digest number that count as the same number: 90.0 -> 90.0, 90, rounded; 005 -> 5; 0.898 stays 0.898."""
    forms = {token, token.lstrip("0") or "0"}
    value = float(token)
    forms |= {str(int(value)) if value == int(value) else token, f"{value:g}"}
    if value >= 1:
        forms.add(str(round(value)))                  # a rounded percentage is the same number, said shorter
    return forms


def numbers_are_from_digest(text, digest):
    allowed = set()
    for token in NUMBER.findall(digest):
        allowed |= number_forms(token)
    return all(n in allowed for n in NUMBER.findall(text))


# ------------------------------------------------------------------ drawing by code: SVG
SVG_STYLE = ("<style>text{font-family:-apple-system,Helvetica,Arial,sans-serif}.axis{font-size:11px;fill:#52514e}"
             ".value{font-size:12px;fill:#0b0b0b;font-weight:600}.legend{font-size:12px;fill:#52514e}.big{font-size:15px;font-weight:700}"
             ".small{font-size:10px;fill:#52514e}</style>")


def svg_wrap(width, height, body, label):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{html.escape(label)}">'
            f'{SVG_STYLE}<rect width="{width}" height="{height}" rx="10" fill="#fcfcfb"/>{body}</svg>')


def svg_live_curve(run, rows, hypothesis="", status="running", elapsed=None, limit=None):
    """Learning curve of ONE run, per epoch: ordinary validation (blue) and held-out staining group (orange), end values labelled."""
    width, height, left, right, top, bottom = 640, 380, 52, 210, 54, 44
    pts = [(r["epoch"], r.get("val_acc"), r.get("imit_acc")) for r in rows if r.get("val_acc") is not None]
    body = [f'<text x="{left}" y="22" class="big">{html.escape(run.replace("_", " "))}: ' +
            ("training now" if status == "running" else status) + "</text>"]
    sub = f"epoch {pts[-1][0] if pts else 0}" + (f" - {elapsed:.0f} s of {limit:.0f} s used" if elapsed is not None and limit else "")
    body.append(f'<text x="{left}" y="40" class="legend">{html.escape(sub)}</text>')
    values = [v for _, a, b in pts for v in (a, b) if v is not None]
    lo = max(0.0, (int((min(values) - 0.05) * 10) / 10)) if values else 0.5
    hi = 1.0
    px = lambda e: left + (e - 1) / max(1, (max(p[0] for p in pts) if len(pts) > 1 else 2) - 1) * (width - left - right)
    py = lambda v: top + (1 - (v - lo) / (hi - lo)) * (height - top - bottom)
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        body.append(f'<line x1="{left}" x2="{width - right}" y1="{py(v):.1f}" y2="{py(v):.1f}" stroke="#e4e3df"/><text x="{left - 6}" y="{py(v) + 4:.1f}" text-anchor="end" class="axis">{v * 100:.0f}%</text>')
    body.append(f'<text x="{(left + width - right) / 2}" y="{height - 10}" text-anchor="middle" class="axis">epoch</text>')
    if not pts:
        body.append(f'<text x="{(left + width - right) / 2}" y="{height / 2}" text-anchor="middle" class="legend">waiting for the first epoch ...</text>')
    for idx, colour, label in ((1, BLUE, "ordinary validation"), (2, ORANGE, "held-out staining group")):
        series = [(q[0], q[idx]) for q in pts if q[idx] is not None]
        if not series:
            continue
        path = " ".join(("M" if i == 0 else "L") + f"{px(e):.1f},{py(v):.1f}" for i, (e, v) in enumerate(series))
        body.append(f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')
        for e, v in series:
            body.append(f'<circle cx="{px(e):.1f}" cy="{py(v):.1f}" r="4.5" fill="{colour}" stroke="#fcfcfb" stroke-width="2"><title>{label}, epoch {e}: {v * 100:.1f} %</title></circle>')
        e, v = series[-1]
        body.append(f'<text x="{px(e) + 9:.1f}" y="{py(v) + 4:.1f}" class="value" style="fill:{colour}">{v * 100:.1f}%</text>')

    body.append(f'<rect x="{width - right + 66}" y="{top}" width="10" height="10" rx="2" fill="{BLUE}"/><text x="{width - right + 82}" y="{top + 9}" class="legend">ordinary</text>'
                f'<text x="{width - right + 82}" y="{top + 22}" class="legend">validation</text>'
                f'<rect x="{width - right + 66}" y="{top + 40}" width="10" height="10" rx="2" fill="{ORANGE}"/><text x="{width - right + 82}" y="{top + 49}" class="legend">held-out</text>'
                f'<text x="{width - right + 82}" y="{top + 62}" class="legend">staining group</text>')
    return svg_wrap(width, height, "".join(body), f"learning curve of {run}")


def svg_gap_bars(runs):
    """Grouped bars per finished run: ordinary validation (blue) next to held-out staining group (orange)."""
    names = [n for n, r in runs.items() if r["val"] is not None and r["held_out"] is not None]
    if not names:
        return None
    width, height, left, bottom, top = 640, 380, 52, 44, 54
    plot_h = height - bottom - top
    group_w = (width - left - 16) / len(names)
    bar_w = min(54, group_w / 2 - 8)
    body = [f'<text x="{left}" y="22" class="big">How well each run does, and how much it drops on new colours</text>']
    body.append(f'<rect x="{left}" y="34" width="10" height="10" rx="2" fill="{BLUE}"/><text x="{left + 15}" y="43" class="legend">ordinary validation</text>'
                f'<rect x="{left + 150}" y="34" width="10" height="10" rx="2" fill="{ORANGE}"/><text x="{left + 165}" y="43" class="legend">held-out staining group (stand-in for a new hospital)</text>')
    for tick in (0, 25, 50, 75, 100):
        y = top + plot_h * (1 - tick / 100)
        body.append(f'<line x1="{left}" x2="{width - 8}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e4e3df"/><text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" class="axis">{tick}%</text>')
    for i, name in enumerate(names):
        center = left + group_w * (i + 0.5)
        for j, (key, colour, label) in enumerate((("val", BLUE, "ordinary validation"), ("held_out", ORANGE, "held-out staining group"))):
            value = runs[name][key] * 100
            x = center - bar_w - 1 + j * (bar_w + 2)
            y = top + plot_h * (1 - value / 100)
            body.append(f'<path d="M{x:.1f},{top + plot_h:.1f} V{y + 4:.1f} Q{x:.1f},{y:.1f} {x + 4:.1f},{y:.1f} H{x + bar_w - 4:.1f} Q{x + bar_w:.1f},{y:.1f} {x + bar_w:.1f},{y + 4:.1f} V{top + plot_h:.1f} Z" fill="{colour}">'
                        f'<title>{html.escape(name)} - {label}: {value:.1f} %</title></path><text x="{x + bar_w / 2:.1f}" y="{y - 5:.1f}" text-anchor="middle" class="value">{value:.1f}</text>')
        body.append(f'<text x="{center:.1f}" y="{height - 18}" text-anchor="middle" class="axis">{html.escape(name.replace("_", " "))}</text>')
    return svg_wrap(width, height, "".join(body), "accuracy per run")


def svg_forecast(forecast, exam=None):
    """The forecast range with the expected value (blue) and, after the exam, the exam result (orange) on the same 0-100 % scale."""
    low, high, expected = forecast["low"] * 100, forecast["high"] * 100, forecast["expected_accuracy"] * 100
    width, height, left, right, y = 640, 380, 30, 30, 190
    scale = lambda v: left + (width - left - right) * v / 100
    body = [f'<text x="{left}" y="28" class="big">{"Forecast and exam result" if exam else "The team commits a forecast before the exam"}</text>',
            f'<text x="{left}" y="48" class="legend">forecast range {low:.1f} to {high:.1f} %, written down before the test set was opened</text>']
    for tick in range(0, 101, 25):
        body.append(f'<line x1="{scale(tick):.1f}" x2="{scale(tick):.1f}" y1="{y - 60}" y2="{y + 60}" stroke="#e4e3df"/><text x="{scale(tick):.1f}" y="{y + 82}" text-anchor="middle" class="axis">{tick}%</text>')
    body.append(f'<rect x="{scale(low):.1f}" y="{y - 14}" width="{scale(high) - scale(low):.1f}" height="28" rx="6" fill="#cde2fb"><title>forecast range {low:.1f} to {high:.1f} %</title></rect>'
                f'<line x1="{scale(expected):.1f}" x2="{scale(expected):.1f}" y1="{y - 24}" y2="{y + 24}" stroke="{BLUE}" stroke-width="3"/>'
                f'<text x="{scale(expected):.1f}" y="{y - 32}" text-anchor="middle" class="value">expected {expected:.1f}</text>')
    if exam:
        result = exam["accuracy"] * 100
        body.append(f'<circle cx="{scale(result):.1f}" cy="{y}" r="9" fill="{ORANGE}" stroke="#fcfcfb" stroke-width="3"><title>exam result {result:.1f} %</title></circle>'
                    f'<text x="{scale(result):.1f}" y="{y + 46}" text-anchor="middle" class="value" style="fill:{ORANGE}">exam {result:.1f}</text>')
    return svg_wrap(width, height, "".join(body), "forecast and exam")


def svg_heatmap(matrix):
    """9 x 9 heat map, each row = share of that true class predicted as the column class; the two worst confusions are outlined."""
    matrix = np.asarray(matrix, float)
    share = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    n = len(share)
    width, height, left, top, cell = 640, 380, 130, 56, 31
    body = [f'<text x="20" y="22" class="big">Which tissue types the model mixes up (held-out group)</text>',
            f'<text x="20" y="40" class="legend">row = true tissue, column = what the model said; darker = larger share of that row</text>']
    off = [(matrix[r, c], r, c) for r in range(n) for c in range(n) if r != c]
    worst = sorted(off, reverse=True)[:2]
    for r in range(n):
        body.append(f'<text x="{left - 6}" y="{top + r * cell + cell / 2 + 4}" text-anchor="end" class="axis">{CLASS_SHORT[r]}</text>')
        body.append(f'<text x="{left + r * cell + cell / 2}" y="{top + n * cell + 14}" text-anchor="end" transform="rotate(-40 {left + r * cell + cell / 2} {top + n * cell + 14})" class="axis">{CLASS_SHORT[r]}</text>')
        for c in range(n):
            v = share[r, c]
            fill = f"rgb({int(252 - 210 * v)},{int(252 - 132 * v)},{int(251 - 40 * v)})"
            body.append(f'<rect x="{left + c * cell}" y="{top + r * cell}" width="{cell - 2}" height="{cell - 2}" rx="3" fill="{fill}"><title>{CLASS_SHORT[r]} read as {CLASS_SHORT[c]}: {v * 100:.0f} % ({int(matrix[r, c])} tiles)</title></rect>')
    for _, r, c in worst:
        body.append(f'<rect x="{left + c * cell - 1}" y="{top + r * cell - 1}" width="{cell}" height="{cell}" rx="4" fill="none" stroke="{ORANGE}" stroke-width="3"/>')
    return svg_wrap(width, height, "".join(body), "confusion heat map")


# ------------------------------------------------------------------ the pathologist's dataset tour (fixed text, no model call)
TISSUE = [("Adipose tissue", "fat cells: large empty spaces with thin rims"),
          ("Background", "no tissue, mostly evenly coloured areas, pale or purple"),
          ("Debris", "remains of dead cells, no clear structure"),
          ("Lymphocytes", "immune cells: many small, round, dark nuclei"),
          ("Mucus", "pale, smeary secretion with few cells"),
          ("Smooth muscle", "muscle of the bowel wall: pink parallel fibres"),
          ("Normal mucosa", "healthy bowel lining with regular round glands"),
          ("Stroma", "connective tissue around the cancer"),
          ("Tumour epithelium", "the cancer itself: crowded, irregular, dark cells")]


def svg_two_hospitals(n_train, n_val):
    """Hospital 1 (open to the agents) next to hospital 2 (closed until the end)."""
    box = lambda x, colour, title, lines: (f'<rect x="{x}" y="80" width="270" height="200" rx="12" fill="#ffffff" stroke="{colour}" stroke-width="3"/>'
        f'<text x="{x + 20}" y="116" class="big" style="fill:{colour}">{title}</text>'
        + "".join(f'<text x="{x + 20}" y="{150 + 26 * i}" style="font-size:14px;fill:#0b0b0b">{html.escape(t)}</text>' for i, t in enumerate(lines)))
    return svg_wrap(640, 380, '<text x="30" y="44" class="big">Learn in one hospital, be tested in another</text>'
                    + box(30, BLUE, "Hospital 1 - open", [f"{n_train:,} training tiles", f"{n_val:,} validation tiles", "the agents may use all of it"])
                    + box(340, ORANGE, "Hospital 2 - closed", ["different staining colours", "the agents never see it", "opened once, at the very end"]), "two hospitals")


# ------------------------------------------------------------------ the Communicator
class Communicator:
    def __init__(self, search_dir, data_path, brain="scripted", usd_cap=0.5, model=MODEL, poll=1.0, pace=0.0, resume=True):
        self.dir = os.path.abspath(search_dir)
        self.events_path = os.path.join(self.dir, "events.jsonl")
        self.cards_path = os.path.join(self.dir, "communicator.jsonl")
        self.pics = os.path.join(self.dir, "communicator")
        self.data_path, self.brain, self.model, self.usd_cap, self.poll = data_path, brain, model, usd_cap, poll
        self.spent = 0.0
        self.seen = 0
        self.card_no = len(open(self.cards_path).readlines()) if os.path.exists(self.cards_path) else 0
        self.active = {}                       # run name -> {"started": time, "rows": n lines seen, "hypothesis": text}
        self.finished_runs = []
        self.last_live = {}
        self._data = None
        self.recent_cards = []
        self.client = None
        self.scripted_cards = False            # True: fixed wording on the cards (the speedrun), the live show still uses the model
        self.director = None                   # the live show (show.py), started in run()
        os.makedirs(self.pics, exist_ok=True)
        if exam_guard.points_at_exam(data_path):
            raise ValueError("--data must be the research file, not exam data")
        if resume and os.path.exists(self.cards_path):                 # restart in the middle of a search: continue, do not replay old events
            all_events = event_log.read_events(self.events_path)
            self.seen = len(all_events)
            started = {e["payload"]["run"]: e["payload"] for e in all_events if e["kind"] == "run_started"}
            ended = {e["payload"]["run"] for e in all_events if e["kind"] == "run_finished"}
            self.active = {r: {"started": time.time(), "limit": p.get("time_limit_s"), "hypothesis": p.get("hypothesis", "")} for r, p in started.items() if r not in ended}
            self.finished_runs = sorted(r for r in ended if r in self.runs_summary())
            self.recent_cards = [json.loads(l) for l in open(self.cards_path).read().splitlines()[-3:] if l.strip()]
        if brain == "api":
            import anthropic
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY is not set in this process")
            self.client = anthropic.Anthropic()

    # ---- reading --------------------------------------------------------------
    def runs_summary(self):
        out = {}
        runs_dir = os.path.join(self.dir, "runs")
        for name in sorted(os.listdir(runs_dir)) if os.path.isdir(runs_dir) else []:
            result = read_json(os.path.join(runs_dir, name, "result.json"))
            if result and result.get("status") == "finished" and result.get("imit_acc") is not None:
                out[name] = {"val": result.get("final_val_acc", result.get("best_val_acc")), "held_out": result.get("imit_acc"),
                             "epochs": result.get("epochs"), "seconds": result.get("seconds"), "what_changed": result.get("what_changed", ""),
                             "folder": os.path.join(runs_dir, name)}
        return out

    def metrics(self, run):
        rows = []
        try:
            for line in open(os.path.join(self.dir, "runs", run, "metrics.jsonl")):
                if line.strip():
                    rows.append(json.loads(line))
        except (OSError, ValueError):
            pass
        return rows

    def data(self):
        if self._data is None:
            from frame import viz
            images, labels, _ = viz.load_research(self.data_path)
            groups = os.path.join(self.dir, "work", "explore", "stain_groups.npz")
            self._data = (images, labels, viz.load_groups(groups) if os.path.exists(groups) else (None, None))
        return self._data

    # ---- pictures -------------------------------------------------------------
    def make_picture(self, name, card_id, context):
        """Draw the illustration `name`; returns {"kind", "name"} (file inside S/communicator/) or None when it cannot be drawn."""
        from frame import viz
        base = os.path.join(self.pics, card_id)
        try:
            if name == "live_curve" and context.get("run"):
                run = context["run"]
                file = f"live_{run}.svg"
                self.draw_live(run)
                return {"kind": "svg", "name": file, "live": run}
            if name == "gap_bars":
                svg = svg_gap_bars(self.runs_summary())
                return self.save_svg(base, svg) if svg else None
            if name in ("forecast_range", "forecast_vs_result"):
                forecast = read_json(os.path.join(self.dir, "forecast.json"))
                if not forecast:
                    return None
                exam = read_json(os.path.join(self.dir, "EXAM_RESULT.json")) if name == "forecast_vs_result" else None
                if name == "forecast_vs_result" and not exam:
                    return None
                return self.save_svg(base, svg_forecast(forecast, exam if exam and exam.get("status") == "scored" else None))
            run = context.get("run") or (self.finished_runs[-1] if self.finished_runs else None)
            if name == "confusion_heatmap" and run:
                data = read_json(os.path.join(self.dir, "runs", run, "confusion.json"))
                return self.save_svg(base, svg_heatmap(data["matrix"])) if data else None
            if name == "wrong_tiles" and run:
                wrong = read_json(os.path.join(self.dir, "runs", run, "wrong_tiles.json"))
                if not wrong:
                    return None
                images, _, _ = self.data()
                idx = wrong["indices"][:24]
                titles = [f"{CLASS_SHORT[t]} > {CLASS_SHORT[p]}" for t, p in zip(wrong["true"][:24], wrong["predicted"][:24])]
                viz.tile_grid([images[i] for i in idx], titles, base + ".png", columns=8, cell=1.5, title=f"Tiles {run} got wrong (true > said)")
                return {"kind": "png", "name": card_id + ".png"}
            if name == "tile_grid_classes":
                images, labels, _ = self.data()
                viz.tiles_per_class(images, labels, base + ".png", per_class=8, title="Example tiles of the nine tissue types")
                return {"kind": "png", "name": card_id + ".png"}
            if name == "tile_grid_groups":
                images, labels, (group, ranking) = self.data()
                if group is None:
                    return None
                viz.tiles_per_group(images, group, ranking, base + ".png", per_group=8)
                return {"kind": "png", "name": card_id + ".png"}
            if name == "augmentation_before_after":
                images, labels, _ = self.data()
                config = read_json(os.path.join(self.dir, "runs", run, "config.json")) if run else None
                viz.augmentation_examples(images, base + ".png", jitter=float((config or {}).get("jitter") or 0.3), grey=bool((config or {}).get("grey")))
                return {"kind": "png", "name": card_id + ".png"}
            if name == "analysis_figure":
                figure = self.latest_analysis_figure()
                if not figure:
                    return None
                shutil.copy(figure, base + ".png")
                return {"kind": "png", "name": card_id + ".png"}
        except Exception as error:                                   # a picture that cannot be drawn must never stop the commentary
            print(f"[communicator] picture {name} failed: {type(error).__name__}: {error}", flush=True)
        return None

    @staticmethod
    def save_svg(base, svg):
        open(base + ".svg", "w").write(svg)
        return {"kind": "svg", "name": os.path.basename(base) + ".svg"}

    def latest_analysis_figure(self):
        root = os.path.join(self.dir, "analyses")
        found = []
        for folder in os.listdir(root) if os.path.isdir(root) else []:
            for file in os.listdir(os.path.join(root, folder)):
                if file.endswith(".png"):
                    found.append(os.path.join(root, folder, file))
        return max(found, key=os.path.getmtime) if found else None

    def draw_live(self, run, status="running"):
        info = self.active.get(run, {})
        rows = self.metrics(run)
        elapsed = time.time() - info["started"] if info.get("started") and status == "running" else None
        svg = svg_live_curve(run, rows, status=status, elapsed=elapsed, limit=info.get("limit"))
        tmp = os.path.join(self.pics, f"live_{run}.svg.tmp")
        open(tmp, "w").write(svg)
        os.replace(tmp, os.path.join(self.pics, f"live_{run}.svg"))

    # ---- cards ----------------------------------------------------------------
    def available(self, trigger, run=None):
        names = []
        if run and run in self.active or trigger == "run_started":
            names.append("live_curve")
        if self.runs_summary():
            names.append("gap_bars")
        run = run or (self.finished_runs[-1] if self.finished_runs else None)
        if run and os.path.exists(os.path.join(self.dir, "runs", run, "confusion.json")):
            names.append("confusion_heatmap")
        if run and os.path.exists(os.path.join(self.dir, "runs", run, "wrong_tiles.json")):
            names.append("wrong_tiles")
        names += ["tile_grid_classes"]
        if os.path.exists(os.path.join(self.dir, "work", "explore", "stain_groups.npz")):
            names.append("tile_grid_groups")
        names.append("augmentation_before_after")
        if self.latest_analysis_figure():
            names.append("analysis_figure")
        if os.path.exists(os.path.join(self.dir, "forecast.json")):
            names.append("forecast_range")
        if os.path.exists(os.path.join(self.dir, "EXAM_RESULT.json")):
            names.append("forecast_vs_result")
        if trigger == "exam":
            return ["forecast_vs_result"]
        if trigger == "forecast":
            return ["forecast_range", "gap_bars"] if "gap_bars" in names else ["forecast_range"]
        if trigger == "run_started":
            return ["live_curve"] + [n for n in ("augmentation_before_after", "tile_grid_groups") if n in names]
        if trigger == "run_finished":
            return [n for n in ("confusion_heatmap", "wrong_tiles", "gap_bars", "live_curve") if n in names or (n == "live_curve" and run)]
        if trigger == "data":
            return [n for n in ("analysis_figure", "tile_grid_groups", "tile_grid_classes") if n in names]
        return [n for n in ("gap_bars", "tile_grid_groups", "augmentation_before_after", "tile_grid_classes") if n in names]

    def scripted(self, trigger, facts, options):
        """Fixed wording from the facts (used without a key, and whenever the model's words fail the number check)."""
        pick = options[0] if options else "none"
        if trigger == "run_finished" and len(options) > 1 and facts.get("odd"):
            pick = options[1]
        text = {"data": ("A first look at the data", facts.get("line", "The team studies the training tiles before any model is trained."), "What the training tiles look like."),
                "question": ("A new question for this round", facts.get("line", ""), "Illustration of the data behind the question."),
                "run_started": (f"{facts.get('run', 'A run')} starts training", facts.get("line", ""), "Learning curve, growing with every epoch."),
                "run_finished": (f"{facts.get('run', 'A run')} is done", facts.get("line", ""), "Ordinary validation next to the held-out staining group."),
                "learned": ("What the round taught", facts.get("line", ""), "All finished runs so far."),
                "forecast": ("The team commits a forecast", facts.get("line", ""), "Forecast range, written down before the exam."),
                "exam": ("The exam, opened once", facts.get("line", ""), "Forecast range and the exam result.")}[trigger]
        return {"headline": words(text[0], 12), "text": words(text[1], 35), "illustration": pick, "caption": words(text[2], 20)}

    def ask_model(self, trigger, digest, options):
        """One small call to the model; returns the answer dict or None (then the scripted wording is used)."""
        if self.client is None or self.scripted_cards or self.spent + (self.director.spent if self.director else 0) >= self.usd_cap:
            return None
        message = digest + "\n\navailable illustrations:\n" + "\n".join(f"- {n}: {MENU_TEXT[n]}" for n in options)
        try:
            extra = {} if self.model.startswith("claude-haiku") else {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
            response = self.client.beta.messages.create(model=self.model, max_tokens=4000, system=SYSTEM, output_config={"effort": "low"},
                                                        messages=[{"role": "user", "content": message}], **extra)
        except Exception as error:
            print(f"[communicator] model call failed: {type(error).__name__}", flush=True)
            return None
        price_in, price_out = show.PRICES[self.model]
        self.spent += (response.usage.input_tokens * price_in + response.usage.output_tokens * price_out) / 1e6
        if response.stop_reason == "refusal":
            return None
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        try:
            answer = json.loads(text[text.find("{"):text.rfind("}") + 1])
        except ValueError:
            print(f"[communicator] answer was not JSON (stop_reason {response.stop_reason}): scripted wording used", flush=True)
            return None
        if answer.get("illustration") not in options:
            print(f"[communicator] model picked {answer.get('illustration')!r}, not in {options}: scripted wording used", flush=True)
            return None
        if not numbers_are_from_digest(" ".join(str(answer.get(k, "")) for k in ("headline", "text", "caption")), digest):
            print("[communicator] model words contained a number that is not in the digest: scripted wording used", flush=True)
            return None
        return {"headline": words(answer.get("headline"), 12), "text": words(answer.get("text"), 35), "illustration": answer["illustration"],
                "caption": words(answer.get("caption"), 20)}

    def make_card(self, trigger, digest, facts, round_number=None, run=None, source=""):
        options = self.available(trigger, run)
        recent = [c["illustration"] for c in self.recent_cards[-3:]]
        fresh = [n for n in options if n not in recent or (trigger == "run_started" and n == "live_curve")]                 # do not show the same kind of picture three cards in a row
        options = fresh or options
        answer = self.ask_model(trigger, digest, options)
        by_model = answer is not None
        answer = answer or self.scripted(trigger, facts, options)
        self.card_no += 1
        card_id = f"c{self.card_no:04d}"
        pic = self.make_picture(answer["illustration"], card_id, {"run": run}) if answer["illustration"] != "none" else None
        if pic is None and answer["illustration"] not in ("none",):          # fall back to the next drawable option: no card without a picture
            for name in options:
                pic = self.make_picture(name, card_id, {"run": run})
                if pic:
                    answer["illustration"] = name
                    break
        card = {"id": card_id, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "trigger": trigger, "round": round_number, "run": run,
                "headline": answer["headline"], "text": answer["text"], "caption": answer["caption"] if pic else "",
                "illustration": answer["illustration"] if pic else "none", "pic": pic, "source": source, "model": self.model if by_model else "scripted"}
        self.recent_cards.append(card)
        with open(self.cards_path, "a") as handle:
            handle.write(json.dumps(card, ensure_ascii=False) + "\n")
        print(f"[communicator] card {card_id} {trigger}: {card['headline']} ({card['illustration']}, {card['model']})", flush=True)

    def dataset_tour(self):
        """The pathologist explains the data BEFORE the research starts: five cards with fixed, hand-written text (trigger "dataset").
        Only counts come from the research file. Own ids (d01 ...), so they can also be added to a search that already runs."""
        if os.path.exists(self.cards_path) and '"trigger": "dataset"' in open(self.cards_path, encoding="utf-8").read():
            return
        from frame import viz
        images, labels, n_train = viz.load_research(self.data_path)
        rng = np.random.RandomState(1)

        def tiles(card_id, classes, each, columns):
            picks = [(c, i) for c in classes for i in rng.permutation(np.where(labels == c)[0])[:each]]
            titles = [TISSUE[c][0] if k % each == 0 else "" for k, (c, _) in enumerate(picks)]
            viz.tile_grid([images[i] for _, i in picks], titles, os.path.join(self.pics, card_id + ".png"), columns=columns, cell=1.6)
            return {"kind": "png", "name": card_id + ".png"}

        def explain(classes):
            return " ".join(f"{TISSUE[c][0]}: {TISSUE[c][1]}." for c in classes)

        plan = [("What are we looking at?", f"Tissue from bowel cancer patients, cut very thin and dyed pink and violet (H&E staining). The slides were cut into small square tiles of 28 x 28 pixels. Here are {len(images):,} tiles in 9 tissue types.",
                 "One example tile of each tissue type.", lambda i: tiles(i, range(9), 1, 5)),
                ("Fat, background and dead cells", explain((0, 1, 2)), "Example tiles of these three types.", lambda i: tiles(i, (0, 1, 2), 6, 6)),
                ("Immune cells, mucus and muscle", explain((3, 4, 5)), "Example tiles of these three types.", lambda i: tiles(i, (3, 4, 5), 6, 6)),
                ("Healthy lining, stroma and tumour", explain((6, 7, 8)) + " Telling these apart is the hard part.", "Example tiles of these three types.", lambda i: tiles(i, (6, 7, 8), 6, 6)),
                ("Why is this hard?", "Every laboratory stains a little differently. A model can learn one hospital's colours instead of the tissue and then fail elsewhere. So the agents learn here and are tested once on a hospital they never saw.",
                 "Hospital 1 is open to the agents, hospital 2 stays closed. In rehearsals a stand-in takes its place.", lambda i: self.save_svg(os.path.join(self.pics, i), svg_two_hospitals(n_train, len(images) - n_train)))]
        for number, (headline, text, caption, draw) in enumerate(plan, 1):
            card_id = f"d{number:02d}"
            card = {"id": card_id, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "trigger": "dataset", "round": None, "run": None, "headline": headline, "text": text,
                    "caption": caption, "illustration": "dataset_tour", "pic": draw(card_id), "source": "research tiles (hospital 1)", "model": "fixed text"}
            with open(self.cards_path, "a") as handle:
                handle.write(json.dumps(card, ensure_ascii=False) + "\n")

    def save_tiles(self):
        """Single real tiles as small PNGs for the animated stage: 4 per tissue type (t_<class>_<k>.png)."""
        if os.path.exists(os.path.join(self.pics, "t_0_0.png")):
            return
        import matplotlib.pyplot as plt
        from frame import viz
        images, labels, _ = viz.load_research(self.data_path)
        rng = np.random.RandomState(2)
        for c in range(9):
            for k, i in enumerate(rng.permutation(np.where(labels == c)[0])[:4]):
                plt.imsave(os.path.join(self.pics, f"t_{c}_{k}.png"), images[i])

    def save_wrong_tiles(self, run):
        """The first tiles a run got wrong (held-out group) as small PNGs w_<run>_<k>.png plus their labels in w_<run>.json."""
        wrong = read_json(os.path.join(self.dir, "runs", run, "wrong_tiles.json"))
        if not wrong:
            return
        import matplotlib.pyplot as plt
        images, _, _ = self.data()
        rows, seen = [], {}
        for i, true, said in zip(wrong["indices"], wrong["true"], wrong["predicted"]):
            if seen.get((true, said), 0) >= 2 or not 0 <= i < len(images):     # a mix of different mistakes, not ten times the same
                continue
            seen[(true, said)] = seen.get((true, said), 0) + 1
            name = f"w_{run}_{len(rows)}.png"
            plt.imsave(os.path.join(self.pics, name), images[i])
            rows.append({"pic": name, "true": CLASS_SHORT[true], "said": CLASS_SHORT[said]})
            if len(rows) == 8:
                break
        with open(os.path.join(self.pics, f"w_{run}.json"), "w") as handle:
            json.dump(rows, handle)

    # ---- the triggers ---------------------------------------------------------
    def best_so_far(self):
        runs = self.runs_summary()
        return max(runs.items(), key=lambda kv: kv[1]["held_out"]) if runs else None

    def handle(self, batch):
        data_notes, analyses, question, learned = [], [], None, None
        for e in batch:
            p, kind = e["payload"], e["kind"]
            if kind == "analysis":
                if p.get("status") == "finished":                      # a failed first attempt is not news
                    analyses.append(p)
            elif e["role"] == "researcher" and kind == "note" and p.get("phase") == "explore" and p.get("analysis"):
                data_notes.append(p)
            elif e["role"] == "supervisor" and kind == "decision" and p.get("phase") == "plan" and not p.get("stop") and p.get("decision"):
                question = p
            elif e["role"] == "supervisor" and kind == "note" and p.get("phase") == "learned":
                learned = p
            elif kind == "run_started":
                self.active[p["run"]] = {"started": time.time(), "limit": p.get("time_limit_s"), "hypothesis": p.get("hypothesis", "")}
                self.draw_live(p["run"])
                self.make_card("run_started", f"A training run starts.\nRun: {p['run']}\nHypothesis: {p.get('hypothesis', '')}\nTime limit: {p.get('time_limit_s')} s per run.",
                               {"run": p["run"], "line": f"Hypothesis: {words(p.get('hypothesis', ''), 28)}"}, run=p["run"], source="events.jsonl, runs/" + p["run"])
            elif kind == "run_finished":
                self.run_finished(p)
            elif kind == "forecast":
                self.make_card("forecast", f"The team commits its forecast for the new hospital BEFORE the exam.\nExpected {pct(p.get('expected_accuracy'))} %, range {pct(p.get('low'))} % to {pct(p.get('high'))} %.",
                               {"line": f"Expected {pct(p.get('expected_accuracy'))} %, range {pct(p.get('low'))} to {pct(p.get('high'))} %."}, source="forecast.json")
            elif kind == "exam" and p.get("status") == "scored":
                inside = p.get("inside_forecast_range")
                digest = (f"The Examiner opened the test set ONCE (stand-in exam, {p.get('n_images')} tiles never seen by the team).\nExam accuracy {pct(p.get('accuracy'))} %."
                          f"\nForecast: expected {pct(p.get('forecast', {}).get('expected_accuracy'))} %, range {pct(p.get('forecast', {}).get('low'))} % to {pct(p.get('forecast', {}).get('high'))} %. Inside the range: {inside}.")
                self.make_card("exam", digest, {"line": f"Exam {pct(p.get('accuracy'))} %, forecast range {pct(p.get('forecast', {}).get('low'))} to {pct(p.get('forecast', {}).get('high'))} %: " + ("inside." if inside else "outside.")},
                               source="EXAM_RESULT.json (rehearsal exam)")
        if analyses or data_notes:
            parts = [f"{a['name']}: {a['caption']}" for a in analyses] + [n["text"][:300] for n in data_notes]
            printed = ""
            if analyses:
                printed = (open(os.path.join(self.dir, "analyses", analyses[-1]["name"], "stdout.txt"), errors="replace").read()[:500]
                           if os.path.exists(os.path.join(self.dir, "analyses", analyses[-1]["name"], "stdout.txt")) else "")
            self.make_card("data", "The team looked at the training data before any model.\n" + "\n".join(parts) + ("\nPrinted by the analysis:\n" + printed if printed else ""),
                           {"line": words(parts[0], 30)}, round_number=0, source="analyses/")
        if question:
            self.make_card("question", f"The Supervisor asks for round {question.get('round')}: {question['decision']}\nExpectation: {question.get('expectation', '')}\nWhy: {question.get('reason', '')}",
                           {"line": words(question["decision"], 33)}, round_number=question.get("round"), source="events.jsonl (Supervisor decision)")
        if learned:
            self.make_card("learned", f"What the Supervisor concluded after round {learned.get('round')}: {learned.get('text', '')}",
                           {"line": words(learned.get("text", ""), 33)}, round_number=learned.get("round"), source="events.jsonl, runs/*/result.json")

    def run_finished(self, p):
        name = p["run"]
        self.active.pop(name, None)
        self.draw_live(name, status="finished" if p.get("status") == "finished" else "stopped: " + str(p.get("reason") or p.get("status")))
        rows = self.metrics(name)
        result = read_json(os.path.join(self.dir, "runs", name, "result.json")) or {}
        if p.get("status") == "finished" and result.get("imit_acc") is not None:
            self.finished_runs.append(name)
            try:
                self.save_wrong_tiles(name)
            except Exception as error:                                  # extra pictures only
                print(f"[communicator] wrong tiles of {name} not saved: {type(error).__name__}: {error}", flush=True)
        val, held = result.get("final_val_acc", result.get("best_val_acc")), result.get("imit_acc")
        best = self.best_so_far()
        digest = [f"A training run finished.\nRun: {name}\nWhat was tried: {result.get('what_changed') or result.get('hypothesis', '')}",
                  f"Status: {p.get('status')}, {len(rows)} epochs in {p.get('seconds')} s."]
        if held is not None:
            digest.append(f"Ordinary validation {pct(val)} %, held-out staining group {pct(held)} %, gap {pct((val or 0) - held)} points.")
        if best:
            digest.append(f"Best held-out result so far: {best[0]} with {pct(best[1]['held_out'])} %.")
        confusion = read_json(os.path.join(self.dir, "runs", name, "confusion.json"))
        if confusion:
            m = np.asarray(confusion["matrix"])
            off = sorted(((m[r, c], r, c) for r in range(len(m)) for c in range(len(m)) if r != c), reverse=True)[:2]
            digest.append("Most frequent confusions on the held-out group: " + "; ".join(f"{CLASS_SHORT[r]} read as {CLASS_SHORT[c]} ({int(n)} tiles)" for n, r, c in off) + ".")
        self.make_card("run_finished", "\n".join(digest), {"run": name, "odd": len(self.finished_runs) % 2 == 0,
                       "line": f"Validation {pct(val)} %, held-out staining group {pct(held)} %." if held is not None else f"Status: {p.get('status')}."},
                       run=name, source=f"runs/{name}/result.json")

    def tick(self):
        batch = event_log.read_events(self.events_path)[self.seen:]
        self.seen += len(batch)
        if batch:
            self.handle(batch)
        for run in list(self.active):                                     # live curves: NO model call, redrawn from metrics.jsonl
            rows = len(self.metrics(run))
            if rows != self.last_live.get(run) or time.time() - self.last_live.get(run + "_t", 0) > 3:
                self.draw_live(run)
                self.last_live[run], self.last_live[run + "_t"] = rows, time.time()
        return any(e["role"] == "system" and e["payload"].get("phase") == "done" for e in batch)

    def run(self):
        done_seen = False
        self.director = show.ShowDirector(self, self.model)
        self.director.start()
        print(f"[communicator] watching {self.dir} (brain {self.brain})", flush=True)
        try:
            self.dataset_tour()
            self.save_tiles()
        except Exception as error:                                      # the tour is nice to have, the commentary must go on
            print(f"[communicator] dataset tour failed: {type(error).__name__}: {error}", flush=True)
        while not os.path.exists(os.path.join(self.dir, "communicator.stop")):
            try:
                if self.tick():
                    done_seen = True
            except Exception as error:                                  # one bad card must not stop the live page
                print(f"[communicator] tick failed: {type(error).__name__}: {error}", flush=True)
            if done_seen:
                time.sleep(self.poll)
                self.tick()
                break
            time.sleep(self.poll)
        self.director.finish()
        total = self.spent + self.director.spent
        print(f"[communicator] ended; model spend about ${total:.3f} (cards {self.spent:.3f}, show {self.director.spent:.3f})", flush=True)
        json.dump({"spent_usd": round(total, 4), "cards_usd": round(self.spent, 4), "show_usd": round(self.director.spent, 4), "model": self.model if self.client else "scripted"}, open(os.path.join(self.dir, "communicator_cost.json"), "w"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search-dir", required=True)
    parser.add_argument("--data", default=os.path.join(HERE, "data", "research_standin", "pathmnist_trainval.npz"))
    parser.add_argument("--brain", choices=["api", "scripted"], default="scripted")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--usd", type=float, default=0.5, help="own spending cap of the Communicator, dollars")
    parser.add_argument("--poll", type=float, default=1.0)
    parser.add_argument("--scripted-cards", action="store_true", help="cards with fixed wording, only the live show uses the model")
    parser.add_argument("--tour-only", action="store_true", help="only add the dataset tour and the stage pictures to an existing search, then end")
    args = parser.parse_args()
    if args.tour_only:
        helper = Communicator(args.search_dir, args.data, "scripted", resume=False)
        helper.dataset_tour(), helper.save_tiles(), [helper.save_wrong_tiles(run) for run in helper.runs_summary()]
        return
    voice = Communicator(args.search_dir, args.data, args.brain, args.usd, args.model, args.poll)
    voice.scripted_cards = args.scripted_cards
    voice.run()


if __name__ == "__main__":
    main()
