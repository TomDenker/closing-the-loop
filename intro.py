"""
intro.py - the Communicator's introduction to the data: five slides shown after Start, before the agents begin.

Run:  ./local_key.sh .venv/bin/python intro.py --search-dir scratch_demo_idle      (one small call to Claude Fable 5.2, a few cents)
The numbers come from S/display.json (counted by display.py); the pictures are drawn by the page from real tiles. Lines with numbers that are not
in the facts are replaced by fixed wording. Without a key everything is fixed wording. Result: S/intro.json (made once, reused in every demo).
"""
import argparse
import json
import os

import show
from communicator import TISSUE, numbers_are_from_digest

PLAIN = {"what": ("What are we looking at?", "Thin slices of bowel tissue from cancer patients, stained pink and violet, cut into small square tiles."),
         "classes": ("Nine tissue types", "Every tile belongs to one of nine types. The network has to name the type."),
         "pairs": ("Where it gets hard", "Muscle and stroma are both pink and fibrous. Healthy lining and tumour both form glands."),
         "staining": ("The same tissue, other colours", "Tiles differ in staining. One group is kept away from training and stands in for a new hospital."),
         "test": ("The rule of the game", "Learn on open tiles, be tested once on closed ones. In this rehearsal the closed tiles are a stand-in, not hospital 2.")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-dir", required=True)
    folder = parser.parse_args().search_dir
    d = json.load(open(os.path.join(folder, "display.json")))
    stats = d["stats"]
    digest = (f"PathMNIST, public data (CC BY 4.0): colorectal tissue, H&E staining, 9 tissue types. Tiles available to the agents: {stats['total']} ({stats['train']} training, {stats['val']} validation), "
              "all from hospital 1. The networks get 28 x 28 pixels; the page shows 224 x 224 for viewing.\nTiles per type: "
              + "; ".join(f"{TISSUE[c][0]} {n}" for c, n in enumerate(stats["per_class"])) + "\nWhat the types look like: " + "; ".join(f"{a}: {b}" for a, b in TISSUE)
              + "\nStaining groups found automatically (the first one listed is the most different, held out of training as imitation hospital): "
              + "; ".join(f"group {g['id']}: {g['tiles']} tiles" for g in d["stain"])
              + "\nExam of this demo: a stand-in made from hospital 1 tiles with the most different staining, NOT hospital 2. It is opened once, at the end, after the team wrote down a forecast.")
    slides, model = PLAIN, "fixed text"
    if os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic
        part = {"type": "object", "additionalProperties": False, "required": ["title", "text"], "properties": {"title": {"type": "string"}, "text": {"type": "string"}}}
        schema = {"type": "object", "additionalProperties": False, "required": list(PLAIN), "properties": {k: part for k in PLAIN}}
        try:
            response = anthropic.Anthropic().beta.messages.create(
                model="claude-fable-5-2", max_tokens=4000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                system=("You introduce a pathology data set to lay people before a live demo, in five slides: what (what the pictures are), classes (the nine types, how many tiles), "
                        "pairs (which types look alike and why: muscle and stroma, healthy lining and tumour), staining (colour differences and the held-out group), test (the rule of the "
                        "demo, say that the exam is a stand-in). Title at most 7 words, text at most 30 words, plain and concrete. Only facts and numbers from the digest, written like there."),
                messages=[{"role": "user", "content": digest}], output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}})
            if response.stop_reason == "end_turn":
                told = json.loads(next(b.text for b in response.content if b.type == "text"))
                slides = {k: ((told[k]["title"], told[k]["text"]) if numbers_are_from_digest(told[k]["title"] + " " + told[k]["text"], digest) else PLAIN[k]) for k in PLAIN}
                model = "claude-fable-5-2"
                price_in, price_out = show.PRICES[model]
                print(f"cost about ${(response.usage.input_tokens * price_in + response.usage.output_tokens * price_out) / 1e6:.3f}")
        except Exception as error:
            print(f"fixed wording ({type(error).__name__}: {str(error)[:120]})")
    with open(os.path.join(folder, "intro.json"), "w") as handle:
        json.dump({"model": model, "slides": [{"kind": k, "title": slides[k][0], "text": slides[k][1]} for k in PLAIN]}, handle, ensure_ascii=False, indent=1)
    print(open(os.path.join(folder, "intro.json")).read())


if __name__ == "__main__":
    main()
