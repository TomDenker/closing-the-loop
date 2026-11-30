"""
explore.py - phase 0 "get to know the data": three small analyses on the RESEARCH data only (training + validation tiles).

  1. stain_batches   hidden staining groups (k-means on colour numbers), their sizes, class mix and colour distance.
                     Saves the group id of every tile so training scripts can hold a group out (an "imitation hospital").
  2. confusion       which tissue classes a quick colour-and-texture classifier mixes up, plus a short list of tiles whose
                     given label it finds very unlikely (candidates for wrong labels, for a human to judge).
  3. colour_shortcut how much of the task can be solved from average colour alone (a hint that models may lean on staining
                     colour instead of tissue structure - the thing that breaks at another hospital).

Each function returns a dict with a plain-language "text" plus numbers. All three are cheap (seconds) and use a subsample.
Hospital-2 images are never loaded here: the only input is the research .npz.
"""
import json
import os
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

import staining

warnings.filterwarnings("ignore")      # sklearn on this Mac prints harmless numeric warnings from the linear solver

CLASS_NAMES = ["adipose", "background", "debris", "lymphocytes", "mucus", "smooth muscle", "normal mucosa",
               "stroma", "tumour epithelium"]          # PathMNIST classes 0-8


def load_research(data_path):
    """Training + validation tiles stacked (images, labels, n_train). Only research arrays are read."""
    archive = np.load(data_path)
    images = np.concatenate([archive["train_images"], archive["val_images"]])
    labels = np.concatenate([archive["train_labels"], archive["val_labels"]]).ravel().astype(np.int64)
    return images, labels, len(archive["train_images"])


def stain_batches(images, labels, out_dir):
    group, ranking, distance, sizes = staining.stain_groups(images, labels)
    np.savez(os.path.join(out_dir, "stain_groups.npz"), group=group, ranking=np.array(ranking))
    rows = [{"group": int(g), "tiles": int(sizes[g]), "share": round(float(sizes[g] / len(group)), 3),
             "colour_distance": round(float(distance[g]), 2),
             "class_mix": [round(float(x), 2) for x in np.bincount(labels[group == g], minlength=9) / sizes[g]]}
            for g in range(len(sizes))]
    top = ranking[0]
    text = (f"Found {len(sizes)} staining groups in hospital-1 tiles. Group {top} differs most in colour "
            f"(distance {distance[top]:.2f}, {sizes[top]} tiles = {sizes[top] / len(group):.0%}); it becomes the "
            f"'imitation hospital' that training scripts can hold out.")
    return {"analysis": "stain_batches", "text": text, "groups": rows, "imitation_group": int(top)}


def _small_features(images, size=7):
    """Cheap tile description: tiles averaged down to size x size x 3 pixels (147 numbers, scaled to 0-1)."""
    n = len(images)
    k = 28 // size
    return images.reshape(n, size, k, size, k, 3).mean(axis=(2, 4)).reshape(n, -1) / 255.0


def confusion(images, labels, n_sample=12000, seed=0):
    rng = np.random.RandomState(seed)
    pick = rng.permutation(len(images))[:n_sample]
    features, y = _small_features(images[pick]), labels[pick]
    probs = cross_val_predict(LogisticRegression(max_iter=300, C=2.0), features, y, cv=3, method="predict_proba")
    predicted = probs.argmax(1)
    accuracy = float((predicted == y).mean())
    pairs = {}
    for true, pred in zip(y, predicted):
        if true != pred:
            pairs[(int(true), int(pred))] = pairs.get((int(true), int(pred)), 0) + 1
    top_pairs = sorted(pairs.items(), key=lambda kv: -kv[1])[:3]
    own_prob = probs[np.arange(len(y)), y]
    suspects = [int(pick[i]) for i in np.argsort(own_prob)[:10]]      # tile indices into the stacked research array
    pair_text = "; ".join(f"{CLASS_NAMES[a]} read as {CLASS_NAMES[b]} ({n}x)" for (a, b), n in top_pairs)
    text = (f"A quick linear model on 7x7 tile thumbnails reaches {accuracy:.0%} (3-fold, {len(y)} tiles). "
            f"Most frequent confusions: {pair_text}. Listed 10 tiles whose given label it finds least plausible "
            f"(candidate wrong labels for a human check).")
    return {"analysis": "confusion", "text": text, "quick_accuracy": round(accuracy, 3),
            "top_confusions": [{"true": CLASS_NAMES[a], "predicted": CLASS_NAMES[b], "count": n} for (a, b), n in top_pairs],
            "suspect_tile_indices": suspects}


def colour_shortcut(images, labels, n_sample=12000, seed=0):
    rng = np.random.RandomState(seed)
    pick = rng.permutation(len(images))[:n_sample]
    mean_colour = images[pick].reshape(len(pick), -1, 3).mean(axis=1) / 255.0      # 3 numbers per tile
    y = labels[pick]
    scores = {}
    for name, features in (("average colour only (3 numbers)", mean_colour),
                           ("thumbnail 7x7 (147 numbers)", _small_features(images[pick]))):
        predicted = cross_val_predict(LogisticRegression(max_iter=300), features, y, cv=3)
        scores[name] = round(float((predicted == y).mean()), 3)
    majority = round(float(np.bincount(y).max() / len(y)), 3)
    colour_only = list(scores.values())[0]
    verdict = ("a large part of the task is solvable from colour alone - models may lean on staining colour"
               if colour_only > 3 * majority else "colour alone is a weak predictor")
    text = (f"Average colour alone gives {colour_only:.0%} accuracy (always guessing the biggest class: {majority:.0%}); "
            f"{verdict}.")
    return {"analysis": "colour_shortcut", "text": text, "accuracy": scores, "majority_baseline": majority}


def run_all(data_path, out_dir, only=None):
    """Run the three analyses (or only the named ones); save a json with all results; return them as a list."""
    os.makedirs(out_dir, exist_ok=True)
    images, labels, _ = load_research(data_path)
    wanted = lambda name: only is None or name in only
    results = []
    if wanted("stain_batches"):
        results.append(stain_batches(images, labels, out_dir))
    if wanted("confusion"):
        results.append(confusion(images, labels))
    if wanted("colour_shortcut"):
        results.append(colour_shortcut(images, labels))
    json.dump(results, open(os.path.join(out_dir, "explore.json"), "w"), indent=2)
    return results


def make_pictures(data_path, groups_file, analyses_dir):
    """The scripted ("dry") version of looking at the data leaves pictures too, so the page's gallery is not empty without a key.
    Returns one record per analysis folder (same shape as the Researcher's own run_analysis records)."""
    from frame import viz
    images, labels, _ = load_research(data_path)
    group, ranking = viz.load_groups(groups_file)
    records = []
    jobs = [("tiles_per_class_all", "Example tiles of every tissue class (random, all staining groups).",
             lambda path: viz.tiles_per_class(images, labels, path, per_class=8, title="Example tiles per tissue class")),
            ("tiles_per_class_most_different_group", "The same classes, only tiles of the staining group that differs most in colour (the imitation hospital).",
             lambda path: viz.tiles_per_class(images, labels, path, per_class=8, mask=(group == ranking[0]),
                                              title="Tiles of the most different staining group")),
            ("class_mix_of_most_different_group", "Class mix inside the staining group that is held out as the imitation hospital.",
             lambda path: viz.bars_png(viz.CLASS_NAMES, np.bincount(labels[group == ranking[0]], minlength=9) / (group == ranking[0]).sum(), path,
                                       "Class mix of the most different staining group"))]
    for index, (name, caption, draw) in enumerate(jobs, start=0):
        folder = f"a{index:03d}_{name[:30]}"
        out_dir = os.path.join(analyses_dir, folder)
        os.makedirs(out_dir, exist_ok=True)
        png = os.path.join(out_dir, name + ".png")
        draw(png)
        viz.caption(png, caption)
        record = {"name": folder, "caption": caption, "script": "explore.py (scripted)", "status": "finished", "seconds": 0.0,
                  "figures": [name + ".png"]}
        json.dump(record, open(os.path.join(out_dir, "analysis.json"), "w"), indent=1)
        records.append(record)
    return records
