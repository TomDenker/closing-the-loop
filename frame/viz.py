"""
viz.py - small plotting helpers for analysis scripts and training scripts (import it: `from frame import viz`).

They exist so the Researcher does not spend its time on plotting boilerplate. Every picture is a PNG; give it a one-line caption with
viz.caption(path, "what this shows") - the page shows the caption under the picture (it is stored in captions.json next to the files).
Numbers stay the basis for decisions: print the same facts as text (counts, per-class accuracy), the picture is for people.
Only research tiles go in; nothing here reads an exam file.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASS_NAMES = ["adipose", "background", "debris", "lymphocytes", "mucus", "smooth muscle", "normal mucosa", "stroma", "tumour epithelium"]


def load_research(data_path):
    """(images N x 28 x 28 x 3 uint8, labels N int, n_train): training + validation tiles stacked, training part first."""
    archive = np.load(data_path)
    images = np.concatenate([archive["train_images"], archive["val_images"]])
    labels = np.concatenate([archive["train_labels"], archive["val_labels"]]).ravel().astype(np.int64)
    return images, labels, len(archive["train_images"])


def load_groups(groups_file):
    """(group id per tile, groups ranked from most to least different colour) from the file made in the data phase."""
    groups = np.load(groups_file)
    return groups["group"], list(groups["ranking"])


def caption(png_path, text):
    """Store a one-line caption for a picture (shown on the page under it)."""
    folder = os.path.dirname(os.path.abspath(png_path))
    path = os.path.join(folder, "captions.json")
    known = json.load(open(path)) if os.path.exists(path) else {}
    known[os.path.basename(png_path)] = str(text)[:200]
    json.dump(known, open(path, "w"), indent=1)


def tile_grid(images, titles, path, columns=8, cell=1.3, title=None, caption_text=None):
    """A grid of tiles with a short title under each. images: list/array of N x 28 x 28 x 3 uint8."""
    n = len(images)
    rows = max(1, -(-n // columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * cell, rows * (cell + 0.25) + (0.4 if title else 0)), squeeze=False)
    for i, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if i < n:
            ax.imshow(images[i], interpolation="nearest")
            ax.set_title(str(titles[i])[:18], fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    if caption_text:
        caption(path, caption_text)
    return path


def tiles_per_class(images, labels, path, per_class=8, mask=None, seed=0, title=None, caption_text=None):
    """One row of example tiles per tissue class (optionally only tiles where mask is True, e.g. one staining group)."""
    rng = np.random.RandomState(seed)
    shown, names = [], []
    for c in range(9):
        pool = np.where((labels == c) & (mask if mask is not None else True))[0]
        pick = rng.permutation(pool)[:per_class]
        pick = list(pick) + [None] * (per_class - len(pick))
        for k, i in enumerate(pick):
            shown.append(images[i] if i is not None else np.full((28, 28, 3), 255, np.uint8))
            names.append(CLASS_NAMES[c] if k == 0 else "")
    return tile_grid(shown, names, path, columns=per_class, title=title, caption_text=caption_text)


def confusion_matrix(y_true, y_pred, n_classes=9):
    matrix = np.zeros((n_classes, n_classes), int)
    np.add.at(matrix, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return matrix


def confusion_png(matrix, path, title="Confusion matrix (rows = true class, share of that class)", caption_text=None):
    """Row-normalised confusion matrix with the share printed in each cell."""
    share = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for r in range(len(share)):
        for c in range(len(share)):
            ax.text(c, r, f"{share[r, c]:.2f}", ha="center", va="center", fontsize=7, color="white" if share[r, c] > 0.5 else "black")
    ax.set_xticks(range(len(share)))
    ax.set_xticklabels(CLASS_NAMES[:len(share)], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(share)))
    ax.set_yticklabels(CLASS_NAMES[:len(share)], fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    if caption_text:
        caption(path, caption_text)
    return path


def bars_png(names, values, path, title, ylabel="share", caption_text=None):
    """A simple bar chart (e.g. class mix per staining group)."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(range(len(values)), values, color="#2a78d6")
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    if caption_text:
        caption(path, caption_text)
    return path


def tiles_per_group(images, group, ranking, path, per_group=8, seed=0):
    """One row of random tiles per staining group, most different colour first (shows how the hidden 'hospitals' differ)."""
    rng = np.random.RandomState(seed)
    shown, names = [], []
    for rank, g in enumerate(ranking):
        pool = np.where(group == g)[0]
        pick = rng.permutation(pool)[:per_group]
        for k, i in enumerate(pick):
            shown.append(images[i])
            names.append(f"group {g}" + (" (most different)" if rank == 0 else "") + f", {len(pool)} tiles" if k == 0 else "")
    return tile_grid(shown, names, path, columns=per_group, cell=1.4, title="Example tiles per staining group (rows = groups)")


def augmentation_examples(images, path, jitter=0.3, grey=False, n=6, seed=1):
    """Before / after of the colour change used in training (random scale and shift per colour channel; optional grey-scale)."""
    rng = np.random.RandomState(seed)
    pick = rng.permutation(len(images))[:n]
    before = images[pick].astype(np.float32) / 255.0
    scale = 1 + jitter * (rng.rand(n, 1, 1, 3) * 2 - 1)
    shift = 0.5 * jitter * (rng.rand(n, 1, 1, 3) * 2 - 1)
    after = np.clip(before * scale + shift, 0, 1)
    if grey:
        after = np.repeat(after.mean(axis=3, keepdims=True), 3, axis=3)
    shown = list(before) + list(after)
    names = ["before"] + [""] * (n - 1) + ["after" + (" (grey)" if grey else f" (jitter {jitter})")] + [""] * (n - 1)
    return tile_grid(shown, names, path, columns=n, cell=1.5, title="The same tiles before and after the colour change")


def save_confusion_json(run_dir, y_true, y_predicted):
    """OPTIONAL run-folder file confusion.json (read by the Communicator): {"matrix": 9 x 9 counts, rows = true class}."""
    json.dump({"matrix": confusion_matrix(y_true, y_predicted).tolist()}, open(os.path.join(run_dir, "confusion.json"), "w"))


def save_wrong_tiles_json(run_dir, tile_index, y_true, y_predicted, limit=24, seed=0):
    """OPTIONAL run-folder file wrong_tiles.json: {"indices": positions in the stacked research array (training part first, then
    validation part - the same order as load_research and fast.load's imit_index), "true": [...], "predicted": [...]}.
    Pass the held-out group's tiles; a random sample of at most `limit` wrongly classified ones is kept."""
    tile_index, y_true, y_predicted = (np.asarray(a) for a in (tile_index, y_true, y_predicted))
    wrong = np.where(y_true != y_predicted)[0]
    wrong = np.random.RandomState(seed).permutation(wrong)[:limit]
    json.dump({"indices": tile_index[wrong].tolist(), "true": y_true[wrong].tolist(), "predicted": y_predicted[wrong].tolist()},
              open(os.path.join(run_dir, "wrong_tiles.json"), "w"))
