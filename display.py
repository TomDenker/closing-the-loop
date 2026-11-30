"""
display.py - prepares the pathology pictures of the page (code only, no model call). Called by orchestrator.py after the staining groups exist.

 - S/communicator/s_<k>.png      sharp tiles (224 pixels, from data/display/tiles224.npz, see prepare_display.py) for the picture wall
 - S/communicator/p_<k>.png      the 9 tiles the network is watched on (sharp), q_<k>.png the same tile as the network gets it (28 pixels)
 - S/display.json                what each picture shows
 - S/work/explore/probe.npz      the same 9 tiles as numbers, for frame/speedrun.py (the look into the network)
Only hospital-1 research tiles. For the 9 watched tiles, tiles of the held-out staining group are preferred: no network ever trains on them.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SHARP = os.path.join(HERE, "data", "display", "tiles224.npz")


def prepare(search_dir, data_path, groups_file, per_class=10):
    if not os.path.exists(SHARP):
        return False
    import matplotlib.pyplot as plt
    sharp = np.load(SHARP)
    big, labels, source = sharp["images"], sharp["labels"], sharp["index"]
    research = np.load(data_path)["train_images"]
    position = {t.tobytes(): i for i, t in enumerate(research)}
    full = np.load(os.path.join(HERE, "data", "research", "pathmnist_trainval.npz"))["train_images"][:source.max() + 1]
    where = np.array([position.get(full[s].tobytes(), -1) for s in source])           # row of each sharp tile in the research file
    groups = np.load(groups_file)
    held = np.array([w >= 0 and groups["group"][w] == groups["ranking"][0] for w in where])
    pics = os.path.join(search_dir, "communicator")
    os.makedirs(pics, exist_ok=True)
    rng = np.random.RandomState(4)
    tile_group = np.array([int(groups["group"][w]) if w >= 0 else -1 for w in where])
    stain = []                                                                         # sharp examples and average colour per staining group
    every = np.load(data_path)
    all_images = np.concatenate([every["train_images"], every["val_images"]])
    all_labels = np.concatenate([every["train_labels"], every["val_labels"]]).ravel()
    for rank, g in enumerate(list(groups["ranking"])):
        mine = rng.permutation(np.where((tile_group == g) & (labels != 1))[0])[:8]       # 1 = background: no tissue, no staining
        names = []
        for i in mine:
            names.append(f"g_{rank}_{len(names)}.png")
            plt.imsave(os.path.join(pics, names[-1]), big[i])
        member = groups["group"] == g
        stain.append({"rank": rank, "id": int(g), "tiles": int(member.sum()), "pics": names, "colour": [int(v) for v in all_images[member].mean((0, 1, 2))]})
    stats = {"total": int(len(all_images)), "train": int(len(every["train_images"])), "val": int(len(every["val_images"])),
             "per_class": [int(v) for v in np.bincount(all_labels, minlength=9)]}
    wall, probe = [], []
    for c in range(9):
        mine = rng.permutation(np.where((labels == c) & (where >= 0))[0])
        unseen = [i for i in mine if held[i]]
        first = unseen[0] if unseen else mine[0]
        probe.append(first)
        for i in [i for i in mine if i != first][:per_class]:
            wall.append({"pic": f"s_{len(wall)}.png", "cls": c, "held_out": bool(held[i])})
            plt.imsave(os.path.join(pics, wall[-1]["pic"]), big[i])
    watched = []
    for k, i in enumerate(probe):
        plt.imsave(os.path.join(pics, f"p_{k}.png"), big[i])
        plt.imsave(os.path.join(pics, f"q_{k}.png"), research[where[i]])
        watched.append({"pic": f"p_{k}.png", "small": f"q_{k}.png", "cls": k, "held_out": bool(held[i])})
    np.savez(os.path.join(os.path.dirname(groups_file), "probe.npz"), images=research[where[probe]], labels=labels[probe])
    with open(os.path.join(search_dir, "display.json"), "w") as handle:
        json.dump({"wall": wall, "watched": watched, "stain": stain, "stats": stats}, handle)
    return True
