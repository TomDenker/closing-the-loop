"""
make_standin.py - builds a STAND-IN exam for rehearsals, from hospital-1 data only.

Why: the real exam (the other hospital) must stay closed until the stage. To rehearse the whole machinery
we need an exam that is "somewhat from another place". Here: hospital-1 tiles are grouped by staining colour,
and the group whose colour differs most is held out as the stand-in exam.

Steps:
 1. Load training + validation tiles of the research file (never the real exam file).
 2. For every tile compute 6 colour numbers: mean and spread of each channel of the optical density
    (OD = -log of the brightness; this is the usual stain-oriented colour scale).
 3. Within each tissue class, centre and rescale these numbers (z-score per class), so the groups reflect
    STAINING and not "this class is simply pinker than that class", and every class is represented
    in every group.
 4. Group the tiles with k-means (fixed seed, 5 groups). The group whose centre lies farthest from the
    overall centre (among groups holding 5-30 % of the tiles) becomes the stand-in exam.
 5. Write data/exam_standin/pathmnist_test.npz (arrays test_images/test_labels, same format as the real exam)
    and data/research_standin/pathmnist_trainval.npz (the rest, split 90/10 into train and validation),
    print group sizes and class mix, and save one picture sheet per group (20 random tiles) in
    data/standin_sheets/.

Run:  python3 make_standin.py [--research data/research/pathmnist_trainval.npz]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans

HERE = os.path.dirname(os.path.abspath(__file__))
N_GROUPS, SEED = 5, 0

parser = argparse.ArgumentParser()
parser.add_argument("--research", default=os.path.join(HERE, "data/research/pathmnist_trainval.npz"))
parser.add_argument("--out-dir", default=os.path.join(HERE, "data"))
args = parser.parse_args()

# --- 1. load hospital-1 tiles (training + validation) ---
archive = np.load(args.research)
images = np.concatenate([archive["train_images"], archive["val_images"]])
labels = np.concatenate([archive["train_labels"], archive["val_labels"]]).ravel().astype(np.int64)

# --- 2. colour numbers per tile: mean and spread of optical density per channel ---
optical_density = -np.log((images.astype(np.float32) + 1) / 256.0)
features = np.concatenate([optical_density.mean(axis=(1, 2)), optical_density.std(axis=(1, 2))], axis=1)

# --- 3. z-score the six colour numbers within each class ---
for tissue_class in np.unique(labels):
    in_class = labels == tissue_class
    features[in_class] = (features[in_class] - features[in_class].mean(axis=0)) / (features[in_class].std(axis=0) + 1e-6)

# --- 4. group by colour; pick the most different group ---
group = KMeans(n_clusters=N_GROUPS, n_init=10, random_state=SEED).fit_predict(features)
sizes = np.bincount(group, minlength=N_GROUPS)
distance = np.array([np.linalg.norm(features[group == g].mean(axis=0)) for g in range(N_GROUPS)])
eligible = [g for g in range(N_GROUPS) if 0.05 <= sizes[g] / len(group) <= 0.30]
held_out = max(eligible, key=lambda g: distance[g])

print("group  tiles  share  distance  class mix (share per class 0-8)")
for g in range(N_GROUPS):
    mix = np.bincount(labels[group == g], minlength=9) / sizes[g]
    mark = "  <- STAND-IN EXAM" if g == held_out else ""
    print(f"{g:5d} {sizes[g]:6d} {sizes[g]/len(group):6.1%} {distance[g]:9.2f}  {np.round(mix, 2).tolist()}{mark}")

# --- 5. write files and picture sheets ---
exam_mask = group == held_out
rng = np.random.RandomState(SEED)
rest = np.where(~exam_mask)[0]
rng.shuffle(rest)
n_val = len(rest) // 10
val_idx, train_idx = rest[:n_val], rest[n_val:]
os.makedirs(os.path.join(args.out_dir, "exam_standin"), exist_ok=True)
os.makedirs(os.path.join(args.out_dir, "research_standin"), exist_ok=True)
np.savez_compressed(os.path.join(args.out_dir, "exam_standin/pathmnist_test.npz"),
                    test_images=images[exam_mask], test_labels=labels[exam_mask].reshape(-1, 1))
np.savez_compressed(os.path.join(args.out_dir, "research_standin/pathmnist_trainval.npz"),
                    train_images=images[train_idx], train_labels=labels[train_idx].reshape(-1, 1),
                    val_images=images[val_idx], val_labels=labels[val_idx].reshape(-1, 1))
print(f"stand-in exam: {exam_mask.sum()} tiles; research stand-in: {len(train_idx)} train + {len(val_idx)} validation")

sheet_dir = os.path.join(args.out_dir, "standin_sheets")
os.makedirs(sheet_dir, exist_ok=True)
for g in range(N_GROUPS):
    pick = np.random.RandomState(SEED).choice(np.where(group == g)[0], 20, replace=False)
    figure, axes = plt.subplots(2, 10, figsize=(10, 2.4))
    for axis, index in zip(axes.ravel(), pick):
        axis.imshow(images[index]); axis.axis("off")
    figure.suptitle(f"group {g} ({sizes[g]} tiles)" + ("  STAND-IN EXAM" if g == held_out else ""), fontsize=9)
    figure.savefig(os.path.join(sheet_dir, f"group_{g}.png"), dpi=110, bbox_inches="tight")
    plt.close(figure)
