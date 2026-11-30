"""
staining.py - finds hidden staining batches in hospital-1 tiles (same recipe as make_standin.py).

Why: tiles from one hospital still differ in staining colour (different slides / staining days). Grouping them by
colour gives (a) a picture of the hidden batches and (b) a cheap imitation of "a new hospital": hold the group with the
most different colour out of training and see how well the model copes.

Steps (identical to make_standin.py, so the numbers match):
 1. Per tile: mean and spread of each channel of the optical density (OD = -log of brightness) = 6 colour numbers.
 2. Within each tissue class, centre and rescale the 6 numbers (z-score), so groups reflect staining and not "this class is pinker".
 3. k-means (fixed seed) into 5 groups; rank groups by distance of their centre from the overall centre.
Only research-side arrays are used (training + validation tiles). Never the exam file.
"""
import numpy as np
from sklearn.cluster import KMeans

N_GROUPS, SEED = 5, 0


def colour_features(images, chunk=10000):
    """N x 6 numbers per tile: mean and std of optical density per colour channel (computed in chunks to save memory)."""
    out = []
    for start in range(0, len(images), chunk):
        od = -np.log((images[start:start + chunk].astype(np.float32) + 1) / 256.0)
        out.append(np.concatenate([od.mean(axis=(1, 2)), od.std(axis=(1, 2))], axis=1))
    return np.concatenate(out)


def stain_groups(images, labels, n_groups=N_GROUPS, seed=SEED):
    """Return (group id per tile, groups ranked from MOST different colour to least, distance per group, group sizes)."""
    features = colour_features(images)
    labels = np.asarray(labels).ravel()
    for tissue_class in np.unique(labels):                     # z-score within each class
        mask = labels == tissue_class
        features[mask] = (features[mask] - features[mask].mean(axis=0)) / (features[mask].std(axis=0) + 1e-6)
    group = KMeans(n_clusters=n_groups, n_init=5, random_state=seed).fit_predict(features)
    sizes = np.bincount(group, minlength=n_groups)
    distance = np.array([np.linalg.norm(features[group == g].mean(axis=0)) for g in range(n_groups)])
    # a usable "imitation hospital" holds 5-30 % of the tiles; rank those first, most different first
    eligible = [g for g in range(n_groups) if 0.05 <= sizes[g] / len(group) <= 0.30]
    ranking = sorted(eligible, key=lambda g: -distance[g]) + [g for g in range(n_groups) if g not in eligible]
    return group, ranking, distance, sizes
