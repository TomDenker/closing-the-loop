"""
dry_train_template.py - the training script the DRY Researcher copies into its scratch folder and edits (one CONFIG line).

What a run does (plain steps):
 1. Load the research tiles (training + validation) and the staining-group file made in the "get to know the data" phase.
 2. Hold the most different staining group(s) OUT of training: they are the "imitation hospital".
 3. Train the small network from baseline_predict.py; optional changes (see CONFIG): colour jitter, grey-scale input, width.
 4. After every epoch measure two numbers: val_acc (ordinary validation tiles) and imit_acc (the held-out staining group).
    The gap between them is the problem to attack: it tells how much a model suffers from a new staining.
 5. Write the run folder (config.json, metrics.jsonl, result.json) and a handover/ folder (predict.py + weights) for the Examiner.

Started by the runner:  python3 <this file> --run-dir <dir> --data <research npz>
Only the research file is read; the runner refuses anything that points at the exam.
"""
import argparse
import os
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from baseline_predict import TinyNet, to_input
from frame.run_logger import RunLogger

CONFIG = {"hypothesis": "baseline", "what_changed": "nothing", "width": 32, "epochs": 6, "lr": 0.01, "batch_size": 256, "max_train": 20000, "jitter": 0.0, "grey": False, "holdout_rank": [0], "groups_file": "", "seed": 0}  # CONFIG-LINE

parser = argparse.ArgumentParser()
parser.add_argument("--run-dir", required=True)
parser.add_argument("--data", required=True)
args = parser.parse_args()
torch.manual_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])

# --- 1. data and staining groups ---
archive = np.load(args.data)
images = np.concatenate([archive["train_images"], archive["val_images"]])
labels = np.concatenate([archive["train_labels"], archive["val_labels"]]).ravel().astype(np.int64)
n_train = len(archive["train_images"])
groups = np.load(CONFIG["groups_file"])
group_of_tile, ranking = groups["group"], list(groups["ranking"])

# --- 2. imitation hospital = the chosen staining group(s), removed from training and from ordinary validation ---
held_groups = [ranking[r] for r in CONFIG["holdout_rank"]]
imitation = np.isin(group_of_tile, held_groups)
is_train = (np.arange(len(images)) < n_train) & ~imitation
is_val = (np.arange(len(images)) >= n_train) & ~imitation
train_idx = np.where(is_train)[0]
if CONFIG["max_train"]:
    train_idx = np.random.permutation(train_idx)[:CONFIG["max_train"]]
val_idx, imit_idx = np.where(is_val)[0], np.where(imitation)[0]

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = TinyNet(CONFIG["width"]).to(device)
n_params = sum(p.numel() for p in model.parameters())
steps_per_epoch = len(train_idx) // CONFIG["batch_size"]
optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"])
schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=CONFIG["lr"], total_steps=CONFIG["epochs"] * steps_per_epoch)
logger = RunLogger(args.run_dir, {**CONFIG, "held_out_groups": [int(g) for g in held_groups]},
                   CONFIG["hypothesis"], CONFIG["what_changed"])


def make_grey(batch):
    """Replace the three colour channels by their average (removes staining colour, keeps structure)."""
    return batch.mean(dim=1, keepdim=True).repeat(1, 3, 1, 1)


def prepare(batch_uint8):
    x = to_input(batch_uint8)
    return make_grey(x) if CONFIG["grey"] else x


def score(index):
    model.eval()
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(index), 1000):
            batch = prepare(images[index[start:start + 1000]]).to(device)
            probabilities.append(torch.softmax(model(batch), dim=1).cpu())
    probabilities = torch.cat(probabilities).numpy()
    y = labels[index]
    auc = float(roc_auc_score(y, probabilities, multi_class="ovr", labels=list(range(9)))) if len(set(y)) == 9 else None
    return float((probabilities.argmax(1) == y).mean()), auc


# --- 3./4. training loop; two numbers per epoch ---
t_start = time.time()
for epoch in range(1, CONFIG["epochs"] + 1):
    model.train()
    order = np.random.permutation(train_idx)
    losses = []
    for step in range(steps_per_epoch):
        idx = order[step * CONFIG["batch_size"]:(step + 1) * CONFIG["batch_size"]]
        batch = prepare(images[idx]).to(device)
        if CONFIG["jitter"]:                    # random colour scale and shift per tile: imitates other staining
            scale = 1 + CONFIG["jitter"] * (torch.rand(len(idx), 3, 1, 1, device=device) * 2 - 1)
            shift = CONFIG["jitter"] * (torch.rand(len(idx), 3, 1, 1, device=device) * 2 - 1)
            batch = batch * scale + shift
        if np.random.rand() < 0.5:              # histology has no "up": flips are safe
            batch = batch.flip(3)
        if np.random.rand() < 0.5:
            batch = batch.flip(2)
        loss = F.cross_entropy(model(batch), torch.from_numpy(labels[idx]).to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        losses.append(loss.item())
    val_acc, val_auc = score(val_idx)
    imit_acc, _ = score(imit_idx)
    logger.epoch(epoch, float(np.mean(losses)), val_acc, val_auc, seconds=time.time() - t_start, extra={"imit_acc": imit_acc})
    print(f"epoch {epoch} loss {np.mean(losses):.3f} val {val_acc:.4f} imitation-hospital {imit_acc:.4f}", flush=True)

# --- 4b. a picture for the people watching: confusion matrix on the held-out staining group (numbers stay the basis; this is the chart of them) ---
from frame import viz
model.eval()
with torch.no_grad():
    imit_predicted = torch.cat([model(prepare(images[imit_idx[s:s + 1000]]).to(device)).argmax(1).cpu() for s in range(0, len(imit_idx), 1000)]).numpy()
plots_dir = os.path.join(args.run_dir, "plots")
os.makedirs(plots_dir, exist_ok=True)
viz.confusion_png(viz.confusion_matrix(labels[imit_idx], imit_predicted), os.path.join(plots_dir, "confusion_held_out_group.png"),
                  caption_text=f"Held-out staining group ({len(imit_idx)} tiles): which tissue classes this model mixes up, accuracy {imit_acc:.1%}.")

viz.save_confusion_json(args.run_dir, labels[imit_idx], imit_predicted)            # optional files the live page can draw from
viz.save_wrong_tiles_json(args.run_dir, imit_idx, labels[imit_idx], imit_predicted)

# --- 5. handover for the Examiner: predict.py + weights (grey-scale input is repeated at prediction time) ---
handover = os.path.join(args.run_dir, "handover")
os.makedirs(handover, exist_ok=True)
import baseline_predict
shutil.copy(baseline_predict.__file__, os.path.join(handover, "baseline_net.py"))
open(os.path.join(handover, "predict.py"), "w").write(f'''import os
import numpy as np
import torch
from baseline_net import TinyNet, to_input

HERE = os.path.dirname(os.path.abspath(__file__))
GREY = {bool(CONFIG["grey"])!r}
_MODEL = None


def predict(images):
    """uint8 N x 28 x 28 x 3 -> class probabilities N x 9"""
    global _MODEL
    if _MODEL is None:
        state = torch.load(os.path.join(HERE, "weights.pt"), map_location="cpu", weights_only=True)
        _MODEL = TinyNet(state["width"])
        _MODEL.load_state_dict(state["weights"])
        _MODEL.eval()
    with torch.no_grad():
        x = to_input(images)
        if GREY:
            x = x.mean(dim=1, keepdim=True).repeat(1, 3, 1, 1)
        return torch.softmax(_MODEL(x), dim=1).numpy()
''')
torch.save({"width": CONFIG["width"], "weights": {k: v.cpu() for k, v in model.state_dict().items()}}, os.path.join(handover, "weights.pt"))
logger.finish(n_params, extra={"imit_acc": imit_acc, "n_imitation_tiles": int(len(imit_idx))})
