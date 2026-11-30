"""
baseline_train.py - a small STARTING POINT training script the Researcher may rewrite freely.

Trains the tiny network from baseline_predict.py on the research data (training images), measures accuracy
and AUC on the VALIDATION images after every epoch, and writes the run folder (config.json, metrics.jsonl,
result.json) plus a handover/ folder (predict.py + weights.pt) the Examiner can load.

Started by the runner:  python3 baseline_train.py --run-dir <dir> --data <research npz> [--epochs 3]
Runs in well under a minute on the Mac with the default --max-train 20000 (smoke-test size);
use --max-train 0 for all training images.
Never touches exam data: it only knows the path it is given, and the runner refuses exam paths.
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

parser = argparse.ArgumentParser()
parser.add_argument("--run-dir", required=True)
parser.add_argument("--data", required=True)
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--width", type=int, default=32)
parser.add_argument("--lr", type=float, default=0.01)
parser.add_argument("--batch-size", type=int, default=256)
parser.add_argument("--max-train", type=int, default=20000)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

# --- data: training and validation images only ---
torch.manual_seed(args.seed)
np.random.seed(args.seed)
archive = np.load(args.data)
x_train, y_train = archive["train_images"], archive["train_labels"].ravel().astype(np.int64)
x_val, y_val = archive["val_images"], archive["val_labels"].ravel().astype(np.int64)
if args.max_train:
    keep = np.random.permutation(len(x_train))[:args.max_train]
    x_train, y_train = x_train[keep], y_train[keep]

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = TinyNet(args.width).to(device)
n_params = sum(p.numel() for p in model.parameters())
steps_per_epoch = len(x_train) // args.batch_size
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch)

logger = RunLogger(args.run_dir, vars(args), hypothesis="baseline: tiny CNN, flips only, no stain handling",
                   what_changed="nothing (starting point)")


def validate():
    model.eval()
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(x_val), 1000):
            batch = to_input(x_val[start:start + 1000]).to(device)
            probabilities.append(torch.softmax(model(batch), dim=1).cpu())
    probabilities = torch.cat(probabilities).numpy()
    return float((probabilities.argmax(1) == y_val).mean()), float(roc_auc_score(y_val, probabilities, multi_class="ovr"))


# --- training loop ---
t_start = time.time()
for epoch in range(1, args.epochs + 1):
    model.train()
    order = np.random.permutation(len(x_train))
    losses = []
    for step in range(steps_per_epoch):
        idx = order[step * args.batch_size:(step + 1) * args.batch_size]
        batch = to_input(x_train[idx]).to(device)
        if np.random.rand() < 0.5:                      # histology has no "up": flips are safe
            batch = batch.flip(3)
        if np.random.rand() < 0.5:
            batch = batch.flip(2)
        loss = F.cross_entropy(model(batch), torch.from_numpy(y_train[idx]).to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        losses.append(loss.item())
    accuracy, auc = validate()
    logger.epoch(epoch, float(np.mean(losses)), accuracy, auc, seconds=time.time() - t_start)
    print(f"epoch {epoch}/{args.epochs} loss {np.mean(losses):.3f} val acc {accuracy:.4f} val auc {auc:.4f}", flush=True)

# --- handover folder for the Examiner: predict.py + weights ---
handover = os.path.join(args.run_dir, "handover")
os.makedirs(handover, exist_ok=True)
shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_predict.py"),
            os.path.join(handover, "predict.py"))
torch.save({"width": args.width, "weights": {k: v.cpu() for k, v in model.state_dict().items()}},
           os.path.join(handover, "weights.pt"))
logger.finish(n_params)
