"""
train.py - ONE training run from a JSON config.

  python3 train.py configs/baseline.json --id baseline

What it does: trains a small image classifier on the PathMNIST TRAINING images,
measures accuracy and AUC on the VALIDATION images after every epoch, and writes
runs/<id>/metrics.json (loss curve, validation curves, run time, parameter count),
runs/<id>/config.json and runs/<id>/best.pt (weights of the best validation epoch).

It never touches the test split (see data.py). Uses the Mac GPU (MPS) when available,
otherwise the CPU. A per-run time limit (time_limit_s in the config) ends the run
cleanly: the current epoch is cut, evaluated, and saved.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

import data
import models
import space

HERE = os.path.dirname(os.path.abspath(__file__))


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_float_images(batch_uint8):
    """uint8 N x H x W x 3  ->  float N x 3 x H x W in [0, 1]."""
    # .contiguous(): MPS gives wrong results / backward errors on the permuted memory layout
    return batch_uint8.permute(0, 3, 1, 2).contiguous().float() / 255.0


def augment(x, cfg):
    """Random augmentation on a whole batch (on the GPU). Histology has no 'up', so flips/rotations are safe."""
    n = x.shape[0]
    if cfg["aug_flip"]:
        flip_h = torch.rand(n, device=x.device) < 0.5
        x = torch.where(flip_h[:, None, None, None], x.flip(3), x)
        flip_v = torch.rand(n, device=x.device) < 0.5
        x = torch.where(flip_v[:, None, None, None], x.flip(2), x)
    if cfg["aug_rot90"]:
        x = torch.rot90(x, int(torch.randint(0, 4, (1,))), dims=(2, 3))   # same turn for the whole batch
    if cfg["aug_color"]:
        brightness = 1 + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.4      # +-20 %
        contrast = 1 + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.4        # +-20 %
        channel = 1 + (torch.rand(n, 3, 1, 1, device=x.device) - 0.5) * 0.2         # +-10 % per colour channel
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - mean) * contrast + mean) * brightness * channel
        x = x.clamp(0, 1)
    return x


def normalise(x):
    return (x - 0.5) / 0.25


@torch.no_grad()
def evaluate(model, x_uint8, y, device, chunk=1000):
    """Accuracy and macro one-vs-rest AUC on a labelled set."""
    model.eval()
    probs = []
    for start in range(0, len(x_uint8), chunk):
        xb = normalise(to_float_images(x_uint8[start:start + chunk]))
        probs.append(F.softmax(model(xb), dim=1).float().cpu())
    probs = torch.cat(probs).numpy()
    labels = y.cpu().numpy()
    accuracy = float((probs.argmax(1) == labels).mean())
    auc = float(roc_auc_score(labels, probs, multi_class="ovr"))
    return accuracy, auc


def run(cfg, run_dir):
    cfg = space.validate_config(cfg)
    os.makedirs(run_dir, exist_ok=True)
    json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    device = pick_device()

    x_train, y_train, x_val, y_val = data.load_train_val(cfg["resolution"])
    x_train = torch.from_numpy(x_train).to(device); y_train = torch.from_numpy(y_train).to(device)
    x_val = torch.from_numpy(x_val).to(device);     y_val = torch.from_numpy(y_val).to(device)

    model = models.build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    steps_per_epoch = len(x_train) // cfg["batch_size"]
    if cfg["optimizer"] == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    else:
        opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9, nesterov=True,
                              weight_decay=cfg["weight_decay"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["epochs"] * steps_per_epoch)

    metrics = {"run_id": os.path.basename(run_dir), "device": str(device), "n_params": n_params,
               "train_loss": [], "val_acc": [], "val_auc": [], "epoch_seconds": [],
               "status": "running", "best_val_acc": None, "best_epoch": None, "run_seconds": None}
    best_state, t0, stop = None, time.time(), False
    print(f"[{metrics['run_id']}] {cfg['arch']} on {device}, {n_params/1e6:.2f} M params, {cfg['epochs']} epochs", flush=True)

    for epoch in range(cfg["epochs"]):
        model.train()
        t_epoch, losses = time.time(), []
        order = torch.randperm(len(x_train), device=device)
        for step in range(steps_per_epoch):
            idx = order[step * cfg["batch_size"]:(step + 1) * cfg["batch_size"]]
            xb = normalise(augment(to_float_images(x_train[idx]), cfg))
            loss = F.cross_entropy(model(xb), y_train[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            if step % 20 == 0:
                losses.append(loss.item())
                if time.time() - t0 > cfg["time_limit_s"]:
                    stop = True
                    break
        acc, auc = evaluate(model, x_val, y_val, device)
        metrics["train_loss"].append(float(np.mean(losses)))
        metrics["val_acc"].append(acc); metrics["val_auc"].append(auc)
        metrics["epoch_seconds"].append(round(time.time() - t_epoch, 1))
        if metrics["best_val_acc"] is None or acc > metrics["best_val_acc"]:
            metrics["best_val_acc"], metrics["best_epoch"] = acc, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        metrics["run_seconds"] = round(time.time() - t0, 1)
        print(f"  epoch {epoch+1}/{cfg['epochs']}  loss {metrics['train_loss'][-1]:.3f}  "
              f"val acc {acc:.4f}  val auc {auc:.4f}  ({metrics['epoch_seconds'][-1]} s)", flush=True)
        json.dump(metrics, open(os.path.join(run_dir, "metrics.json"), "w"), indent=2)
        if stop:
            break
    metrics["status"] = "time_limit" if stop else "finished"
    metrics["run_seconds"] = round(time.time() - t0, 1)
    json.dump(metrics, open(os.path.join(run_dir, "metrics.json"), "w"), indent=2)
    torch.save(best_state, os.path.join(run_dir, "best.pt"))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="path to a JSON config (see configs/)")
    parser.add_argument("--id", help="run name (default: config file name + time)")
    parser.add_argument("--runs-dir", default=os.path.join(HERE, "runs"))
    args = parser.parse_args()
    cfg = json.load(open(args.config))
    run_id = args.id or os.path.splitext(os.path.basename(args.config))[0] + time.strftime("_%H%M%S")
    result = run(cfg, os.path.join(args.runs_dir, run_id))
    print(f"done: best val acc {result['best_val_acc']:.4f} (epoch {result['best_epoch']}), {result['run_seconds']} s")
