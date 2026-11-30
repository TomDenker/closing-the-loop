"""
speedrun.py - the routine part of a training run, so that the Researcher's own script stays short (used in the live demo).

The Researcher's script only defines
    make_model()          -> a torch network, N x 3 x 28 x 28 in, N x 9 out
    augment(x)            -> changed training batch (optional; x is normalised, about -2..2)
    prepare_input(x)      -> change applied in training AND evaluation AND at the exam (optional, default: nothing)
and calls   speedrun.run(__file__, globals(), hypothesis="...", what_changed="...", epochs=4, lr=0.005)

This file does the rest: data on the graphics chip, training loop, both accuracy numbers per epoch, all files of the run contract, the
handover folder, and THE LOOK INTO THE NETWORK: for 9 fixed tiles it saves what the network computes while it learns (the
activation maps of its convolution layers and its 9 class probabilities). The page shows exactly these pictures; nothing is invented.
Only research tiles are used; nothing here knows the exam file.
"""
import argparse
import json
import os
import shutil
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from frame import fast, viz
from frame.run_logger import RunLogger

PREDICT = '''"""Handover: loads the Researcher's own script as the network definition and predicts with the trained weights."""
import importlib.util
import os
import torch
from frame import fast

HERE = os.path.dirname(os.path.abspath(__file__))
_LOADED = None


def predict(images):
    """uint8 N x 28 x 28 x 3 -> class probabilities N x 9"""
    global _LOADED
    if _LOADED is None:
        spec = importlib.util.spec_from_file_location("handover_net_" + str(abs(hash(HERE))), os.path.join(HERE, "net_def.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = module.make_model()
        model.load_state_dict(torch.load(os.path.join(HERE, "weights.pt"), map_location="cpu", weights_only=True))
        _LOADED = (model.eval(), getattr(module, "prepare_input", lambda x: x))
    model, prepare_input = _LOADED
    with torch.no_grad():
        return torch.softmax(model(prepare_input(fast.prepare_numpy(images))), dim=1).numpy()
'''


class NetworkCamera:
    """Saves what the network computes for the fixed tiles in S/work/explore/probe.npz (made by display.py)."""

    def __init__(self, run_dir, model, forward, device):
        probe = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(run_dir))), "work", "explore", "probe.npz")
        self.ready = os.path.exists(probe)
        if not self.ready:
            return
        archive = np.load(probe)
        self.labels, self.model, self.forward = archive["labels"], model, forward
        self.x = torch.from_numpy(np.ascontiguousarray(archive["images"])).permute(0, 3, 1, 2).contiguous().to(device)
        self.folder = os.path.join(run_dir, "nn")
        os.makedirs(self.folder, exist_ok=True)
        convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
        pick = sorted({int(round(i)) for i in np.linspace(0, len(convs) - 1, min(4, len(convs)))}) if convs else []
        self.layers, self.maps, self.channels, self.history, self.losses = [convs[i] for i in pick], {}, {}, [], []
        for j, layer in enumerate(self.layers):
            layer.register_forward_hook(lambda m, i, out, j=j: self.maps.__setitem__(j, out.detach()) if self.recording else None)
        self.recording = False

    def blueprint(self, run_dir):
        """The network as a list of layers with their output sizes (the page draws the winning network from it)."""
        if not self.ready:
            return
        rows, hooks = [], []
        for m in self.model.modules():
            if not list(m.children()) and isinstance(m, (nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d, nn.Linear)):
                hooks.append(m.register_forward_hook(lambda m, i, out: rows.append({"type": type(m).__name__, "shape": list(out.shape[1:])})))
        try:
            self.model.eval()
            with torch.no_grad():
                self.forward(fast.prepare(self.x[:1]))
            with open(os.path.join(run_dir, "blueprint.json"), "w") as handle:
                json.dump({"layers": rows, "parameters": sum(p.numel() for p in self.model.parameters())}, handle)
        except Exception as error:
            print("no blueprint:", error, flush=True)
        for h in hooks:
            h.remove()

    def shoot(self, epoch, step, loss):
        """One picture of the network right now. Must never stop the training."""
        if not self.ready:
            return
        try:
            import matplotlib.cm as cm
            import matplotlib.pyplot as plt
            was_training = self.model.training
            self.model.eval()
            self.recording = True
            with torch.no_grad():
                probabilities = torch.softmax(self.forward(fast.prepare(self.x)), 1).cpu().numpy()
            self.recording = False
            self.model.train(was_training)
            for j in range(len(self.layers)):
                maps = F.relu(self.maps[j]).cpu().numpy()                      # tiles x channels x h x w
                if j not in self.channels:                                      # the same 6 channels all the time, so change is visible
                    self.channels[j] = np.argsort(-maps.std((2, 3)).mean(0))[:6]
                for t in range(len(maps)):
                    chosen = maps[t][self.channels[j]]
                    cells = [c / (c.max() + 1e-6) for c in chosen] + [np.zeros_like(chosen[0])] * (6 - len(chosen))
                    h, w = cells[0].shape
                    sheet = np.ones((3 * h + 2, 2 * w + 1)) * np.nan
                    for k, c in enumerate(cells):
                        r, q = divmod(k, 2)
                        sheet[r * (h + 1):r * (h + 1) + h, q * (w + 1):q * (w + 1) + w] = c
                    rgba = cm.magma(np.nan_to_num(sheet))
                    rgba[np.isnan(sheet)] = (0, 0, 0, 0)
                    target = os.path.join(self.folder, f"t{t}_l{j}.png")
                    plt.imsave(target + ".tmp", rgba, format="png")
                    os.replace(target + ".tmp", target)
            if step:
                self.losses.append(round(float(loss), 3))
            self.history.append([round(float(probabilities[t][self.labels[t]]), 3) for t in range(len(self.labels))])
            state = {"epoch": epoch, "step": step, "loss": round(float(loss), 3), "shot": len(self.history), "time": time.time(),
                     "layers": [f"layer {i + 1}: {m.out_channels} filters" for i, m in enumerate(self.layers)],
                     "probabilities": [[round(float(p), 3) for p in row] for row in probabilities], "true_class_history": self.history, "loss_history": self.losses}
            with open(os.path.join(self.folder, "live.json.tmp"), "w") as handle:
                json.dump(state, handle)
            os.replace(os.path.join(self.folder, "live.json.tmp"), os.path.join(self.folder, "live.json"))
        except Exception as error:
            self.recording, self.ready = False, False
            print("network camera switched off:", type(error).__name__, error, flush=True)


def run(script_file, names, hypothesis, what_changed, epochs=4, lr=0.005, batch_size=256, max_train=20000):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    search_dir = os.path.dirname(os.path.dirname(os.path.abspath(args.run_dir)))
    groups_file = os.path.join(search_dir, "work", "explore", "stain_groups.npz")
    device = fast.get_device()
    data = fast.load(args.data, groups_file, holdout_rank=0, device=device, max_train=max_train, seed=args.seed)
    model = names["make_model"]().to(device)
    augment, prepare_input = names.get("augment", lambda x: x), names.get("prepare_input", lambda x: x)
    forward = lambda x: model(prepare_input(x))
    config = {"hypothesis": hypothesis, "what_changed": what_changed, "epochs": epochs, "lr": lr, "batch_size": batch_size,
              "max_train": max_train, "seed": args.seed, "optimizer": "AdamW, one-cycle learning rate", "train_tiles": len(data.train_x),
              "val_tiles": len(data.val_x), "held_out_tiles": len(data.imit_x), "holdout_rank": [0]}
    logger = RunLogger(args.run_dir, config, hypothesis, what_changed)
    camera = NetworkCamera(args.run_dir, model, forward, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    steps = len(data.train_x) // batch_size
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=epochs * steps)

    @torch.no_grad()
    def predict(x_uint8):
        model.eval()
        return torch.cat([forward(fast.prepare(x_uint8[i:i + 2048])).argmax(1).cpu() for i in range(0, len(x_uint8), 2048)]).numpy()

    camera.blueprint(args.run_dir)
    camera.shoot(0, 0, 0.0)                                    # before learning: the network guesses
    for epoch in range(1, epochs + 1):
        losses = []
        for step, (x, y) in enumerate(fast.train_batches(data, batch_size), 1):
            model.train()
            loss = F.cross_entropy(forward(augment(x)), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            losses.append(loss.detach())
            if step % max(1, steps // 3) == 0:
                camera.shoot(epoch, step, loss.item())
        val_acc = float((predict(data.val_x) == data.val_y.cpu().numpy()).mean())
        predicted = predict(data.imit_x)
        truth = data.imit_y.cpu().numpy()
        imit_acc = float((predicted == truth).mean())
        mean_loss = float(torch.stack(losses).mean())
        with np.errstate(divide="ignore", invalid="ignore"):                  # more numbers on the held-out group than plain accuracy
            matrix = np.zeros((9, 9), int)
            np.add.at(matrix, (truth, predicted), 1)
            recall = matrix.diagonal() / np.maximum(matrix.sum(1), 1)
            precision = matrix.diagonal() / np.maximum(matrix.sum(0), 1)
            f1 = 2 * recall * precision / np.maximum(recall + precision, 1e-9)
        logger.epoch(epoch, mean_loss, val_acc, imit_acc=imit_acc, extra={"balanced_acc": round(float(recall.mean()), 4), "macro_f1": round(float(f1.mean()), 4),
                                                                            "recall_per_class": [round(float(r), 3) for r in recall]})
        print(f"epoch {epoch} loss {mean_loss:.3f} val {val_acc:.4f} held-out group {imit_acc:.4f}", flush=True)

    viz.save_confusion_json(args.run_dir, truth, predicted)
    viz.save_wrong_tiles_json(args.run_dir, data.imit_index, truth, predicted)
    for c, name in enumerate(viz.CLASS_NAMES):
        if (truth == c).any():
            print(f"held-out group, {name}: {(predicted[truth == c] == c).mean():.3f} of {(truth == c).sum()}", flush=True)
    handover = os.path.join(args.run_dir, "handover")
    os.makedirs(handover, exist_ok=True)
    shutil.copy(script_file, os.path.join(handover, "net_def.py"))
    with open(os.path.join(handover, "predict.py"), "w") as handle:
        handle.write(PREDICT)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, os.path.join(handover, "weights.pt"))
    logger.finish(sum(p.numel() for p in model.parameters()))
