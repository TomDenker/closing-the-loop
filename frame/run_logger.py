"""
run_logger.py - the run-folder format every training run must write.

A training script (written by the Researcher) uses this helper, or writes the same files by hand:
  <run_dir>/config.json     the settings of the run
  <run_dir>/metrics.jsonl   one line per epoch: epoch, seconds, train_loss, val_acc, imit_acc, val_auc (may be null)
  <run_dir>/result.json     final validation numbers, seconds, parameter count, hypothesis, what_changed
Plots (png) in the same folder are optional.
"""
import json
import os
import time


class RunLogger:
    def __init__(self, run_dir, config, hypothesis, what_changed):
        self.run_dir = run_dir
        self.hypothesis = hypothesis
        self.what_changed = what_changed
        self.start = time.time()
        self.best_val_acc = None
        self.best_epoch = None
        self.last = {}
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "config.json"), "w") as handle:
            json.dump(config, handle, indent=2)
        open(os.path.join(run_dir, "metrics.jsonl"), "w").close()

    def epoch(self, epoch, train_loss, val_acc, val_auc=None, seconds=None, extra=None, imit_acc=None):
        """imit_acc = accuracy on the held-out staining group (required by run_contract.py)."""
        row = {"epoch": epoch, "seconds": round(seconds if seconds is not None else time.time() - self.start, 1),
               "train_loss": train_loss, "val_acc": val_acc, "val_auc": val_auc, **(extra or {})}
        if imit_acc is not None:
            row["imit_acc"] = imit_acc
        with open(os.path.join(self.run_dir, "metrics.jsonl"), "a") as handle:
            handle.write(json.dumps(row) + "\n")
        if self.best_val_acc is None or val_acc > self.best_val_acc:
            self.best_val_acc, self.best_epoch = val_acc, epoch
        self.last = row

    def finish(self, n_params, status="finished", extra=None, imit_acc=None):
        """n_params = ONE whole number. imit_acc defaults to the value of the last logged epoch."""
        if imit_acc is None:
            imit_acc = self.last.get("imit_acc")
        result = {"status": status, "best_val_acc": self.best_val_acc, "best_epoch": self.best_epoch,
                  "final_val_acc": self.last.get("val_acc"), "final_val_auc": self.last.get("val_auc"),
                  "seconds": round(time.time() - self.start, 1), "n_params": n_params,
                  "imit_acc": imit_acc, "hypothesis": self.hypothesis, "what_changed": self.what_changed, **(extra or {})}
        with open(os.path.join(self.run_dir, "result.json"), "w") as handle:
            json.dump(result, handle, indent=2)
        return result
