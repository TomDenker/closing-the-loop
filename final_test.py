"""
final_test.py - the ONE evaluation on the TEST set (a different hospital than train/validation).

  python3 final_test.py                 # picks the best run by VALIDATION accuracy from runs/log.jsonl
  python3 final_test.py --run-id r03    # or name the run yourself (e.g. baseline / stronger)

Run it once, at the very end, after the search has stopped. It refuses to run a second time unless
--force is given (and then writes a note into runs/FINAL_TEST_FORCED.log), because a test set that
has been looked at several times is no longer a test set. loop.py cannot call this file.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

import models
import space
import train

HERE = os.path.dirname(os.path.abspath(__file__))
# Published reference: Yang et al., MedMNIST v2, Scientific Data 10(1), 2023, Table 2 (ResNet-18, 28 x 28 input).
REFERENCE = {"source": "MedMNIST v2 paper (Yang et al. 2023), ResNet-18 (28), PathMNIST test set",
             "test_auc": 0.983, "test_acc": 0.907}


def load_test(resolution):
    """The ONLY function in the project that returns test images."""
    import data
    archive = np.load(data.npz_path(resolution))
    return archive["test_images"], archive["test_labels"].ravel().astype(np.int64)


def choose_run(runs_dir, run_id):
    if run_id:
        return run_id
    rows = [json.loads(line) for line in open(os.path.join(runs_dir, "log.jsonl")) if line.strip()]
    return max(rows, key=lambda r: r["val_acc"])["run_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", default=os.path.join(HERE, "runs"))
    parser.add_argument("--run-id", help="default: best validation accuracy in log.jsonl")
    parser.add_argument("--force", action="store_true", help="evaluate again although FINAL_TEST.json exists (logged)")
    args = parser.parse_args()

    out_file = os.path.join(args.runs_dir, "FINAL_TEST.json")
    if os.path.exists(out_file) and not args.force:
        print(f"REFUSED: {out_file} already exists - the test set is used once. (--force overrides and is logged.)")
        sys.exit(1)
    if os.path.exists(out_file) and args.force:
        with open(os.path.join(args.runs_dir, "FINAL_TEST_FORCED.log"), "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} test set evaluated AGAIN with --force\n")

    run_id = choose_run(args.runs_dir, args.run_id)
    run_dir = os.path.join(args.runs_dir, run_id)
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    metrics = json.load(open(os.path.join(run_dir, "metrics.json")))

    device = train.pick_device()
    model = models.build_model(cfg).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt")))
    x_test, y_test = load_test(cfg["resolution"])
    acc, auc = train.evaluate(model, torch.from_numpy(x_test).to(device), torch.from_numpy(y_test).to(device), device)

    result = {"run_id": run_id, "config": cfg, "n_test": int(len(y_test)),
              "val_acc": metrics["best_val_acc"], "val_auc": metrics["val_auc"][metrics["best_epoch"] - 1],
              "test_acc": acc, "test_auc": auc, "reference": REFERENCE,
              "forced": bool(args.force), "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(result, open(out_file, "w"), indent=2)

    print(f"Run {run_id} ({cfg['arch']}, resolution {cfg['resolution']})")
    print(f"                accuracy    AUC")
    print(f"validation      {result['val_acc']:.4f}     {result['val_auc']:.4f}   (same hospital as training)")
    print(f"TEST            {acc:.4f}     {auc:.4f}   (other hospital, n={len(y_test)})")
    print(f"published       {REFERENCE['test_acc']:.4f}     {REFERENCE['test_auc']:.4f}   ({REFERENCE['source']})")
    print(f"gap validation -> test: {100*(result['val_acc']-acc):.1f} accuracy points")


if __name__ == "__main__":
    main()
