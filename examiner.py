"""
examiner.py - the one-shot final exam, plus the forecast the agents commit to beforehand.

Two commands:

  python3 examiner.py forecast --search-dir S --expected 0.88 --low 0.82 --high 0.92
      Writes S/forecast.json. Must happen BEFORE the exam; cannot be changed once the exam has run.

  python3 examiner.py exam --search-dir S --handover H [--exam <exam npz>]
      Without --exam the STAND-IN exam (data/exam_standin/...) is used: that is the rehearsal default.
      The REAL exam file lives outside the project (~/Projekte/automl-pathologist-EXAM/pathmnist_test.npz) and is
      used only when its path is given explicitly on stage (and, in the orchestrator, with --real-exam).
      Loads H/predict.py (one function: predict(images) -> class probabilities, images = uint8 N x 28 x 28 x 3),
      scores it on the exam file, and writes S/EXAM_RESULT.json with the accuracy NEXT TO the forecast.

The exam can be run ONCE per search folder S: the lock file S/EXAM_LOCK is created before the exam file is
read, and a second call is refused (also after a crash). Rehearsals use the stand-in exam file
(data/exam_standin/...) and their own search folder; the real exam file is used only on stage.
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

from exam_guard import inside_exam_dir
from frame import events

EVENTS_NAME = "events.jsonl"
HERE = os.path.dirname(os.path.abspath(__file__))
STANDIN_EXAM = os.path.join(HERE, "data", "exam_standin", "pathmnist_test.npz")


def commit_forecast(search_dir, expected, low, high):
    if os.path.exists(os.path.join(search_dir, "EXAM_LOCK")):
        raise RuntimeError("the exam has already been opened; a forecast can no longer be committed")
    if not (0 <= low <= expected <= high <= 1):
        raise ValueError("need 0 <= low <= expected <= high <= 1")
    os.makedirs(search_dir, exist_ok=True)
    forecast = {"expected_accuracy": expected, "low": low, "high": high,
                "committed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    json.dump(forecast, open(os.path.join(search_dir, "forecast.json"), "w"), indent=2)
    events.log_event(os.path.join(search_dir, EVENTS_NAME), "supervisor", "forecast", forecast)
    return forecast


def load_predict(handover_dir):
    path = os.path.join(handover_dir, "predict.py")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: the handover folder needs predict.py")
    spec = importlib.util.spec_from_file_location("handover_predict", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, handover_dir)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(handover_dir)
    return module.predict


def run_exam(search_dir, handover_dir, exam_path, batch_size=1000):
    forecast_path = os.path.join(search_dir, "forecast.json")
    if not os.path.exists(forecast_path):
        raise RuntimeError("no forecast.json: commit the forecast first (examiner.py forecast ...)")
    lock_path = os.path.join(search_dir, "EXAM_LOCK")
    try:
        # O_EXCL = fails if the file exists: this is the one-shot switch, set BEFORE the exam is read
        descriptor = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        raise RuntimeError("EXAM REFUSED: the exam was already opened for this search (EXAM_LOCK exists)")
    os.write(descriptor, json.dumps({"opened_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                     "exam_file": os.path.basename(exam_path)}).encode())
    os.close(descriptor)

    forecast = json.load(open(forecast_path))
    result = {"exam_file": os.path.basename(exam_path), "forecast": forecast,
              "real_exam": inside_exam_dir(exam_path)}       # False = rehearsal on the stand-in exam
    try:
        predict = load_predict(handover_dir)
        archive = np.load(exam_path)
        images, labels = archive["test_images"], archive["test_labels"].ravel()
        probabilities = np.concatenate([np.asarray(predict(images[i:i + batch_size]))
                                        for i in range(0, len(images), batch_size)])
        if probabilities.shape[0] != len(labels):
            raise ValueError(f"predict returned {probabilities.shape[0]} rows for {len(labels)} images")
        accuracy = float((probabilities.argmax(1) == labels).mean())
        result.update({"status": "scored", "n_images": int(len(labels)), "accuracy": round(accuracy, 4),
                       "forecast_expected": forecast["expected_accuracy"],
                       "forecast_error": round(accuracy - forecast["expected_accuracy"], 4),
                       "inside_forecast_range": bool(forecast["low"] <= accuracy <= forecast["high"])})
    except Exception as error:                       # the lock stays: a crashed exam is still an opened exam
        result.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
    json.dump(result, open(os.path.join(search_dir, "EXAM_RESULT.json"), "w"), indent=2)
    events.log_event(os.path.join(search_dir, EVENTS_NAME), "examiner", "exam", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("forecast")
    f.add_argument("--search-dir", required=True)
    f.add_argument("--expected", type=float, required=True)
    f.add_argument("--low", type=float, required=True)
    f.add_argument("--high", type=float, required=True)
    e = sub.add_parser("exam")
    e.add_argument("--search-dir", required=True)
    e.add_argument("--handover", required=True)
    e.add_argument("--exam", default=STANDIN_EXAM, help="exam .npz; default = stand-in exam, the real file only on stage")
    args = parser.parse_args()
    try:
        if args.command == "forecast":
            print(json.dumps(commit_forecast(args.search_dir, args.expected, args.low, args.high)))
        else:
            print(json.dumps(run_exam(args.search_dir, args.handover, args.exam), indent=2))
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        print(error)
        sys.exit(2)
