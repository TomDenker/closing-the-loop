"""
prepare_data.py - builds the data files of this project from the public PathMNIST download. Run it ONCE on a new machine.

Why: the data is not in git. The project never works on the original file, because that file also holds the
test tiles of the other hospital (the exam). This script splits the original into
  data/research/pathmnist_trainval.npz        training + validation tiles of hospital 1 (what the agents may read)
  <exam folder>/pathmnist_test.npz            the tiles of the other hospital (the exam; OUTSIDE the project folder)
and never shows, counts or summarises the exam tiles: they are copied from one file into the other, nothing else.

Steps:
 1. Take the original file (download it from Zenodo if it is not there yet) and check its sha-256 fingerprint.
 2. Write the research file (arrays train_images, train_labels, val_images, val_labels).
 3. Write the exam file into the exam folder, read-only. An exam file that already exists is never replaced.
 4. Say what to run next (make_standin.py builds the rehearsal data from the research file).

Run:  python3 prepare_data.py                      (downloads 206 MB, exam folder = ../automl-pathologist-EXAM)
      python3 prepare_data.py --source /path/to/pathmnist.npz --exam-dir /some/folder --no-exam
Teammates who only build and rehearse can use --no-exam: the rehearsals need the research file only.
"""
import argparse
import hashlib
import os
import stat
import sys
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE_URL = "https://zenodo.org/records/10519652/files/pathmnist.npz?download=1"
SOURCE_SHA256 = "81823f52dc622e69db2db4c72f8e8e617938dd6864d3c1f23d4e49724a28ea72"   # README "Data"

parser = argparse.ArgumentParser()
parser.add_argument("--source", default=os.path.join(HERE, "data", "download", "pathmnist.npz"),
                    help="the original pathmnist.npz; downloaded to this place if missing")
parser.add_argument("--exam-dir", default=os.path.join(os.path.dirname(HERE), "automl-pathologist-EXAM"),
                    help="folder for the exam file; must lie outside the project folder")
parser.add_argument("--no-exam", action="store_true", help="write the research file only")
args = parser.parse_args()

# ---- 1. the original file -------------------------------------------------------------------------------------
if not os.path.exists(args.source):
    os.makedirs(os.path.dirname(args.source), exist_ok=True)
    print(f"downloading {SOURCE_URL} (206 MB) ...")
    urllib.request.urlretrieve(SOURCE_URL, args.source + ".part")
    os.replace(args.source + ".part", args.source)

fingerprint = hashlib.sha256()
with open(args.source, "rb") as handle:
    for block in iter(lambda: handle.read(1 << 20), b""):
        fingerprint.update(block)
if fingerprint.hexdigest() != SOURCE_SHA256:
    sys.exit(f"STOP: {args.source} is not the expected file (sha-256 {fingerprint.hexdigest()}, expected {SOURCE_SHA256})")
print("original file: sha-256 matches")

original = np.load(args.source)     # lazy: an array is read from disk only when it is asked for

# ---- 2. the research file (hospital 1) ------------------------------------------------------------------------
research_path = os.path.join(HERE, "data", "research", "pathmnist_trainval.npz")
if os.path.exists(research_path):
    print(f"research file exists, left as it is: {research_path}")
else:
    os.makedirs(os.path.dirname(research_path), exist_ok=True)
    np.savez_compressed(research_path,
                        train_images=original["train_images"], train_labels=original["train_labels"],
                        val_images=original["val_images"], val_labels=original["val_labels"])
    print(f"research file written: {research_path} "
          f"({len(original['train_labels'])} training tiles, {len(original['val_labels'])} validation tiles)")

# ---- 3. the exam file (the other hospital), outside the project, never looked at ------------------------------
if args.no_exam:
    print("exam file: skipped (--no-exam)")
else:
    exam_dir = os.path.abspath(args.exam_dir)
    if os.path.commonpath([exam_dir, HERE]) == HERE:
        sys.exit("STOP: the exam folder must lie OUTSIDE the project folder (see FRAME.md)")
    exam_path = os.path.join(exam_dir, "pathmnist_test.npz")
    if os.path.exists(exam_path):
        print(f"exam file exists, left as it is: {exam_path}")
    else:
        os.makedirs(exam_dir, exist_ok=True)
        np.savez_compressed(exam_path, test_images=original["test_images"], test_labels=original["test_labels"])
        os.chmod(exam_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        print(f"exam file written, read-only: {exam_path}  (do not open it before the stage)")

# ---- 4. what comes next ---------------------------------------------------------------------------------------
print("next:  python3 make_standin.py     (builds the rehearsal data, about 1 minute)")
