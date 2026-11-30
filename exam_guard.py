"""
exam_guard.py - keeps research code away from the real exam file.

The real exam file lives OUTSIDE the project folder:  ~/Projekte/automl-pathologist-EXAM/pathmnist_test.npz
(folder can be changed with the environment variable AUTOML_EXAM_DIR). Everything that starts or hands
out training code asks this module first.

What it checks (plain steps):
 1. Is a path inside the exam folder, or named like exam data (folder "exam*", file with "test" in its name)?
 2. Does a training script mention the exam folder or the names of the exam arrays in its text?

HONEST LIMIT: these are location and text checks, NOT operating-system isolation. A script that builds the
path in a sneaky way (string pieces, base64) or a Researcher with an unrestricted shell could still reach the
file on a laptop. In the API loop the Researcher has no shell at all (see researcher_tools.py); on a cloud
session the exam file is simply not mounted into the research environment.
"""
import os

# the exam array names are built from pieces so that research-side source files never contain the literal words
EXAM_ARRAY_NAMES = ("test" + "_images", "test" + "_labels")


def exam_dir():
    default = os.path.join(os.path.expanduser("~"), "Projekte", "automl-pathologist-EXAM")
    return os.path.realpath(os.environ.get("AUTOML_EXAM_DIR", default))


def inside_exam_dir(path):
    """True if the path (after resolving links and '..') lies in the real exam folder."""
    real = os.path.realpath(path)
    root = exam_dir()
    return real == root or real.startswith(root + os.sep)


def points_at_exam(path):
    """True if a path looks like exam data: inside the exam folder, a folder named exam*, or a file with 'test' in its name."""
    if inside_exam_dir(path):
        return True
    parts = os.path.realpath(path).split(os.sep)
    return any(part.startswith("exam") for part in parts[:-1]) or "test" in parts[-1].lower() or parts[-1].startswith("exam")


def script_mentions_exam(script_path):
    """Returns the offending word if the script text names the exam folder or the exam arrays, else None."""
    try:
        text = open(script_path, errors="replace").read()
    except OSError:
        return None
    return script_mentions_exam_text(text)


def script_mentions_exam_text(text):
    root = exam_dir()
    for word in (root, os.path.basename(root), "AUTOML_EXAM_DIR", *EXAM_ARRAY_NAMES):
        if word and word in text:
            return word
    return None


def refusal_reason(script, run_dir, data, extra_args=()):
    """Return a reason string if this training job must not start, else None."""
    for label, path in (("script", script), ("run folder", run_dir), ("data path", data)):
        if points_at_exam(path):
            return f"{label} {path} looks like exam data"
    for argument in extra_args:
        if isinstance(argument, str) and (inside_exam_dir(argument) or points_at_exam(argument)):
            return f"argument {argument!r} points at exam data"
    word = script_mentions_exam(script)
    if word:
        return f"script mentions {word!r} (exam folder / exam arrays are off limits for research code)"
    return None
