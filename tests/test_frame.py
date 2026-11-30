"""
Guard tests of the frame. Run:  python3 tests/test_frame.py   (a few seconds; uses tiny synthetic data
and the research files only for their array NAMES - the real exam file is never opened here).
"""
import json, os, subprocess, sys, tempfile, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from frame import events, ledger
import examiner, runner

PREDICT_ALWAYS_CLASS_0 = "import numpy as np\ndef predict(images):\n    p = np.zeros((len(images), 9)); p[:, 0] = 1; return p\n"


def make_search(tmp, n=50):
    """A tiny fake exam (labels all 0), a handover folder with a predict.py, and a committed forecast."""
    exam = os.path.join(tmp, "exam_fake.npz")
    np.savez(exam, test_images=np.zeros((n, 28, 28, 3), np.uint8), test_labels=np.zeros((n, 1), np.int64))
    handover = os.path.join(tmp, "handover"); os.makedirs(handover)
    open(os.path.join(handover, "predict.py"), "w").write(PREDICT_ALWAYS_CLASS_0)
    search = os.path.join(tmp, "search")
    examiner.commit_forecast(search, 0.9, 0.8, 0.95)
    return search, handover, exam


def test_research_files_have_no_test_arrays():
    checked = 0
    for name in ["data/research/pathmnist_trainval.npz", "data/research_standin/pathmnist_trainval.npz"]:
        path = os.path.join(HERE, name)
        if os.path.exists(path):                      # .files lists array names without reading the arrays
            names = np.load(path).files
            assert not [n for n in names if n.startswith("test")], f"{name} holds {names}"
            checked += 1
    print("   (research files checked:", checked, ")")


def test_exam_runs_once_only():
    with tempfile.TemporaryDirectory() as tmp:
        search, handover, exam = make_search(tmp)
        first = examiner.run_exam(search, handover, exam)
        assert first["status"] == "scored" and first["accuracy"] == 1.0 and first["inside_forecast_range"] is False
        assert json.load(open(os.path.join(search, "EXAM_RESULT.json")))["forecast"]["expected_accuracy"] == 0.9
        try:
            examiner.run_exam(search, handover, exam)
        except RuntimeError as error:
            assert "REFUSED" in str(error)
        else:
            raise AssertionError("second exam was not refused")
        try:
            examiner.commit_forecast(search, 0.5, 0.4, 0.6)      # forecast cannot be changed after the exam
        except RuntimeError:
            pass
        else:
            raise AssertionError("forecast changed after the exam")


def test_exam_needs_forecast_and_crash_keeps_lock():
    with tempfile.TemporaryDirectory() as tmp:
        search, handover, exam = make_search(tmp)
        os.remove(os.path.join(search, "forecast.json"))
        try:
            examiner.run_exam(search, handover, exam)
        except RuntimeError:
            pass
        else:
            raise AssertionError("exam ran without forecast")
        examiner.commit_forecast(search, 0.9, 0.8, 0.95)
        open(os.path.join(handover, "predict.py"), "w").write("def predict(images):\n    raise ValueError('boom')\n")
        assert examiner.run_exam(search, handover, exam)["status"] == "failed"
        assert os.path.exists(os.path.join(search, "EXAM_LOCK"))      # crashed exam still counts as opened


def test_runner_kills_overrunning_script_and_marks_failed():
    with tempfile.TemporaryDirectory() as tmp:
        script = os.path.join(tmp, "slow.py")
        open(script, "w").write("import time\nprint('started', flush=True)\ntime.sleep(60)\n")
        budget = os.path.join(tmp, "budget.json"); ledger.create(budget, 100, 5)
        t0 = time.time()
        result = runner.run_script(script, os.path.join(tmp, "run1"), "data/research/x.npz", budget, 2,
                                   os.path.join(tmp, "events.jsonl"))
        assert time.time() - t0 < 10 and result["status"] == "failed" and "killed" in result["reason"]
        assert "started" in result["error_tail"]
        assert 1.5 < ledger.read(budget)["spent_seconds"] < 10
        kinds = [e["kind"] for e in events.read_events(os.path.join(tmp, "events.jsonl"))]
        assert kinds == ["run_started", "run_finished"]


def test_runner_reports_crash_tail_and_respects_empty_budget():
    with tempfile.TemporaryDirectory() as tmp:
        script = os.path.join(tmp, "crash.py")
        open(script, "w").write("raise ValueError('my own bug')\n")
        budget = os.path.join(tmp, "budget.json"); ledger.create(budget, 100, 5)
        result = runner.run_script(script, os.path.join(tmp, "run1"), "data/research/x.npz", budget, 10)
        assert result["status"] == "failed" and "my own bug" in result["error_tail"]
        ledger.create(budget, 100, 5); ledger.add_seconds(budget, 100)
        assert runner.run_script(script, os.path.join(tmp, "run2"), "data/research/x.npz", budget, 10)["status"] == "refused"


def test_research_code_cannot_reach_exam_through_the_runner():
    with tempfile.TemporaryDirectory() as tmp:
        budget = os.path.join(tmp, "budget.json"); ledger.create(budget, 100, 5)
        script = os.path.join(tmp, "any.py"); open(script, "w").write("pass\n")
        for forbidden in ["data/exam/pathmnist_test.npz", "data/exam_standin/pathmnist_test.npz", "data/research/pathmnist_test.npz"]:
            result = runner.run_script(script, os.path.join(tmp, "r"), os.path.join(HERE, forbidden), budget, 5)
            assert result["status"] == "refused", forbidden
        # keys and tokens do not reach the training process
        os.environ["ANTHROPIC_API_KEY"] = "sk-test"
        assert "ANTHROPIC_API_KEY" not in runner.clean_environment()
        # the research-side code never mentions the exam arrays
        for name in ["data.py", "baseline_train.py", "baseline_predict.py", "runner.py"]:
            assert "test_images" not in open(os.path.join(HERE, name)).read(), name


def test_event_format_rejects_unknown_kinds():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "e.jsonl")
        events.log_event(path, "researcher", "hypothesis", {"text": "stain augmentation helps"})
        for role, kind in [("wizard", "note"), ("researcher", "gossip")]:
            try:
                events.log_event(path, role, kind)
            except ValueError:
                continue
            raise AssertionError((role, kind))
        assert len(events.read_events(path)) == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
