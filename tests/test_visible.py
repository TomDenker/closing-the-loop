"""
Tests of what makes the agents' work visible (branch `visible`): run_analysis guards, file-version / png / card-picture routes, gallery,
events, the Communicator's number check and cards. Run:  python3 tests/test_visible.py   (a few seconds; tiny synthetic data, no model call)
"""
import json, os, sys, tempfile, threading, urllib.error, urllib.request
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import communicator, exam_guard, server, state_view
from frame import events, ledger
from researcher_tools import ResearcherTools, ToolInputError

ANALYSIS = '''import argparse, os
from frame import viz
parser = argparse.ArgumentParser()
parser.add_argument("--out-dir"); parser.add_argument("--data"); parser.add_argument("--groups")
args = parser.parse_args()
images, labels, _ = viz.load_research(args.data)
print("tiles", len(images))
viz.tile_grid(images[:8], labels[:8], os.path.join(args.out_dir, "tiles.png"), caption_text="first tiles")
'''


def setup(tmp):
    os.environ["AUTOML_EXAM_DIR"] = os.path.join(tmp, "EXAMFOLDER"); os.makedirs(os.environ["AUTOML_EXAM_DIR"])
    data = os.path.join(tmp, "research.npz")
    np.savez(data, train_images=np.random.randint(0, 255, (40, 28, 28, 3), np.uint8), train_labels=np.arange(40).reshape(-1, 1) % 9,
             val_images=np.random.randint(0, 255, (10, 28, 28, 3), np.uint8), val_labels=np.arange(10).reshape(-1, 1) % 9)
    search = os.path.join(tmp, "S"); os.makedirs(search)
    led = os.path.join(search, "budget.json"); ledger.create(led, 100, 5)
    tools = ResearcherTools(os.path.join(search, "work"), os.path.join(search, "runs"), data, led, os.path.join(search, "events.jsonl"), 5,
                            analyses_dir=os.path.join(search, "analyses"))
    return search, tools, data


def refused(fn, *a, **k):
    try:
        fn(*a, **k)
    except ToolInputError:
        return True
    return False


def get_status(url):
    try:
        return urllib.request.urlopen(url).status
    except urllib.error.HTTPError as error:
        return error.code


def test_write_file_keeps_versions_and_logs_events():
    with tempfile.TemporaryDirectory() as tmp:
        search, tools, _ = setup(tmp)
        tools.write_file("a.py", "x = 1\ny = 2\n")
        tools.write_file("a.py", "x = 1\ny = 3\nz = 4\n")
        found = state_view.read_file_version(search, "a.py")
        assert found["version"] == 2 and found["versions"] == [1, 2] and "+y = 3" in found["diff"] and "-y = 2" in found["diff"]
        written = [e["payload"] for e in events.read_events(tools.events_path) if e["kind"] == "file_written"]
        assert [w["version"] for w in written] == [1, 2] and written[1]["added"] == 2 and written[1]["removed"] == 1
        assert [e["payload"]["tool"] for e in events.read_events(tools.events_path) if e["kind"] == "tool_call"] == ["write_file"] * 2


def test_file_version_reader_serves_nothing_outside_versions():
    with tempfile.TemporaryDirectory() as tmp:
        search, tools, _ = setup(tmp)
        tools.write_file("a.py", "x = 1\n")
        open(os.path.join(search, "secret.py.1"), "w").write("secret")
        for name, v in [("../secret.py", "1"), ("a.py/../../secret.py", "1"), ("/etc/passwd", "1"), ("a.py", "9"), ("nope.py", "1"), ("a.txt", "1")]:
            assert state_view.read_file_version(search, name, v) is None, (name, v)


def test_run_analysis_runs_saves_figures_and_hands_back_a_downscaled_picture():
    with tempfile.TemporaryDirectory() as tmp:
        search, tools, _ = setup(tmp)
        tools.write_file("look.py", ANALYSIS)
        out = tools.run_analysis("look.py", "first_look", "does the script run", show=["tiles.png"])
        assert isinstance(out, list) and "tiles 50" in out[0]["text"]
        assert out[1]["type"] == "image" and out[1]["source"]["media_type"] == "image/jpeg" and len(out[1]["source"]["data"]) > 100
        assert isinstance(tools.run_analysis("look.py", "again", "second time"), str)
        kinds = [e["kind"] for e in events.read_events(tools.events_path)]
        assert kinds.count("analysis") == 2 and kinds.count("looked_at") == 1
        gallery = state_view.read_state(search)["gallery"]
        assert len(gallery) == 2 and sum(g["seen"] for g in gallery) == 1 and all(g["caption"] for g in gallery)


def test_run_analysis_refuses_exam_paths_bad_names_and_too_many_pictures():
    with tempfile.TemporaryDirectory() as tmp:
        search, tools, _ = setup(tmp)
        exam = os.environ["AUTOML_EXAM_DIR"]
        tools.write_file("look.py", ANALYSIS)
        assert refused(tools.write_file, "bad.py", "np.load(p)['" + exam_guard.EXAM_ARRAY_NAMES[0] + "']")
        exam_tools = ResearcherTools(tools.work_dir, tools.runs_dir, os.path.join(exam, "x.npz"), tools.ledger_path, tools.events_path, 5, analyses_dir=tools.analyses_dir)
        assert refused(exam_tools.run_analysis, "look.py", "x", "c")
        for args in [("../look.py", "n", "c"), ("look.py", "Bad Name", "c"), ("look.py", "n", ""), ("look.py", "n", "c", ["a.png", "b.png", "c.png"]),
                     ("look.py", "n", "c", ["../x.png"]), ("look.py", "n", "c", ["x.txt"]), ("missing.py", "n", "c")]:
            assert refused(tools.run_analysis, *args), args


def test_run_analysis_stops_overrunning_scripts_and_reports_failures():
    import researcher_tools
    with tempfile.TemporaryDirectory() as tmp:
        search, tools, _ = setup(tmp)
        old, researcher_tools.ANALYSIS_TIME_LIMIT = researcher_tools.ANALYSIS_TIME_LIMIT, 2
        try:
            tools.write_file("slow.py", "import time\nprint('start', flush=True)\ntime.sleep(30)\n")
            text = tools.run_analysis("slow.py", "slow", "overrun")
            assert "stopped after 2 s" in text and "start" in text
            tools.write_file("crash.py", "raise SystemExit('boom')\n")
            assert "failed" in tools.run_analysis("crash.py", "crash", "crash")
        finally:
            researcher_tools.ANALYSIS_TIME_LIMIT = old


def test_routes_serve_only_the_allowed_pictures_and_files():
    with tempfile.TemporaryDirectory() as tmp:
        search, tools, _ = setup(tmp)
        png = b"\x89PNG\r\n\x1a\n" + b"0" * 20
        for rel in ["analyses/a001_x/p.png", "runs/run_001/plots/c.png", "runs/run_001/other.png", "work/p.png", "analyses/a001_x/notes.txt", "communicator/c1.png", "communicator/c2.svg"]:
            os.makedirs(os.path.dirname(os.path.join(search, rel)), exist_ok=True); open(os.path.join(search, rel), "wb").write(png)
        open(os.path.join(tmp, "outside.png"), "wb").write(png)
        os.symlink(os.path.join(tmp, "outside.png"), os.path.join(search, "analyses", "a001_x", "link.png"))
        os.symlink(os.path.join(tmp, "outside.png"), os.path.join(search, "communicator", "link.png"))
        tools.write_file("a.py", "x = 1\n")
        httpd = server.serve(search); threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            assert urllib.request.urlopen(base + "/api/png?path=analyses/a001_x/p.png").read() == png
            assert get_status(base + "/api/png?path=runs/run_001/plots/c.png") == 200 and get_status(base + "/api/cpic?name=c1.png") == 200
            assert urllib.request.urlopen(base + "/api/cpic?name=c2.svg").headers["Content-Type"].startswith("image/svg+xml")
            for bad in ["/api/png?path=" + p for p in ["runs/run_001/other.png", "work/p.png", "analyses/a001_x/notes.txt", "analyses/a001_x/link.png", "../outside.png",
                                                       "analyses/a001_x/../../outside.png", "%2e%2e/outside.png", "/etc/passwd", "events.jsonl", "communicator/c1.png", ""]] + \
                      ["/api/cpic?name=" + n for n in ["link.png", "../outside.png", "..%2Foutside.png", "events.jsonl", "c1.txt", ""]] + \
                      ["/api/file?name=../budget.json", "/api/file?name=a.py&v=zz", "/api/file?name=zzz.py"]:
                assert get_status(base + bad) == 404, bad
            assert json.load(urllib.request.urlopen(base + "/api/file?name=a.py"))["text"] == "x = 1\n"
        finally:
            httpd.shutdown()


def test_start_run_repeat_and_handover_self_check():
    with tempfile.TemporaryDirectory() as tmp:
        search, tools, _ = setup(tmp)
        script = ('import argparse, json, os\np = argparse.ArgumentParser(); p.add_argument("--run-dir"); p.add_argument("--data"); p.add_argument("--seed", type=int, default=0)\n'
                  'a = p.parse_args(); os.makedirs(a.run_dir, exist_ok=True)\n'
                  'json.dump({"status": "finished", "best_val_acc": .9, "final_val_acc": .9, "imit_acc": .7 + .05 * a.seed, "n_params": 1}, open(os.path.join(a.run_dir, "result.json"), "w"))\n'
                  'json.dump({}, open(os.path.join(a.run_dir, "config.json"), "w"))\n'
                  'open(os.path.join(a.run_dir, "metrics.jsonl"), "w").write(json.dumps({"epoch": 1, "val_acc": .9, "imit_acc": .7}) + "\\n")\n')
        tools.write_file("t.py", script)
        result = tools.start_run("t.py", "h", "c", round_number=1, repeat=True)
        assert result["run"] == "run_001" and result["repeat_result"]["run"] == "run_002"
        message = json.loads(tools.message_for_model(result))
        assert message["spread_between_the_two_seeds"]["imit_acc_points"] == 5.0
        assert message["handover_check"]["ok"] is False and "HANDOVER_BROKEN" in message          # this toy script writes no handover folder


def test_communicator_number_check_and_word_limits():
    digest = "Run run_001. Ordinary validation 91.2 %, held-out staining group 74.0 %, gap 17.2 points."
    assert communicator.numbers_are_from_digest("Validation 91.2 and held-out 74.0, a gap of 17.2.", digest)
    assert communicator.numbers_are_from_digest("Validation was about 91 percent.", digest)          # a rounded digest number is still that number
    assert not communicator.numbers_are_from_digest("Validation was about 92 percent.", digest)
    assert communicator.numbers_are_from_digest("Run 5 gets 90 seconds.", "Run: run_005. Time limit: 90.0 s.")
    assert not communicator.numbers_are_from_digest("It improved by 3.4 points.", digest)
    assert communicator.words("a b c d e", 3) == "a b c..." and communicator.words("a b", 3) == "a b"


def test_communicator_makes_cards_with_pictures_from_files_and_never_touches_events():
    with tempfile.TemporaryDirectory() as tmp:
        search, tools, data = setup(tmp)
        os.makedirs(os.path.join(search, "runs", "run_001"))
        json.dump({"status": "finished", "final_val_acc": .9, "best_val_acc": .91, "imit_acc": .7, "epochs": 2, "seconds": 5, "what_changed": "baseline"},
                  open(os.path.join(search, "runs", "run_001", "result.json"), "w"))
        open(os.path.join(search, "runs", "run_001", "metrics.jsonl"), "w").write(
            json.dumps({"epoch": 1, "val_acc": .8, "imit_acc": .6}) + "\n" + json.dumps({"epoch": 2, "val_acc": .9, "imit_acc": .7}) + "\n")
        json.dump({"matrix": (np.eye(9, dtype=int) * 5 + 1).tolist()}, open(os.path.join(search, "runs", "run_001", "confusion.json"), "w"))
        events.log_event(tools.events_path, "runner", "run_started", {"run": "run_001", "time_limit_s": 90, "hypothesis": "baseline"})
        events.log_event(tools.events_path, "runner", "run_finished", {"run": "run_001", "status": "finished", "seconds": 5})
        before = open(tools.events_path).read()
        comm = communicator.Communicator(search, data, brain="scripted")
        comm.tick()
        assert open(tools.events_path).read() == before                          # it only reads events.jsonl
        cards = state_view.read_cards(search)
        assert [c["trigger"] for c in cards] == ["run_started", "run_finished"] and all(c["pic_url"] for c in cards)
        assert cards[0]["pic"]["live"] == "run_001" and open(os.path.join(search, "communicator", "live_run_001.svg")).read().startswith("<svg")
        assert cards[1]["illustration"] == "confusion_heatmap" and all(len(c["headline"].split()) <= 12 and len(c["text"].split()) <= 35 for c in cards)
        try:
            communicator.Communicator(search, os.path.join(os.environ["AUTOML_EXAM_DIR"], "x.npz"))
            raise AssertionError("exam data accepted")
        except ValueError:
            pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
