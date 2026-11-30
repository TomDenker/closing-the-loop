"""
Tests of the loop, the Researcher's tool guards, the exam-folder guard and the server. Run:  python3 tests/test_loop.py
(a few seconds; no training, no model call, no real exam file - a fake exam folder in a temp directory is used).
"""
import json, os, sys, tempfile, threading, urllib.error, urllib.request
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import exam_guard, orchestrator, runner, server
from brains import DrySupervisor
from frame import events, ledger
from researcher_tools import ResearcherTools, ToolInputError


def with_fake_exam_dir(tmp):
    exam = os.path.join(tmp, "EXAMFOLDER"); os.makedirs(exam)
    os.environ["AUTOML_EXAM_DIR"] = exam
    return exam


def refused(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ToolInputError:
        return True
    return False


# --- stop rules ---------------------------------------------------------------
def test_stop_rules():
    stop = lambda **k: orchestrator.should_stop(**{"rounds_done": 2, "max_rounds": 5, "best_per_round": [0.6, 0.7], "patience": 3,
                                                   "min_gain": 0.003, "seconds_left": 100, "usd_left": 5, **k})
    assert stop()[0] is False
    assert stop(seconds_left=5)[0] and "budget" in stop(seconds_left=5)[1]
    assert stop(usd_left=0)[0] and "dollars" in stop(usd_left=0)[1]
    assert stop(rounds_done=5)[0] and "round limit" in stop(rounds_done=5)[1]
    assert stop(stop_requested=True)[0]
    assert stop(best_per_round=[0.7, 0.7, 0.7, 0.7001])[0]                 # best has not moved for 3 rounds
    assert not stop(best_per_round=[0.6, 0.7, 0.7, 0.7001])[0]             # the gain of round 2 is still inside the window
    assert not stop(best_per_round=[0.7, 0.7, 0.7, 0.72])[0]               # a late gain keeps going
    assert not stop(best_per_round=[0.7, 0.7, 0.7])[0]                      # not enough rounds yet to judge


# --- hints reach the Supervisor ---------------------------------------------------
def test_hint_reaches_supervisor_and_changes_the_plan():
    base = {"hints": [], "done_experiments": ["baseline"], "round": 2}
    assert DrySupervisor().plan(base)["experiment"] == "colour_jitter"
    plan = DrySupervisor().plan({**base, "hints": ["smaller model"]})
    assert plan["experiment"] == "smaller" and plan["hints_used"] == ["smaller model"]
    plan = DrySupervisor().plan({**base, "hints": ["focus on staining"]})
    assert plan["experiment"] == "colour_jitter" and plan["hints_used"]
    plan = DrySupervisor().plan({**base, "hints": ["stop and test"]})
    assert plan["stop"] is True


def test_orchestrator_reads_each_hint_once():
    with tempfile.TemporaryDirectory() as tmp:
        with_fake_exam_dir(tmp)
        orch = orchestrator.Orchestrator(os.path.join(tmp, "S"), os.path.join(tmp, "research.npz"), os.path.join(tmp, "standin_exam.npz"))
        assert orch.new_hints() == []
        events.log_event(orch.events_path, "human", "hint", {"text": "smaller model"})
        assert orch.new_hints() == ["smaller model"]
        assert orch.new_hints() == []                                         # not read twice
        events.log_event(orch.events_path, "human", "hint", {"text": "stop and test"})
        assert orch.new_hints() == ["stop and test"]


def test_real_exam_needs_explicit_flag():
    with tempfile.TemporaryDirectory() as tmp:
        exam = with_fake_exam_dir(tmp)
        for kwargs in ({}, {"real_exam": False}):
            try:
                orchestrator.Orchestrator(os.path.join(tmp, "S"), os.path.join(tmp, "r.npz"), os.path.join(exam, "pathmnist_test.npz"), **kwargs)
            except ValueError:
                continue
            raise AssertionError("real exam path accepted without --real-exam")
        try:
            orchestrator.Orchestrator(os.path.join(tmp, "S"), os.path.join(exam, "x.npz"), os.path.join(tmp, "e.npz"))
        except ValueError:
            return
        raise AssertionError("exam folder accepted as research data")


def write_valid_run(folder, val, imit, **result_overrides):
    """A run folder that keeps the run contract (see run_contract.py)."""
    os.makedirs(folder, exist_ok=True)
    json.dump({}, open(os.path.join(folder, "config.json"), "w")) if not os.path.exists(os.path.join(folder, "config.json")) else None
    json.dump({"epoch": 1, "seconds": 3.0, "train_loss": 0.5, "val_acc": val, "imit_acc": imit}, open(os.path.join(folder, "metrics.jsonl"), "w"))
    open(os.path.join(folder, "metrics.jsonl"), "a").write("\n")
    json.dump({"status": "finished", "best_val_acc": val, "final_val_acc": val, "imit_acc": imit, "n_params": 1000, "seconds": 3.0, **result_overrides},
              open(os.path.join(folder, "result.json"), "w"))


def test_best_run_ignores_runs_on_another_held_out_group():
    import state_view
    with tempfile.TemporaryDirectory() as tmp:
        for name, holdout, imit in [("run_001", [0], 0.70), ("run_002", [0], 0.72), ("run_003", [1], 0.90)]:
            os.makedirs(os.path.join(tmp, name))
            json.dump({"holdout_rank": holdout}, open(os.path.join(tmp, name, "config.json"), "w"))
            write_valid_run(os.path.join(tmp, name), val=0.9, imit=imit)
        rows = state_view.load_runs(tmp)
        assert [r["comparable"] for r in rows] == [True, True, False]
        assert state_view.best_run(rows)["run"] == "run_002"


def test_handover_is_chosen_by_held_out_group_accuracy_and_needs_valid_numbers():
    import state_view
    with tempfile.TemporaryDirectory() as tmp:
        write_valid_run(os.path.join(tmp, "run_001"), val=0.72, imit=0.60)        # worse validation, better held-out group
        write_valid_run(os.path.join(tmp, "run_002"), val=0.78, imit=0.50)        # the first real run handed this one over (wrong)
        os.makedirs(os.path.join(tmp, "run_003"))                                  # numbers in the wrong place, like the first real run
        json.dump({}, open(os.path.join(tmp, "run_003", "config.json"), "w"))
        json.dump({"status": "finished", "best_val_acc": None, "final_val_acc": None, "n_params": {"val_acc": 0.99, "imit_acc": 0.99}},
                  open(os.path.join(tmp, "run_003", "result.json"), "w"))
        rows = state_view.load_runs(tmp)
        by = {r["run"]: r for r in rows}
        assert by["run_003"]["status"] == "invalid" and by["run_003"]["score"] is None and by["run_003"]["contract_problems"]
        best, note = state_view.choose_handover(rows)
        assert best["run"] == "run_001", best
        assert "run_001" in note and "run_002" in note and "although its ordinary validation is higher" in note and "run_003" in note and "cannot be chosen" in note
        # a run with no valid numbers alone can never be handed over, and ordinary validation is never a fallback
        only = os.path.join(tmp, "only"); os.makedirs(os.path.join(only, "run_001"))
        json.dump({"status": "finished", "final_val_acc": 0.99, "best_val_acc": 0.99}, open(os.path.join(only, "run_001", "result.json"), "w"))
        assert state_view.choose_handover(state_view.load_runs(only))[0] is None


def test_run_contract_names_the_exact_missing_fields():
    import run_contract
    with tempfile.TemporaryDirectory() as tmp:
        write_valid_run(os.path.join(tmp, "ok"), val=0.7, imit=0.6)
        assert run_contract.check_run(os.path.join(tmp, "ok")) == []
        write_valid_run(os.path.join(tmp, "bad"), val=0.7, imit=0.6)
        result = json.load(open(os.path.join(tmp, "bad", "result.json")))
        del result["imit_acc"]; result["n_params"] = {"x": 1}
        json.dump(result, open(os.path.join(tmp, "bad", "result.json"), "w"))
        text = " | ".join(run_contract.check_run(os.path.join(tmp, "bad")))
        assert "imit_acc" in text and "n_params" in text


def test_start_run_reports_contract_problems_time_facts_and_allows_one_retry_per_round():
    with tempfile.TemporaryDirectory() as tmp:
        with_fake_exam_dir(tmp)
        tools = make_tools(tmp)
        tools.write_file("bad.py", "import json,os,sys\nd=sys.argv[sys.argv.index('--run-dir')+1]\nos.makedirs(d,exist_ok=True)\n"
                                   "json.dump({'status':'finished','final_val_acc':0.5},open(d+'/result.json','w'))\n")
        first = tools.start_run("bad.py", "h", "c")
        assert first["contract_problems"] and first["time_report"]["per_run_limit_seconds"] == 5
        message = json.loads(tools.message_for_model(first))
        assert "one retry" in message["CONTRACT_FAILED"] and "imit_acc" in message["CONTRACT_FAILED"] and "time_note" in message
        second = json.loads(tools.message_for_model(tools.start_run("bad.py", "h", "c")))
        assert "retry of this round is used up" in second["CONTRACT_FAILED"]
        tools.new_round()
        assert "one retry" in json.loads(tools.message_for_model(tools.start_run("bad.py", "h", "c")))["CONTRACT_FAILED"]


# --- Researcher tool validation ----------------------------------------------------
def make_tools(tmp):
    work, runs, led = os.path.join(tmp, "work"), os.path.join(tmp, "runs"), os.path.join(tmp, "budget.json")
    ledger.create(led, 100, 5)
    return ResearcherTools(work, runs, os.path.join(tmp, "research.npz"), led, os.path.join(tmp, "events.jsonl"), 5)


def test_tools_refuse_paths_outside_work_folder_and_into_exam_folder():
    with tempfile.TemporaryDirectory() as tmp:
        exam = with_fake_exam_dir(tmp)
        tools = make_tools(tmp)
        for bad in ["../evil.py", "/etc/passwd.py", "sub/x.py", "x.txt", "x.py/..", "", ".hidden.py", "a b.py", exam + "/x.py", None, 7]:
            assert refused(tools.write_file, bad, "print(1)"), bad
        assert tools.write_file("good_1.py", "print(1)").startswith("wrote")
        assert [f for f in os.listdir(tools.work_dir) if f.endswith(".py")] == ["good_1.py"]
        assert refused(tools.write_file, "x.py", "p = " + repr(exam))                            # names the exam folder
        assert refused(tools.write_file, "x.py", "np.load(p)['" + exam_guard.EXAM_ARRAY_NAMES[0] + "']")   # names the exam arrays
        assert refused(tools.write_file, "x.py", "a" * 70_000)
        assert refused(tools.start_run, "missing.py", "h", "c")
        assert refused(tools.start_run, "../good_1.py", "h", "c")
        assert refused(tools.start_run, "good_1.py", "", "c")
        assert refused(tools.read_metrics, "../runs")
        assert refused(tools.read_metrics, "run_999")


def test_tools_limit_runs_per_round_and_name_runs():
    with tempfile.TemporaryDirectory() as tmp:
        with_fake_exam_dir(tmp)
        tools = make_tools(tmp)
        tools.write_file("quick.py", "import json,os,sys\nd=sys.argv[sys.argv.index('--run-dir')+1]\nos.makedirs(d,exist_ok=True)\n"
                                     "json.dump({'status':'finished','final_val_acc':0.5},open(d+'/result.json','w'))\n")
        names = [tools.start_run("quick.py", "h", "c")["run"] for _ in range(3)]
        assert names == ["run_001", "run_002", "run_003"]
        assert refused(tools.start_run, "quick.py", "h", "c")                    # 4th run in the same round
        tools.new_round()
        assert tools.start_run("quick.py", "h", "c")["run"] == "run_004"
        kinds = [e["kind"] for e in events.read_events(tools.events_path)]
        assert kinds.count("hypothesis") == 4


# --- exam-folder guard in the runner ---------------------------------------------------
def test_runner_refuses_exam_folder_scripts_arguments_and_mentions():
    with tempfile.TemporaryDirectory() as tmp:
        exam = with_fake_exam_dir(tmp)
        led = os.path.join(tmp, "budget.json"); ledger.create(led, 100, 5)
        ok = os.path.join(tmp, "ok.py"); open(ok, "w").write("pass\n")
        hidden = os.path.join(exam, "inside.py"); open(hidden, "w").write("pass\n")
        mention = os.path.join(tmp, "peek.py"); open(mention, "w").write(f"open({exam!r})\n")
        arrays = os.path.join(tmp, "arr.py"); open(arrays, "w").write(f"x = archive['{exam_guard.EXAM_ARRAY_NAMES[0]}']\n")
        link = os.path.join(tmp, "link_to_exam"); os.symlink(exam, link)
        research = os.path.join(tmp, "research.npz")
        cases = [(hidden, research, ()), (mention, research, ()), (arrays, research, ()), (ok, os.path.join(exam, "pathmnist_test.npz"), ()),
                 (ok, os.path.join(link, "x.npz"), ()), (ok, research, ("--extra", exam)), (ok, research, (os.path.join(link, "x"),))]
        for script, data, extra in cases:
            result = runner.run_script(script, os.path.join(tmp, "r"), data, led, 5, extra_args=extra)
            assert result["status"] == "refused", (script, data, extra)
        assert runner.run_script(ok, os.path.join(tmp, "r2"), research, led, 5)["status"] == "failed"      # allowed to start (then fails: no result.json)


# --- server ----------------------------------------------------------------------------
def test_server_refuses_non_local_binding():
    for host in ["0.0.0.0", "192.168.1.5", "", "::"]:
        try:
            server.check_local_bind(host)
        except ValueError:
            continue
        raise AssertionError(host)
        
    assert server.check_local_bind("127.0.0.1") == "127.0.0.1" and server.check_local_bind("localhost") == "127.0.0.1"
    with tempfile.TemporaryDirectory() as tmp:
        try:
            server.serve(tmp, host="0.0.0.0")
        except ValueError:
            return
        raise AssertionError("server bound to 0.0.0.0")


def test_server_hint_roundtrip_and_guards():
    with tempfile.TemporaryDirectory() as tmp:
        httpd = server.serve(tmp)
        port = httpd.server_address[1]
        assert httpd.server_address[0] == "127.0.0.1"
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            def post(body, host=None):
                request = urllib.request.Request(f"http://127.0.0.1:{port}/api/hint", data=body, method="POST", headers={"Content-Type": "application/json", **({"Host": host} if host else {})})
                try:
                    return urllib.request.urlopen(request).status
                except urllib.error.HTTPError as error:
                    return error.code
            assert post(json.dumps({"text": "smaller model"}).encode()) == 200
            logged = events.read_events(os.path.join(tmp, "events.jsonl"))
            assert logged[-1]["kind"] == "hint" and logged[-1]["role"] == "human" and logged[-1]["payload"]["text"] == "smaller model"
            import time; time.sleep(1.1)
            assert post(b"not json") == 400
            assert post(json.dumps({"text": "x" * 501}).encode()) == 400
            assert post(json.dumps({"text": "hi"}).encode(), host="evil.example.com") == 403         # DNS-rebinding guard
            page = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode()
            assert "http://" not in page.replace("http://www.w3.org", "") and "https://" not in page   # page loads nothing from outside
            state = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state").read())
            assert state["events"][0]["kind"] == "hint"
        finally:
            httpd.shutdown()


def test_server_and_dry_mode_do_not_touch_keys_or_sdk():
    src = open(os.path.join(HERE, "server.py")).read()
    assert "ANTHROPIC" not in src.replace("ANTHROPIC_API_KEY. " , "").split('"""', 2)[2]      # outside the docstring: no key handling
    assert "import anthropic" not in open(os.path.join(HERE, "brains.py")).read() and "import anthropic" not in open(os.path.join(HERE, "orchestrator.py")).read()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
