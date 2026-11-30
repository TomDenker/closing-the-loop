"""
Quick checks that the guard rails hold. Run:  python3 tests/test_guardrails.py   (takes ~1 s, no training)
"""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import space, loop, dashboard


def source(name):
    return open(os.path.join(HERE, name)).read()


def test_test_split_only_in_final_test():
    for name in ["data.py", "train.py", "loop.py", "models.py", "space.py", "dashboard.py"]:
        text = source(name)
        assert "test_images" not in text and "test_labels" not in text, f"{name} touches the test split"
    assert "test_images" in source("final_test.py")


def test_loop_cannot_call_final_test():
    text = source("loop.py")
    assert "import final_test" not in text and "from final_test" not in text
    assert 'os.path.join(HERE, "final_test' not in text      # never builds a path to it to execute


def test_search_space_rejects_bad_configs():
    bad = [{"arch": "vit"}, {"lr": 5.0}, {"epochs": 0}, {"epochs": 2.5}, {"aug_flip": 1}, {"banana": 3}, {"batch_size": 100}]
    for cfg in bad:
        try:
            space.validate_config(cfg)
        except ValueError:
            continue
        raise AssertionError(f"accepted {cfg}")
    assert space.validate_config({"arch": "deeper_cnn", "lr": 0.01})["arch"] == "deeper_cnn"


def test_reply_parsing():
    good = 'Sure! {"config": {"arch": "tiny_cnn", "epochs": 7}, "reason": "More epochs. The curve was still rising."} thanks'
    cfg, reason = loop.parse_reply(good)
    assert cfg["epochs"] == 7 and reason.startswith("More")
    for bad in ["no json", '{"config": {"arch": "gpt"}, "reason": "x"}', '{"config": {}}', '{"reason": "x"}']:
        try:
            loop.parse_reply(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted reply {bad!r}")


def test_stop_rule():
    import argparse, time
    args = argparse.Namespace(max_rounds=10, budget_min=60)
    row = lambda a: {"val_acc": a}
    assert loop.stop_reason([row(.90), row(.95), row(.951), row(.952), row(.9519)], time.time(), args)       # 3 rounds < 0.2 pts
    assert not loop.stop_reason([row(.90), row(.95), row(.951), row(.96)], time.time(), args)               # a real gain resets
    assert loop.stop_reason([row(.9)], time.time() - 61 * 60, args)                                         # time budget
    assert loop.stop_reason([row(.1 * i) for i in range(1, 11)], time.time(), args)                         # max rounds


def test_dashboard_builds_empty():
    assert "Autonomous AutoML pathologist" in dashboard.build("/nonexistent")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
