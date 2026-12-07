import math

import torch

from config import model_config, train_config
from train import Trainer, load_checkpoint_file


def make_trainer(tiny_data, tmp_path, name, **kw):
    tcfg = train_config("tiny", data_dir=tiny_data, out_dir=str(tmp_path / "runs"), run_name=name, **kw)
    return Trainer(tcfg, model_config("tiny"), device="cpu", quiet=True)


def test_resume_gives_identical_losses(tiny_data, tmp_path):
    a = make_trainer(tiny_data, tmp_path, "a")
    straight = [a.train_step()[0] for _ in range(6)]

    b = make_trainer(tiny_data, tmp_path, "b")
    first = [b.train_step()[0] for _ in range(3)]
    path = b.save_checkpoint(upload=False)
    del b

    c = make_trainer(tiny_data, tmp_path, "c")
    c.load_state_dict(load_checkpoint_file(path))
    assert c.step == 3
    second = [c.train_step()[0] for _ in range(3)]
    assert first + second == straight, (first + second, straight)


def test_full_loop_trains_and_finishes(tiny_data, tmp_path):
    t = make_trainer(tiny_data, tmp_path, "loop", val_every=10)
    v0 = t.evaluate()
    assert t._loop() == "done"
    assert t.step == t.total_steps == 50
    assert t.evaluate() < v0 - 1.0                 # it learned the +7 pattern in the synthetic data
    t.finish("done")
    assert (tmp_path / "runs" / "loop" / "log.csv").exists()


def test_budget_caps_a_fixed_token_target(tiny_data, tmp_path):
    # tiny preset has a fixed target of 50 steps, but at $1M/hour the budget affords ~nothing:
    # the budget must win and stop the run right after measuring the speed.
    t = make_trainer(tiny_data, tmp_path, "cap", price_per_hour=1e6, measure_start=1, measure_end=3,
                     min_tokens_per_sec=0, hard_stop_frac=1e12)   # isolate the cap from the hard stop
    assert t.total_steps == 50
    assert t._loop() == "done"
    assert t.step == 3 and t.total_steps == 3


def test_too_slow_stops_the_run(tiny_data, tmp_path):
    t = make_trainer(tiny_data, tmp_path, "slow", price_per_hour=2.69, measure_start=1, measure_end=3,
                     min_tokens_per_sec=1e12)
    assert t._loop() == "too_slow" and t.step == 3


def test_decay_now(tiny_data, tmp_path):
    t = make_trainer(tiny_data, tmp_path, "dn")
    for _ in range(5):
        t.train_step()
    t.decay_now(4)
    assert (t.decay_start, t.total_steps, t.decay_locked) == (5, 9, True)
    t.set_total_steps(100)                         # T can't change once decay has begun
    assert t.total_steps == 9
    assert t._loop() == "done" and t.step == 9
    for g in t.muon.param_groups:
        assert g["lr"] == g["base_lr"] * 1 / 4     # last step ran at 1/4 of the base LR


def test_watchdog_rolls_back_on_nan(tiny_data, tmp_path):
    t = make_trainer(tiny_data, tmp_path, "wd")
    t.take_snapshot()
    for _ in range(3):
        t.train_step()
    pos_before = t.train_loader.state_dict()["pos"]
    assert t._watchdog(float("nan")) == "rolled_back"
    assert t.step == 0                                     # model/optimizer back at the snapshot
    assert t.train_loader.state_dict()["pos"] == pos_before  # but data keeps moving forward
    assert t.rollbacks == 1
    for _ in range(3):
        t._watchdog(float("inf"))
    assert t._watchdog(float("nan")) == "stop"             # more than 3 rollbacks -> stop


def test_watchdog_spike_needs_three_in_a_row(tiny_data, tmp_path):
    t = make_trainer(tiny_data, tmp_path, "sp")
    t.take_snapshot()
    t.step = 10
    for _ in range(20):
        t._watchdog(5.0)
    assert t._watchdog(9.0) == "ok" and t._watchdog(9.0) == "ok"
    assert t._watchdog(5.0) == "ok"                        # streak broken
    assert t._watchdog(9.0) == "ok" and t._watchdog(9.0) == "ok"
    assert t._watchdog(9.0) == "rolled_back"
