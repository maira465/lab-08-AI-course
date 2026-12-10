import numpy as np
import pytest

import shoplearn.trainer as trainer_module
from lab08_core import ShopParams, greedy_policy, run_q_learning
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.trainer import GAMMA, CheckpointError, Trainer


def test_sessions_equal_one_run(tmp_path):
    once = Trainer(150, 3)
    once.run(1000)

    path = str(tmp_path / "ck.json")
    a = Trainer(150, 3); a.run(400); a.save(path)
    b = Trainer.load(path); b.run(350); b.save(path)
    c = Trainer.load(path); c.run(250)

    assert np.array_equal(once.q, c.q)
    assert np.array_equal(once.visits, c.visits)
    assert c.days_trained == 1000


@pytest.mark.parametrize("fee", [0, 200])
def test_matches_lab08_core_loop(fee):
    t = Trainer(fee, 0)
    t.run(5000)
    ref = run_q_learning(ShopParams(order_fixed_cost=fee), GAMMA, 5000, 0, epsilon_greedy, q_update)
    assert np.array_equal(greedy_policy(t.q, t.mask).probs, ref.policy.probs)


def test_resume_does_not_replay_old_days(tmp_path, monkeypatch):
    path = str(tmp_path / "ck.json")
    a = Trainer(0, 1); a.run(300); a.save(path)
    calls = []
    real = trainer_module.epsilon_greedy
    monkeypatch.setattr(trainer_module, "epsilon_greedy",
                        lambda *args: calls.append(1) or real(*args))
    Trainer.load(path).run(50)
    assert len(calls) == 50


def test_missing_file():
    with pytest.raises(CheckpointError):
        Trainer.load("/no/such/file.json")


def test_garbage_files(tmp_path):
    for text in ["", "{", "[]", "{}", '{"format_version": 1}']:
        p = tmp_path / "bad.json"
        p.write_text(text)
        with pytest.raises(CheckpointError):
            Trainer.load(str(p))