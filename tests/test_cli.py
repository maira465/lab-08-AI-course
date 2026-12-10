import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def cli(*args):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True)


def evaluate(path):
    result = cli("evaluate", path)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_two_sessions_equal_one_bit_for_bit(tmp_path):
    one, ck = tmp_path / "one.json", tmp_path / "ck.json"
    assert cli("train", "--fee", 100, "--days", 900, "--seed", 5, "--out", one).returncode == 0
    assert cli("train", "--fee", 100, "--days", 300, "--seed", 5, "--out", ck).returncode == 0
    assert cli("train", "--fee", 100, "--days", 600, "--seed", 5, "--resume", ck,
               "--out", ck).returncode == 0
    a, b = evaluate(one), evaluate(ck)
    assert a["q_sha256"] == b["q_sha256"]
    assert b["days_trained"] == 900


def test_evaluate_output_and_determinism(tmp_path):
    f1, f2 = tmp_path / "a.json", tmp_path / "b.json"
    for f in (f1, f2):
        cli("train", "--fee", 0, "--days", 2000, "--seed", 1, "--out", f)
    r = evaluate(f1)
    assert r == evaluate(f2)
    assert len(r["policy"]) == 11
    assert r["regret"] == pytest.approx(r["optimum"] - r["score"])


def make_checkpoint(tmp_path):
    ck = tmp_path / "ck.json"
    assert cli("train", "--fee", 0, "--days", 50, "--seed", 1, "--out", ck).returncode == 0
    return ck


def assert_clean_failure(result, out=None):
    assert result.returncode != 0
    assert result.stderr.strip()
    assert "Traceback" not in result.stderr
    if out is not None:
        assert not out.exists()


def test_missing_checkpoint(tmp_path):
    out = tmp_path / "out.json"
    r = cli("train", "--fee", 0, "--days", 5, "--seed", 1, "--resume", tmp_path / "nope.json",
            "--out", out)
    assert_clean_failure(r, out)
    assert_clean_failure(cli("evaluate", tmp_path / "nope.json"))


def test_truncated_and_wrong_version(tmp_path):
    ck = make_checkpoint(tmp_path)
    text = ck.read_text()
    out = tmp_path / "out.json"

    cut = tmp_path / "cut.json"
    cut.write_text(text[: len(text) // 2])
    assert_clean_failure(cli("evaluate", cut))
    assert_clean_failure(cli("train", "--fee", 0, "--days", 5, "--seed", 1, "--resume", cut,
                             "--out", out), out)

    data = json.loads(text)
    data["format_version"] = 99
    old = tmp_path / "old.json"
    old.write_text(json.dumps(data))
    assert_clean_failure(cli("evaluate", old))


@pytest.mark.parametrize("extra", [
    ["--fee", 1], ["--seed", 2], ["--alpha", 0.3], ["--half-life", 10], ["--epsilon", 0.5],
])
def test_resume_mismatch(tmp_path, extra):
    ck = make_checkpoint(tmp_path)
    out = tmp_path / "out.json"
    args = {"--fee": 0, "--seed": 1, "--days": 5, "--resume": ck, "--out": out}
    args.update(dict(zip(extra[::2], extra[1::2])))
    flat = [x for kv in args.items() for x in kv]
    assert_clean_failure(cli("train", *flat), out)


@pytest.mark.parametrize("bad", [
    ["--fee", -1], ["--days", 0], ["--seed", -3], ["--alpha", 0], ["--alpha", 1.5],
    ["--half-life", 0], ["--epsilon", 2], ["--epsilon", "nan"], ["--fee", "abc"],
])
def test_bad_arguments(tmp_path, bad):
    out = tmp_path / "out.json"
    args = {"--fee": 0, "--days": 5, "--seed": 1, "--out": out}
    args.update(dict(zip(bad[::2], bad[1::2])))
    flat = [x for kv in args.items() for x in kv]
    assert_clean_failure(cli("train", *flat), out)


def test_missing_required_argument(tmp_path):
    assert_clean_failure(cli("train", "--fee", 0, "--days", 5, "--seed", 1))
    assert_clean_failure(cli("compare", "--fee", 0, "--days", 100, "--n-seeds", 1))


def test_half_life_inf_roundtrip(tmp_path):
    ck = tmp_path / "ck.json"
    assert cli("train", "--fee", 0, "--days", 50, "--seed", 1, "--half-life", "inf",
               "--out", ck).returncode == 0
    assert cli("train", "--fee", 0, "--days", 50, "--seed", 1, "--resume", ck,
               "--out", ck).returncode == 0


def test_compare_shape():
    r = cli("compare", "--fee", 0, "--days", 1000, "--n-seeds", 2)
    assert r.returncode == 0, r.stderr
    data = json.loads(r.stdout)
    assert [x["route"] for x in data["routes"]] == ["order-up-to sweep", "value iteration",
                                                   "Q-learning"]