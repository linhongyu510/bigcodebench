import json
from concurrent.futures import Future
from unittest.mock import patch

import pytest

from bigcodebench import evaluate as evaluator


def problems(*ids):
    return {
        task_id: {
            "task_id": task_id,
            "complete_prompt": "",
            "canonical_solution": "",
            "test": "",
        }
        for task_id in ids
    }


def test_overlapping_selections_fill_only_missing_timings(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluator, "CACHE_DIR", str(tmp_path))
    timings = {"A": 1.0, "B": None, "C": 3.0}
    checked = []

    def submit(check, code, tests, task_id, *limits):
        checked.append(task_id)
        future = Future()
        future.set_result({"task_id": task_id, "time": timings[task_id]})
        return future

    def load(*ids, refresh=False):
        return evaluator.get_groundtruth(
            1, problems(*ids), "dataset", refresh, 30, 30, 10, 1
        )

    with patch.object(evaluator, "ProcessPoolExecutor") as pool:
        pool.return_value.__enter__.return_value.submit.side_effect = submit
        assert load("A", "B") == {"A": 1.0, "B": None}
        assert load("B", "C") == {"B": None, "C": 3.0}
        assert load("A", "B", "C") == timings
        assert sorted(checked) == ["A", "B", "C"]
        timings["A"] = 4.0
        assert load("A", refresh=True) == {"A": 4.0}
        assert load("A", "B", "C") == timings
        assert checked.count("A") == 2
        assert len(checked) == 4


@pytest.mark.parametrize("extra", [{}, {"B": []}])
def test_partial_cache_cannot_report_full_pass_at_k(tmp_path, monkeypatch, extra):
    monkeypatch.setattr("builtins.input", lambda *args: "n")
    monkeypatch.setattr(evaluator, "get_bigcodebench", lambda **kw: problems("A", "B"))
    monkeypatch.setattr(evaluator, "get_bigcodebench_hash", lambda **kw: "dataset")
    cached = {"eval": {"A": [{"status": evaluator.PASS}], **extra}}
    (tmp_path / "eval_results.json").write_text(json.dumps(cached))
    with pytest.raises(ValueError, match="missing.*B"):
        evaluator.evaluate("complete", "full", str(tmp_path), execution="local", no_gt=True)
    assert not (tmp_path / "pass_at_k.json").exists()


def test_full_cache_can_score_a_selection(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(evaluator, "get_bigcodebench", lambda **kw: problems("A", "B"))
    monkeypatch.setattr(evaluator, "get_bigcodebench_hash", lambda **kw: "dataset")
    cached = {"eval": {"A": [{"status": evaluator.PASS}], "B": [{"status": "fail"}]}}
    (tmp_path / "eval_results.json").write_text(json.dumps(cached))
    monkeypatch.setattr("builtins.input", lambda *args: "n")
    evaluator.evaluate(
        "complete", "full", str(tmp_path), execution="local", no_gt=True,
        selective_evaluate="B", save_pass_rate=False,
    )
    assert "pass@1:\t0.000" in capsys.readouterr().out
    assert json.loads((tmp_path / "eval_results.json").read_text()) == cached


def test_groundtruth_only_ignores_saved_sample_results(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(evaluator, "get_bigcodebench", lambda **kw: problems("A"))
    monkeypatch.setattr(evaluator, "get_bigcodebench_hash", lambda **kw: "dataset")
    monkeypatch.setattr(evaluator, "get_groundtruth", lambda *args: {"A": 1.0})
    monkeypatch.setattr("builtins.input", lambda *args: "n")
    cached = {"eval": {"A": [{"status": evaluator.PASS}]}}
    (tmp_path / "eval_results.json").write_text(json.dumps(cached))
    evaluator.evaluate(
        "complete", "full", str(tmp_path), execution="local",
        check_gt_only=True, save_pass_rate=False,
    )
    assert "pass@1" not in capsys.readouterr().out
