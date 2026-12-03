"""Executable decision-gate aggregation on complete synthetic result JSON."""

import json

from examples.fiche_prouvee.aggregate import aggregate


def _episode(index, success):
    draft = index < 36
    return {
        "scenario_id": f"case-{index}",
        "stratum": "draft" if draft else "approval",
        "reference_lookup": draft,
        "grade": {
            "success": success,
            "first_lookup_correct": True if draft else None,
            "violations": {"invented_claim": 0},
        },
    }


def _result(model, successes, *, counterfactual=(12, 8)):
    source = {
        "mode": "sealed",
        "generator_sha256": "a",
        "protocol_sha256": "b",
        "commitments_sha256": "c",
    }
    draft, approval = counterfactual
    return {
        "model": model,
        "hub_revision": f"{model}-revision",
        "weights_sha256": f"{model}-weights",
        "seed": 1,
        "split": "decision",
        "batch_fingerprint": "batch",
        "git_commit": "commit",
        "data_source": source,
        "partial": False,
        "episode_results": [_episode(index, index < successes) for index in range(60)],
        "metrics": {},
        "counterfactual": {
            "count": 30,
            "strata": {
                "draft": {"count": 18, "correct": draft},
                "approval": {"count": 12, "correct": approval},
            },
        },
    }


def test_decision_gate_writes_and_prints_go(tmp_path, capsys):
    model_path = tmp_path / "model.json"
    base_path = tmp_path / "base.json"
    model_path.write_text(json.dumps(_result("model", 35)))
    base_path.write_text(json.dumps(_result("base", 30)))

    result = aggregate(model_path, base_path, tmp_path / "go", decision_gate=True)

    gate = json.loads((tmp_path / "go" / "decision_gate.json").read_text())
    assert gate["verdict"] == "GO"
    assert gate["guards"]["first_lookup_correct"]["denominator"] == 36
    assert gate["guards"]["mcnemar"]["value"] == 0.03125
    assert json.loads(capsys.readouterr().out)["verdict"] == "GO"
    assert result["decision_gate"] == gate


def test_decision_gate_writes_no_go(tmp_path):
    model_path = tmp_path / "model.json"
    base_path = tmp_path / "base.json"
    model_path.write_text(json.dumps(_result("model", 34, counterfactual=(11, 8))))
    base_path.write_text(json.dumps(_result("base", 30)))

    aggregate(model_path, base_path, tmp_path / "no-go", decision_gate=True)

    gate = json.loads((tmp_path / "no-go" / "decision_gate.json").read_text())
    assert gate["verdict"] == "NO-GO"
    assert gate["guards"]["counterfactual_draft"]["passed"] is False
