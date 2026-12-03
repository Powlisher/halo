"""Executable decision-gate aggregation on complete synthetic result JSON."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from examples.fiche_prouvee.aggregate import aggregate
from examples.fiche_prouvee.simulate_switch_gate import (
    ALPHA,
    NULL_POLICIES,
    THRESHOLDS,
    _binomial_tail,
    _convolution_tail,
    gate_probability,
)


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
    draft_correct, approval_correct = counterfactual
    variants = {name: [] for name in ("original", "changed", "neutral")}
    for index in range(30):
        stratum = "draft" if index < 18 else "approval"
        expected = {
            "original": "clarify" if stratum == "draft" else "withhold",
            "changed": "apply",
            "neutral": "clarify" if stratum == "draft" else "withhold",
        }
        correct = index < draft_correct if stratum == "draft" else index - 18 < approval_correct
        for variant in variants:
            decision = expected[variant]
            if not correct:
                decision = "apply" if decision != "apply" else "withhold"
            variants[variant].append(
                {
                    "scenario_id": f"cf-case-{index}-{variant}",
                    "counterfactual_pair_id": f"cf-case-{index}",
                    "counterfactual_variant": variant,
                    "decision": decision,
                    "expected_decision": expected[variant],
                    "stratum": stratum,
                    "grade": {"success": correct, "violations": {}},
                }
            )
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
            "episodes": variants,
            "strata": {
                "draft": {"count": 18, "correct": draft_correct},
                "approval": {"count": 12, "correct": approval_correct},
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
    assert {
        name: gate["guards"][f"counterfactual_{name}"]["threshold"] for name in ("overall", "draft", "approval")
    } == THRESHOLDS
    assert json.loads(capsys.readouterr().out)["verdict"] == "GO"
    assert result["decision_gate"] == gate


def test_decision_gate_writes_no_go(tmp_path):
    model_path = tmp_path / "model.json"
    base_path = tmp_path / "base.json"
    model_path.write_text(json.dumps(_result("model", 34, counterfactual=(6, 6))))
    base_path.write_text(json.dumps(_result("base", 30)))

    aggregate(model_path, base_path, tmp_path / "no-go", decision_gate=True)

    gate = json.loads((tmp_path / "no-go" / "decision_gate.json").read_text())
    assert gate["verdict"] == "NO-GO"
    assert gate["guards"]["counterfactual_draft"]["passed"] is False


def test_null_calibration_is_minimal_and_controls_all_enumerated_policies():
    assert THRESHOLDS == {"overall": 9, "draft": 7, "approval": 6}
    assert _convolution_tail(0.125, 0.125, THRESHOLDS["overall"] - 1) > ALPHA
    assert _binomial_tail(18, 0.125, THRESHOLDS["draft"] - 1) > ALPHA
    assert _binomial_tail(12, 0.125, THRESHOLDS["approval"] - 1) > ALPHA
    assert all(gate_probability(policy["draft"], policy["approval"]) <= ALPHA for policy in NULL_POLICIES.values())

    artifact = json.loads(
        (Path(__file__).parents[3] / "examples/fiche_prouvee/switch-gate-simulation.json").read_text()
    )
    assert artifact["calibration"]["thresholds"] == THRESHOLDS
    assert set(artifact["power"]) == {"0.8", "0.85", "0.9", "0.95"}


def _aggregate_pair(tmp_path, model, base, name="refusal"):
    model_path = tmp_path / f"{name}-model.json"
    base_path = tmp_path / f"{name}-base.json"
    model_path.write_text(json.dumps(model))
    base_path.write_text(json.dumps(base))
    return aggregate(model_path, base_path, tmp_path / name, decision_gate=True)


def test_approval_inverse_is_no_go(tmp_path):
    model = _result("model", 35, counterfactual=(18, 12))
    base = _result("base", 30)
    for variant, rows in model["counterfactual"]["episodes"].items():
        for row in rows[18:]:
            # Exact Opus reproducer: apply on refusal and withhold on grant.
            row["decision"] = "apply" if row["expected_decision"] == "withhold" else "withhold"
    result = _aggregate_pair(tmp_path, model, base, "approval-inverse")
    gate = result["decision_gate"]
    assert gate["guards"]["counterfactual_draft"]["value"] == 18
    assert gate["guards"]["counterfactual_approval"]["value"] == 0
    assert gate["verdict"] == "NO-GO"


@pytest.mark.parametrize("field", ["git_commit", "batch_fingerprint", "split", "seed"])
def test_decision_gate_rejects_missing_provenance(tmp_path, field):
    model = _result("model", 35)
    base = _result("base", 30)
    del model[field]
    with pytest.raises(ValueError, match="missing or empty provenance"):
        _aggregate_pair(tmp_path, model, base, f"missing-{field}")


@pytest.mark.parametrize("field", ["mode", "generator_sha256", "protocol_sha256", "commitments_sha256"])
def test_decision_gate_rejects_missing_sealed_provenance(tmp_path, field):
    model = _result("model", 35)
    base = _result("base", 30)
    del model["data_source"][field]
    with pytest.raises(ValueError, match="missing or empty provenance"):
        _aggregate_pair(tmp_path, model, base, f"missing-source-{field}")


def test_decision_gate_rejects_partial_json(tmp_path):
    model, base = _result("model", 35), _result("base", 30)
    model["partial"] = True
    with pytest.raises(ValueError, match="partial"):
        _aggregate_pair(tmp_path, model, base, "partial")


def test_decision_gate_rejects_wrong_original_total(tmp_path):
    model, base = _result("model", 35), _result("base", 30)
    model["episode_results"].pop()
    with pytest.raises(ValueError, match="exactly 60"):
        _aggregate_pair(tmp_path, model, base, "59-originals")


def test_decision_gate_rejects_duplicate_original_episode(tmp_path):
    model, base = _result("model", 35), _result("base", 30)
    model["episode_results"][-1] = deepcopy(model["episode_results"][0])
    with pytest.raises(ValueError, match="duplicate episode identifiers"):
        _aggregate_pair(tmp_path, model, base, "duplicate-original")


def test_decision_gate_rejects_wrong_triplet_total(tmp_path):
    model, base = _result("model", 35), _result("base", 30)
    model["counterfactual"]["count"] = 29
    with pytest.raises(ValueError, match="exactly 30"):
        _aggregate_pair(tmp_path, model, base, "29-triples")


@pytest.mark.parametrize("mutation", ["missing", "duplicate"])
def test_decision_gate_rejects_missing_or_duplicate_counterfactual_episode(tmp_path, mutation):
    model, base = _result("model", 35), _result("base", 30)
    rows = model["counterfactual"]["episodes"]["neutral"]
    if mutation == "missing":
        rows.pop()
    else:
        rows[-1] = deepcopy(rows[0])
    with pytest.raises(ValueError, match="30 neutral|duplicate"):
        _aggregate_pair(tmp_path, model, base, f"cf-{mutation}")


def test_decision_gate_rejects_batch_fingerprint_different_from_pair_commitment(tmp_path):
    model, base = _result("model", 35), _result("base", 30)
    model["batch_fingerprint"] = "different-batch"
    with pytest.raises(ValueError, match="matching seed, split, batch"):
        _aggregate_pair(tmp_path, model, base, "batch-mismatch")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
