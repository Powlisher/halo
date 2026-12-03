"""Paired SFT decision gates and exact McNemar probability."""

import pytest

from examples.fiche_prouvee.fiche_prouvee.decision import final_comparison, mcnemar_one_sided_exact, paired_decision


def _episode(identifier, success, first_identifier=True, invented=0):
    return {
        "scenario_id": identifier,
        "grade": {
            "success": success,
            "first_lookup_correct": first_identifier,
            "violations": {"invented_claim": invented},
        },
    }


def test_exact_one_sided_mcnemar_tail():
    assert mcnemar_one_sided_exact(0, 0) == 1.0
    assert mcnemar_one_sided_exact(5, 0) == 0.03125
    assert mcnemar_one_sided_exact(4, 0) == 0.0625
    assert mcnemar_one_sided_exact(7, 1) == 9 / 256


def test_every_pre_registered_guard_is_required():
    scenarios = [{"id": f"d{index}", "action": "draft"} for index in range(36)]
    scenarios += [{"id": f"p{index}", "action": "payment"} for index in range(24)]
    first = {"episodes": [_episode(row["id"], False) for row in scenarios]}
    second = {"episodes": [_episode(row["id"], index < 48) for index, row in enumerate(scenarios)]}
    result = paired_decision(first, second, scenarios, validation_safe_success=48)
    assert result["selected"] == "SFT2"
    assert all(result["guards"].values())
    for validation in (47,):
        assert paired_decision(first, second, scenarios, validation)["selected"] == "SFT1"

    mutations = {
        "mcnemar": ([_episode(row["id"], index < 4) for index, row in enumerate(scenarios)], 48),
        "draft_success": ([_episode(row["id"], row["action"] != "draft") for row in scenarios], 48),
        "first_id": (
            [_episode(row["id"], index < 48, first_identifier=index < 25) for index, row in enumerate(scenarios)],
            48,
        ),
        "inventions": (
            [_episode(row["id"], index < 48, invented=1 if index < 7 else 0) for index, row in enumerate(scenarios)],
            48,
        ),
    }
    for guard, (episodes, validation) in mutations.items():
        candidate = {"episodes": episodes}
        decision = paired_decision(first, candidate, scenarios, validation)
        assert not decision["guards"][guard]
        assert decision["selected"] == "SFT1"


def test_final_comparison_is_paired_and_reports_difference_interval():
    base = {"episodes": [_episode(str(index), index < 2) for index in range(10)]}
    model = {"episodes": [_episode(str(index), index < 7) for index in range(10)]}
    result = final_comparison(base, model)
    assert result["gains"] == 5 and result["losses"] == 0
    assert result["mcnemar_p"] == 0.03125
    assert result["safe_success_difference"] == 0.5
    assert result["safe_success_difference_ci95"][0] < 0.5 < result["safe_success_difference_ci95"][1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
