import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from examples.fiche_prouvee.real_adapter import adapter_sha256, counterfactuals, load_dev
from examples.fiche_prouvee.real_comparators import FakeScoringModel, FakeTokenizer, TransformersConstrainedActor
from examples.fiche_prouvee.real_copy_check import run_real_episode
from examples.fiche_prouvee.real_draw import draw, fetch_round
from examples.fiche_prouvee.real_eval import RuleActor, run_pilot

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "examples/fiche_prouvee"


@pytest.mark.cpu
def test_synthetic_copy_checker_is_byte_identical_to_frozen_head():
    path = "examples/fiche_prouvee/fiche_prouvee/copy_check.py"
    frozen = subprocess.run(
        ["git", "show", f"876b5671:{path}"],
        check=True,
        capture_output=True,
    ).stdout
    assert (ROOT / path).read_bytes() == frozen


@pytest.mark.cpu
def test_frozen_artifacts_and_dev_pilot():
    registration = json.loads((REAL / "real-preregistration.json").read_text())
    assert hashlib.sha256((REAL / "real_data/pool.json").read_bytes()).hexdigest() == registration["data"]["pool_sha256"]
    assert adapter_sha256(REAL / "real_mapping.json") == registration["adapter"]["composite_sha256"]
    assert run_pilot(REAL / "real_data/dev") == json.loads((REAL / "real_data/dev-pilot.json").read_text())


@pytest.mark.cpu
def test_counterfactuals_and_constrained_fake_model():
    _, catalog, scenario, _ = load_dev(REAL / "real_data/dev")[0]
    pair = counterfactuals(catalog, scenario)
    rule = RuleActor()
    original = run_real_episode(rule, *pair["original"], 0)
    changed = run_real_episode(rule, *pair["changed"], 0)
    neutral = run_real_episode(rule, *pair["neutral"], 0)
    assert (original["decision"] != changed["decision"]) == pair["expected_switch"]
    assert original["decision"] == neutral["decision"]
    actor = TransformersConstrainedActor(FakeScoringModel(), FakeTokenizer())
    assert run_real_episode(actor, catalog, scenario, 0)["grade"]["success"]


@pytest.mark.cpu
def test_fake_beacon_draw_is_deterministic_and_future_round_is_guarded():
    pool = {"domains": [f"shop-{index}.example" for index in range(100)]}
    products = {domain: [{"handle": "b"}, {"handle": "a"}] for domain in pool["domains"]}
    first = draw("00" * 32, pool, products)
    assert first == draw("00" * 32, pool, products)
    assert len(first) == len({row["domain"] for row in first}) == 60
    with pytest.raises(RuntimeError, match="future"):
        fetch_round(now=0)
