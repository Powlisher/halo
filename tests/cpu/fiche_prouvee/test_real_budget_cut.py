"""Mechanical budget cut and HF cache wiring of the real-transfer Modal entry point."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).parents[3]
MODAL_HOST = ROOT / "examples/fiche_prouvee/modal_host.py"
REGISTRATION = ROOT / "examples/fiche_prouvee/real-preregistration.json"


def _load_host(monkeypatch):
    functions = {}

    class Imports:
        def __enter__(self):
            return self

        def __exit__(self, exception_type, exception, traceback):
            return exception_type is ModuleNotFoundError

    class Image:
        @classmethod
        def from_registry(cls, *args, **kwargs):
            return cls()

        def entrypoint(self, *args, **kwargs):
            return self

        def add_local_dir(self, *args, **kwargs):
            return self

        def env(self, *args, **kwargs):
            return self

        def imports(self):
            return Imports()

    class App:
        def __init__(self, *args, **kwargs):
            pass

        def function(self, **options):
            def decorate(function):
                functions[function.__name__] = options
                return function

            return decorate

    class Named:
        def __init__(self, name):
            self.name = name
            self.commits = 0

        @classmethod
        def from_name(cls, name, **kwargs):
            return cls(name)

        def commit(self):
            self.commits += 1

    modal = ModuleType("modal")
    modal.App, modal.Image, modal.Secret, modal.Volume = App, Image, Named, Named
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    monkeypatch.setenv("HALO_SUBMISSION_REVISION", "a" * 40)
    spec = importlib.util.spec_from_file_location("modal_host_budget_cut", MODAL_HOST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, functions


class _Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now


def _fake_stage_runner(module, clock, calls, actual_seconds):
    def run(command, check, cwd, env, timeout):
        stage, output = command[3], Path(command[5])
        calls.append({"stage": stage, "env": env, "timeout": timeout})
        conditions = {name: conds for name, _, conds in module.REAL_TRANSFER_STAGES}[stage]
        with output.open("a") as stream:
            for index in range(module.REAL_LOT_SHOPS):
                for condition in conditions:
                    stream.write(json.dumps({"domain": f"shop-{index}", "condition": condition}) + "\n")
        clock.now += actual_seconds(stage)

    return run


@pytest.mark.cpu
def test_stage_order_projection_constants_and_cache_are_registered(monkeypatch):
    module, functions = _load_host(monkeypatch)
    registration = json.loads(REGISTRATION.read_text())["runtime_budget"]
    assert [stage for stage, _, _ in module.REAL_TRANSFER_STAGES] == registration["stage_order"]
    assert registration["mechanical_cut"]["status"] == module.REAL_BUDGET_CUT_STATUS == "coupé (budget)"
    assert registration["mechanical_cut"]["load_allowance_seconds"] == module.REAL_STAGE_LOAD_ALLOWANCE_SECONDS
    assert registration["mechanical_cut"]["seconds_per_episode"] == module.P2E_SECONDS_PER_EPISODE
    assert registration["model_cache"]["volume"] == "fiche-prouvee-hf-cache"
    assert [list(pair) for pair in module.REAL_MODEL_REVISIONS] == registration["model_cache"]["revisions"]
    assert module.REAL_STAGE_TIMEOUT_SECONDS == registration["stage_timeout_seconds"] == 1_800
    expected_cap = registration["hard_cap_usd"] / 4.29 * 3_600
    assert pytest.approx(expected_cap) == module.REAL_TRANSFER_CAP_SECONDS
    assert registration["hard_cap_usd"] == 8.58 and registration["hard_cap_seconds"] == 7_200
    assert "five stages fit" in registration["mechanical_cut"]["expected_nominal_outcome"]
    remote = (ROOT / "examples/fiche_prouvee/real_remote.py").read_text()
    for repo_id, revision in module.REAL_MODEL_REVISIONS:
        assert repo_id in remote and revision in remote
    assert set(functions["real_transfer"]["volumes"]) == {module.OUTPUT_MOUNT, module.HF_CACHE_MOUNT}
    assert set(functions["real_prewarm"]["volumes"]) == {module.HF_CACHE_MOUNT}
    assert "gpu" not in functions["real_prewarm"]
    assert functions["real_warm_check"]["timeout"] == int(3.0 / 4.29 * 3_600)
    full = {"original": 60}
    assert module.projected_stage_seconds("natif10", full) == pytest.approx(60 * 13.35 + 180)
    assert module.projected_stage_seconds("natif10", {"original": 0}) == 0.0


@pytest.mark.cpu
def test_nominal_run_keeps_all_five_stages_under_the_two_hour_cap(monkeypatch, tmp_path):
    module, functions = _load_host(monkeypatch)
    clock, calls = _Clock(), []
    monkeypatch.setattr(module, "OUTPUT_MOUNT", str(tmp_path))
    monkeypatch.setattr(module.time, "monotonic", clock.monotonic)
    assert module.REAL_TRANSFER_CAP_SECONDS == 7_200.0 == functions["real_transfer"]["timeout"]

    def at_projection(stage):
        arm, conditions = next((arm, conds) for name, arm, conds in module.REAL_TRANSFER_STAGES if name == stage)
        return module.projected_stage_seconds(arm, {condition: 60 for condition in conditions})

    assert sum(at_projection(stage) for stage, _, _ in module.REAL_TRANSFER_STAGES) == pytest.approx(
        5_503.32, abs=0.01
    )
    monkeypatch.setattr(module.subprocess, "run", _fake_stage_runner(module, clock, calls, at_projection))
    result = module.real_transfer("/workspace/bundle.json", "aaaaaaaaaaaa-000000000003")
    ran = [stage for stage, _, _ in module.REAL_TRANSFER_STAGES]
    assert [call["stage"] for call in calls] == ran == result["stages"]
    assert result["cut_stages"] == []
    assert all(call["env"]["HF_HOME"] == module.HF_CACHE_MOUNT for call in calls)
    assert all("HF_HUB_OFFLINE" not in call["env"] for call in calls)
    assert all(call["timeout"] <= 1_800 for call in calls)
    budget = json.loads((tmp_path / "real-transfer/aaaaaaaaaaaa-000000000003/budget.json").read_text())
    assert budget["cut_stages"] == {}
    assert budget["elapsed_seconds"] == pytest.approx(5_503.32, abs=0.01)

    calls.clear()
    again = module.real_transfer("/workspace/bundle.json", "aaaaaaaaaaaa-000000000003")
    assert calls == [] and again["cut_stages"] == [] and again["stages"] == ran


@pytest.mark.cpu
def test_first_stage_that_does_not_fit_cuts_every_later_stage_without_error(monkeypatch, tmp_path):
    module, _ = _load_host(monkeypatch)
    clock, calls = _Clock(), []
    monkeypatch.setattr(module, "OUTPUT_MOUNT", str(tmp_path))
    monkeypatch.setattr(module.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(module.subprocess, "run", _fake_stage_runner(module, clock, calls, lambda stage: 3_500.0))
    result = module.real_transfer("/workspace/bundle.json", "aaaaaaaaaaaa-000000000003")
    assert result["stages"] == ["natif10-original", "base-constrained-original"]
    assert result["cut_stages"] == ["natif10-counterfactual", "base-constrained-counterfactual", "base-guided"]
    budget = json.loads((tmp_path / "real-transfer/aaaaaaaaaaaa-000000000003/budget.json").read_text())
    assert budget["elapsed_seconds"] == 7_000.0
    assert budget["cut_stages"]["natif10-counterfactual"]["status"] == "coupé (budget)"
    assert set(budget["cut_stages"]) == set(result["cut_stages"])


@pytest.mark.cpu
def test_exhausted_budget_launches_nothing_and_does_not_raise(monkeypatch, tmp_path):
    module, _ = _load_host(monkeypatch)
    directory = tmp_path / "real-transfer/aaaaaaaaaaaa-000000000003"
    directory.mkdir(parents=True)
    (directory / "budget.json").write_text(json.dumps({"elapsed_seconds": module.REAL_TRANSFER_CAP_SECONDS}))
    monkeypatch.setattr(module, "OUTPUT_MOUNT", str(tmp_path))

    def forbidden(*args, **kwargs):
        raise AssertionError("a stage was launched without budget")

    monkeypatch.setattr(module.subprocess, "run", forbidden)
    result = module.real_transfer("/workspace/bundle.json", "aaaaaaaaaaaa-000000000003")
    assert result["stages"] == []
    assert len(result["cut_stages"]) == 5


@pytest.mark.cpu
def test_warm_check_reads_only_the_development_lot_offline(monkeypatch, tmp_path):
    module, _ = _load_host(monkeypatch)
    monkeypatch.setattr(module, "OUTPUT_MOUNT", str(tmp_path))
    seen = []

    class Done:
        stdout = json.dumps({"stage": "x", "load_seconds": 1.0}) + "\n"

    def run(command, **kwargs):
        seen.append((command, kwargs["env"]))
        return Done()

    monkeypatch.setattr(module.subprocess, "run", run)
    summary = module.real_warm_check("aaaaaaaaaaaa-000000000004", episodes=2)
    assert summary["lot"] == "development" and len(summary["stages"]) == 3
    for command, env in seen:
        assert command[4] == module.REAL_DEV_DIRECTORY and command[4].endswith("real_data/dev")
        assert env["HF_HUB_OFFLINE"] == "1" and env["HF_HOME"] == module.HF_CACHE_MOUNT
        assert "test-bundle" not in " ".join(command)
    with pytest.raises(ValueError):
        module.real_warm_check("aaaaaaaaaaaa-000000000004", episodes=4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
