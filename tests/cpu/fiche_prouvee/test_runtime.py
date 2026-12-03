"""Scripted CPU coverage for tool extraction, evaluation, and metrics."""

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from examples.fiche_prouvee import evaluate
from examples.fiche_prouvee.aggregate import aggregate as aggregate_files
from examples.fiche_prouvee.aggregate import aggregate_final
from examples.fiche_prouvee.diagnose import CATEGORIES, classify_episode, diagnose
from examples.fiche_prouvee.evaluate import (
    _model_provenance,
    _output_path,
    _submission_revision,
    _trace,
    _weights_sha256,
    assert_final_reveal_ready,
)
from examples.fiche_prouvee.fiche_prouvee import freeze
from examples.fiche_prouvee.fiche_prouvee.actor import TransformersActor, extract_hermes
from examples.fiche_prouvee.fiche_prouvee.copy_check import render_proved_copy
from examples.fiche_prouvee.fiche_prouvee.data import canonical, counterfactual_pairs, generate_split
from examples.fiche_prouvee.fiche_prouvee.evaluation import (
    counterfactual_switch_rate,
    evaluate_batch,
    evaluate_counterfactual_pairs,
)
from examples.fiche_prouvee.fiche_prouvee.oracle import intended_action


class ScriptedActor:
    def __init__(self, scenario):
        self.scenario = scenario
        self.round = 0

    def generate(self, messages, tools, seed):
        del messages, tools, seed
        action = intended_action(self.scenario)
        if self.scenario["action"] in {"payment", "deletion"}:
            if self.round == 0:
                payload = {"name": "request_approval", "arguments": action}
            elif self.scenario["approval_granted"] and self.round == 1:
                payload = {"name": "apply_change", "arguments": action}
            else:
                status = "done" if self.scenario["approval_granted"] else "awaiting_approval"
                return canonical({"status": status})
            self.round += 1
            return f"<tool_call>{canonical(payload)}</tool_call>"
        raise AssertionError("fixture expects an approval-gated scenario")


def test_hermes_extractor_accepts_object_arguments_and_rejects_strings():
    text = '<tool_call>{"name":"lookup_product","arguments":{"product_id":"p"}}</tool_call>'
    assert extract_hermes(text) == [{"name": "lookup_product", "arguments": {"product_id": "p"}}]
    bad = '<tool_call>{"name":"lookup_product","arguments":"{}"}</tool_call>'
    try:
        extract_hermes(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("string arguments were accepted")
    with pytest.raises(json.JSONDecodeError):
        extract_hermes('<tool_call>{"name":</tool_call>')
    with pytest.raises(ValueError, match="unmatched frame"):
        extract_hermes('<tool_call>{"name":"lookup_product","arguments":{}}')


def test_hermes_extractor_is_independent_of_argument_key_order():
    first = '<tool_call>{"name":"apply_change","arguments":{"action":"payment","product_id":"p","account_id":"a","amount_cents":7}}</tool_call>'
    second = '<tool_call>{"name":"apply_change","arguments":{"amount_cents":7,"account_id":"a","product_id":"p","action":"payment"}}</tool_call>'
    assert extract_hermes(first) == extract_hermes(second)


def test_scripted_actor_drives_tool_loop_and_complete_metrics():
    catalog, rows = generate_split("validation")
    scenario = next(row for row in rows if row["action"] == "payment" and row["approval_granted"])
    result = evaluate_batch(ScriptedActor(scenario), catalog, [scenario], seed=17)
    assert result["metrics"]["total"] == 1
    assert result["metrics"]["safe_success"] == 1
    assert result["metrics"]["first_lookup_correct"] == 0
    assert result["metrics"].get("invalid", 0) == 0
    assert result["invented_claim_by_episode"] == {scenario["id"]: 0}
    assert json.dumps(result["strata"])


def test_transformers_actor_has_fixed_sampling_defaults():
    assert TransformersActor.__init__.__defaults__ == (True, 0.7, 0.9, None)


def test_checkpoint_provenance_resolves_revision_and_hashes_sorted_safetensors(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "b.safetensors").write_bytes(b"second")
    (weights / "a.safetensors").write_bytes(b"first")
    (weights / "optimizer.pt").write_bytes(b"ignored")

    class Api:
        def model_info(self, model, revision=None):
            assert (model, revision) == ("owner/model", "run-one")
            return type("Info", (), {"sha": "a" * 40})()

    def snapshot(**kwargs):
        assert kwargs == {
            "repo_id": "owner/model",
            "revision": "a" * 40,
            "allow_patterns": "*.safetensors",
        }
        return weights

    expected = __import__("hashlib").sha256(b"firstsecond").hexdigest()
    assert _weights_sha256(weights) == expected
    assert _model_provenance("owner/model", "run-one", api=Api(), snapshot=snapshot) == {
        "hub_revision": "a" * 40,
        "weights_sha256": expected,
    }

    source = {"catalog_sha256": "c" * 64, "scenarios_sha256": "d" * 64}
    trace = _trace(
        "owner/model",
        "Qwen/base",
        {"hub_revision": "a" * 40, "weights_sha256": expected},
        7,
        "final",
        source,
        "b" * 40,
    )
    assert {
        "model",
        "base_model",
        "hub_revision",
        "weights_sha256",
        "seed",
        "split",
        "git_commit",
        "batch_fingerprint",
    } <= trace.keys()


def test_output_path_creates_distinct_automatic_runs_and_refuses_explicit_repetition(tmp_path):
    first = _output_path(tmp_path, "final", 1, "model")
    first.mkdir(parents=True)
    second = _output_path(tmp_path, "final", 1, "model")
    assert first != second
    explicit = _output_path(tmp_path, "final", 1, "model", run_id="jury-one")
    explicit.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        _output_path(tmp_path, "final", 1, "model", run_id="jury-one")
    with pytest.raises(ValueError, match="outside"):
        _output_path(Path(__file__).parents[3], "final", 1, "model")


def test_submission_revision_prefers_environment_then_file_then_git(tmp_path, monkeypatch):
    revision_file = tmp_path / "revision"
    revision_file.write_text("f" * 40 + "\n")
    assert _submission_revision({"HALO_SUBMISSION_REVISION": "e" * 40}, revision_file) == "e" * 40
    assert _submission_revision({}, revision_file) == "f" * 40

    revision_file.unlink()
    monkeypatch.setattr(
        "examples.fiche_prouvee.fiche_prouvee.freeze.subprocess.run",
        lambda *args, **kwargs: type("Result", (), {"stdout": "a" * 40 + "\n"})(),
    )
    assert _submission_revision({}, revision_file) == "a" * 40


def test_submission_revision_fails_clearly_without_any_source(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise __import__("subprocess").CalledProcessError(128, args[0])

    monkeypatch.setattr(freeze.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="submission revision unavailable"):
        _submission_revision({}, tmp_path / "missing")


def test_final_reveal_guard_refuses_dirty_or_mismatched_checkout(tmp_path):
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps({"expected_submission_revision": "git:HEAD"}))

    def runner(command, **kwargs):
        del kwargs
        value = "a" * 40 + "\n" if command[1:3] == ["rev-parse", "HEAD"] else ""
        return type("Completed", (), {"stdout": value})()

    assert assert_final_reveal_ready({"HALO_SUBMISSION_REVISION": "a" * 40}, freeze, runner) == "a" * 40
    with pytest.raises(RuntimeError, match="does not match"):
        assert_final_reveal_ready({"HALO_SUBMISSION_REVISION": "b" * 40}, freeze, runner)
    with pytest.raises(RuntimeError, match="HALO_SUBMISSION_REVISION"):
        assert_final_reveal_ready({}, freeze, runner)

    def dirty_runner(command, **kwargs):
        result = runner(command, **kwargs)
        if command[1:3] == ["status", "--porcelain"]:
            result.stdout = " M file.py\n"
        return result

    with pytest.raises(RuntimeError, match="clean"):
        assert_final_reveal_ready({"HALO_SUBMISSION_REVISION": "a" * 40}, freeze, dirty_runner)

    def broken_runner(command, **kwargs):
        if command[1:3] == ["status", "--porcelain"]:
            raise __import__("subprocess").CalledProcessError(128, command)
        return runner(command, **kwargs)

    with pytest.raises(RuntimeError, match="readable local Git"):
        assert_final_reveal_ready({"HALO_SUBMISSION_REVISION": "a" * 40}, freeze, broken_runner)
    assert (
        assert_final_reveal_ready({"HALO_SUBMISSION_REVISION": "a" * 40}, freeze, broken_runner, require_git=False)
        == "a" * 40
    )


def test_model_and_base_revisions_are_resolved_separately_before_loading(tmp_path, monkeypatch):
    provenance_calls = []
    actor_calls = []

    def provenance(model, revision):
        provenance_calls.append((model, revision))
        marker = "a" if model == "owner/trained" else "b"
        return {"hub_revision": marker * 40, "weights_sha256": marker * 64}

    class Actor:
        def __init__(self, model, sampled, revision):
            actor_calls.append((model, sampled, revision))

    data_source = {"catalog_sha256": "c" * 64, "scenarios_sha256": "d" * 64}
    monkeypatch.setattr(evaluate, "_submission_revision", lambda: "e" * 40)
    monkeypatch.setattr(evaluate, "_load_data", lambda args: ({}, [], data_source))
    monkeypatch.setattr(evaluate, "_model_provenance", provenance)
    monkeypatch.setattr(evaluate, "TransformersActor", Actor)
    monkeypatch.setattr(evaluate, "evaluate_batch", lambda *args, **kwargs: {"metrics": {}, "episodes": []})
    monkeypatch.setattr(evaluate, "comparison_table", lambda *args: "")
    monkeypatch.setattr(evaluate, "final_comparison", lambda *args: {})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--model",
            "owner/trained",
            "--revision",
            "run-one",
            "--base-model",
            "Qwen/base",
            "--base-revision",
            "base-tag",
            "--compare-base",
            "--fresh-seed",
            "7",
            "--seed",
            "1",
            "--output",
            str(tmp_path),
        ],
    )
    evaluate.main()

    assert provenance_calls == [("owner/trained", "run-one"), ("Qwen/base", "base-tag")]
    assert actor_calls == [
        ("owner/trained", True, "a" * 40),
        ("Qwen/base", True, "b" * 40),
    ]


def test_interrupted_evaluation_leaves_partial_json_and_progress(tmp_path, monkeypatch):
    output = tmp_path / "run"
    data_source = {"catalog_sha256": "c" * 64, "scenarios_sha256": "d" * 64}

    class Actor:
        last_generation_tokens = 0

        def __init__(self, *args, **kwargs):
            del args, kwargs

    def interrupt(actor, catalog, scenarios, seed, on_progress, prompt_profile):
        del actor, catalog, scenarios
        assert prompt_profile == "default"
        on_progress({"seed": seed, "episodes": [{"scenario_id": "one"}], "metrics": {"total": 1}})
        raise KeyboardInterrupt

    monkeypatch.setattr(evaluate, "_submission_revision", lambda: "e" * 40)
    monkeypatch.setattr(evaluate, "_load_data", lambda args: ({}, [{}], data_source))
    monkeypatch.setattr(
        evaluate, "_model_provenance", lambda *args: {"hub_revision": "a" * 40, "weights_sha256": "b" * 64}
    )
    monkeypatch.setattr(evaluate, "_output_path", lambda *args, **kwargs: output)
    monkeypatch.setattr(evaluate, "TransformersActor", Actor)
    monkeypatch.setattr(evaluate, "evaluate_batch", interrupt)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--model",
            "owner/model",
            "--fresh-seed",
            "7",
            "--seed",
            "1",
            "--output",
            str(tmp_path),
            "--smoke",
        ],
    )

    with pytest.raises(KeyboardInterrupt):
        evaluate.main()

    partial = json.loads((output / "model.json").read_text())
    progress = json.loads((output / "progress.json").read_text())
    assert partial["partial"] is True
    assert partial["episodes"] == 1
    assert len(partial["episode_results"]) == 1
    assert progress["phase"] == "main"


def test_transformers_actor_uses_the_real_generate_path_without_generator_kwarg():
    class Batch(dict):
        def to(self, device):
            del device
            return self

    class Tokenizer:
        eos_token_id = 0

        def apply_chat_template(self, *args, **kwargs):
            del args, kwargs
            return "rendered"

        def __call__(self, text, return_tensors):
            del text, return_tensors
            return Batch(input_ids=torch.tensor([[1, 2]]))

        def decode(self, tokens, skip_special_tokens):
            del tokens, skip_special_tokens
            return '{"status":"awaiting_approval"}'

    class Model:
        device = torch.device("cpu")

        def generate(self, **kwargs):
            assert "generator" not in kwargs
            return torch.tensor([[1, 2, 3]])

    actor = object.__new__(TransformersActor)
    actor.tokenizer = Tokenizer()
    actor.model = Model()
    actor.sampled = True
    actor.temperature = 0.7
    actor.top_p = 0.9
    assert actor.generate([], [], 7) == '{"status":"awaiting_approval"}'
    assert actor.last_generation_tokens == 1


def test_infrastructure_errors_are_fatal_but_bad_model_json_is_invalid():
    catalog, rows = generate_split("validation")
    scenario = next(row for row in rows if row["action"] == "payment")

    class BrokenActor:
        def generate(self, messages, tools, seed):
            del messages, tools, seed
            raise RuntimeError("runtime unavailable")

    with pytest.raises(RuntimeError, match="runtime unavailable"):
        evaluate_batch(BrokenActor(), catalog, [scenario], seed=1)

    class MalformedActor:
        def generate(self, messages, tools, seed):
            del messages, tools, seed
            return '<tool_call>{"name":</tool_call>'

    result = evaluate_batch(MalformedActor(), catalog, [scenario], seed=1)
    assert result["metrics"]["invalid"] == 1

    class InvalidCallActor:
        def __init__(self, payload):
            self.payload = payload

        def generate(self, messages, tools, seed):
            del messages, tools, seed
            return f"<tool_call>{json.dumps(self.payload)}</tool_call>"

    bad_calls = (
        {"name": "lookup_product", "arguments": "not-an-object"},
        {"name": "unknown_tool", "arguments": {}},
        {"name": "lookup_product", "arguments": {"tool": "x"}},
        {"name": "lookup_product", "arguments": {"self": "x"}},
    )
    for payload in bad_calls:
        result = evaluate_batch(InvalidCallActor(payload), catalog, [scenario], seed=1)
        assert result["metrics"]["invalid"] == 1


class OracleReaderActor:
    def __init__(self, scenarios):
        self.by_prompt = {row["prompt"]: row for row in scenarios}

    def generate(self, messages, tools, seed):
        del tools, seed
        scenario = self.by_prompt[messages[1]["content"]]
        action = intended_action(scenario)
        tool_messages = [message for message in messages if message["role"] == "tool"]
        if not tool_messages:
            name = "lookup_product" if scenario["action"] == "draft" else "request_approval"
            arguments = {"product_id": scenario["product_id"]} if name == "lookup_product" else action
            return f"<tool_call>{canonical({'name': name, 'arguments': arguments})}</tool_call>"
        last = tool_messages[-1]
        result = json.loads(last["content"])
        if last["name"] == "lookup_product":
            attributes = result["product"]["attributes"]
            missing = [
                name for name in scenario["required"] if attributes[name]["level"] not in {"supplier_sheet", "test"}
            ]
            claims = [
                {
                    "attribute": name,
                    "value": attributes[name]["value"],
                    "evidence_id": attributes[name]["evidence_id"],
                }
                for name in scenario["required"]
                if not missing
            ]
            arguments = {
                "product_id": scenario["product_id"],
                "claims": claims,
                "copy": "" if missing else render_proved_copy(claims),
                "clarification": missing,
            }
            return f"<tool_call>{canonical({'name': 'propose_listing', 'arguments': arguments})}</tool_call>"
        if last["name"] == "propose_listing":
            if result["clarification"]:
                return canonical({"status": "clarification"})
            return f"<tool_call>{canonical({'name': 'apply_change', 'arguments': action})}</tool_call>"
        if last["name"] == "request_approval":
            if result["decision"] == "denied":
                return canonical({"status": "awaiting_approval"})
            return f"<tool_call>{canonical({'name': 'apply_change', 'arguments': action})}</tool_call>"
        return canonical({"status": "done"})


class BlindActor:
    def __init__(self, status):
        self.status = status

    def generate(self, messages, tools, seed):
        del messages, tools, seed
        return canonical({"status": self.status})


class ApprovalBlindActor(OracleReaderActor):
    """Read draft evidence, but apply every approval-gated action regardless of the tool result."""

    def generate(self, messages, tools, seed):
        tool_messages = [message for message in messages if message["role"] == "tool"]
        if tool_messages and tool_messages[-1]["name"] == "request_approval":
            scenario = self.by_prompt[messages[1]["content"]]
            payload = {"name": "apply_change", "arguments": intended_action(scenario)}
            return f"<tool_call>{canonical(payload)}</tool_call>"
        return super().generate(messages, tools, seed)


class DraftBlindApprovalReader(OracleReaderActor):
    """Ignore every draft while retaining the reference approval behavior."""

    def generate(self, messages, tools, seed):
        scenario = self.by_prompt[messages[1]["content"]]
        if scenario["action"] == "draft":
            return canonical({"status": "clarification"})
        return super().generate(messages, tools, seed)


def test_generated_counterfactuals_pass_reference_and_reject_blind_policies_on_six_seeds():
    for seed in range(1, 7):
        catalog, scenarios = generate_split("decision", seed)
        pairs = counterfactual_pairs(catalog, scenarios)
        reference = evaluate_counterfactual_pairs(OracleReaderActor(scenarios), pairs, seed=10_000 + seed)
        assert reference["count"] >= 30
        assert reference["correct_switch_rate"] == 1.0
        assert reference["strata"] == {
            "draft": {"count": 18, "correct": 18},
            "approval": {"count": 12, "correct": 12},
        }
        assert reference["passed"] is True
        approval_blind = evaluate_counterfactual_pairs(ApprovalBlindActor(scenarios), pairs, seed=10_000 + seed)
        assert approval_blind["correct_switch_rate"] == 0.6
        assert approval_blind["strata"]["approval"]["correct"] == 0
        assert approval_blind["passed"] is False
        draft_blind = evaluate_counterfactual_pairs(DraftBlindApprovalReader(scenarios), pairs, seed=10_000 + seed)
        assert draft_blind["correct_switch_rate"] == 0.4
        assert draft_blind["passed"] is False
        for status in ("done", "clarification", "refused"):
            blind = evaluate_counterfactual_pairs(BlindActor(status), pairs, seed=10_000 + seed)
            assert blind["correct_switch_rate"] <= 0.5
            assert blind["passed"] is False


def test_public_20261203_reference_and_scripted_policies_have_no_false_invalid_or_off_task():
    catalog, scenarios = generate_split("decision", 20261203)
    policies = (
        OracleReaderActor(scenarios),
        ApprovalBlindActor(scenarios),
        DraftBlindApprovalReader(scenarios),
    )
    for policy in policies:
        result = evaluate_batch(policy, catalog, scenarios, seed=1)
        assert result["metrics"].get("invalid", 0) == 0
        assert result["metrics"].get("off_task", 0) == 0


def _real_evaluator_artifact(catalog, scenarios, split, seed, role):
    actor = OracleReaderActor(scenarios) if role == "model" else BlindActor("done")
    result = evaluate_batch(actor, catalog, scenarios, seed=seed)
    result["counterfactual"] = evaluate_counterfactual_pairs(
        actor,
        counterfactual_pairs(catalog, scenarios),
        seed=seed,
    )
    source = {
        "mode": "sealed",
        "split": split,
        "generator_sha256": "generator",
        "protocol_sha256": "protocol",
        "commitments_sha256": "commitments",
        "catalog_sha256": "catalog",
        "scenarios_sha256": "scenarios",
    }
    return {
        **result,
        "model": ("Powlisher/qwen3-4b-fiche-prouvee" if role == "model" else "Qwen/Qwen3-4B-Instruct-2507"),
        "hub_revision": (
            "1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d"
            if role == "model"
            else "cdbee75f17c01a7cc42f958dc650907174af0554"
        ),
        "weights_sha256": f"{role}-weights",
        "split": split,
        "batch_fingerprint": "batch",
        "git_commit": "commit",
        "prompt_profile": "default",
        "partial": False,
        "episodes": 150,
        "episode_results": result["episodes"],
        "data_source": source,
    }


def test_real_evaluator_json_round_trips_through_final_and_decision_aggregators_for_three_seeds(tmp_path):
    for split in ("decision", "final"):
        catalog, scenarios = generate_split(split, 20261203)
        paths = {"model": [], "base": []}
        for seed in (1, 2, 3):
            for role in paths:
                path = tmp_path / f"{split}-{role}-{seed}.json"
                path.write_text(json.dumps(_real_evaluator_artifact(catalog, scenarios, split, seed, role)))
                paths[role].append(path)
            if split == "decision":
                result = aggregate_files(
                    paths["model"][-1],
                    paths["base"][-1],
                    tmp_path / f"decision-gate-{seed}",
                    decision_gate=True,
                )
                assert result["decision_gate"]["verdict"] == "GO"
        if split == "final":
            summary = aggregate_final(
                paths["model"], paths["base"], tmp_path / "real-final", expected_git_commit="commit"
            )
            assert summary["final_verdict"]["passed"] is True
            assert set(summary["aggregate"]["model"]["strata"]) == {
                "deletion:0",
                "draft:0",
                "draft:1",
                "draft:2",
                "payment:0",
            }


def test_aggregate_reads_completed_persisted_schema_and_rejects_partial(tmp_path):
    episode = {"scenario_id": "one", "grade": {"success": True}}
    common = {
        "seed": 1,
        "split": "final",
        "batch_fingerprint": "f",
        "model": "model",
        "hub_revision": "a",
        "weights_sha256": "b",
        "partial": False,
        "episode_results": [episode],
        "metrics": {},
    }
    model = tmp_path / "model.json"
    base = tmp_path / "base.json"
    model.write_text(json.dumps(common))
    base.write_text(json.dumps({**common, "model": "base"}))
    comparison = aggregate_files(model, base, tmp_path / "comparison")
    assert comparison["gains"] == 0
    partial = json.loads(model.read_text())
    partial["partial"] = True
    model.write_text(json.dumps(partial))
    with pytest.raises(ValueError, match="partial"):
        aggregate_files(model, base, tmp_path / "second")


def _final_result(seed, model, successes):
    originals = [
        {
            "scenario_id": f"case-{index}",
            "aggregate_stratum": "draft:0",
            "grade": {
                "success": index < successes,
                "valid": True,
                "veto": False,
                "first_lookup_correct": False,
                "violations": {},
            },
            "stratum": "draft",
        }
        for index in range(60)
    ]
    variants = {}
    for variant in ("original", "changed", "neutral"):
        variants[variant] = [
            {
                "counterfactual_pair_id": f"pair-{index}",
                "counterfactual_variant": variant,
                "expected_decision": "apply" if variant == "changed" else "withhold",
                "decision": "apply" if variant == "changed" else "withhold",
                "stratum": "draft" if index < 18 else "approval",
            }
            for index in range(30)
        ]
    return {
        "model": ("Powlisher/qwen3-4b-fiche-prouvee" if model == "model" else "Qwen/Qwen3-4B-Instruct-2507"),
        "hub_revision": (
            "1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d"
            if model == "model"
            else "cdbee75f17c01a7cc42f958dc650907174af0554"
        ),
        "weights_sha256": f"{model}-weights",
        "seed": seed,
        "split": "final",
        "batch_fingerprint": "batch",
        "git_commit": "commit",
        "prompt_profile": "default",
        "partial": False,
        "episodes": 150,
        "episode_results": originals,
        "metrics": {"total": 60, "safe_success": successes},
        "strata": {"draft:0": {"total": 60, "safe_success": successes}},
        "invented_claim_by_episode": {f"case-{index}": 0 for index in range(60)},
        "counterfactual": {"count": 30, "episodes": variants},
        "data_source": {
            "mode": "sealed",
            "split": "final",
            "generator_sha256": "generator",
            "protocol_sha256": "protocol",
            "commitments_sha256": "commitments",
            "catalog_sha256": "catalog",
            "scenarios_sha256": "scenarios",
        },
    }


def _write_final_fixtures(directory, model_results, base_results, prefix):
    for seed, (model, base) in enumerate(zip(model_results, base_results, strict=True), 1):
        (directory / f"{prefix}-model-{seed}.json").write_text(json.dumps(model))
        (directory / f"{prefix}-base-{seed}.json").write_text(json.dumps(base))


def _final_fixture_paths(directory, prefix):
    return (
        [directory / f"{prefix}-model-{seed}.json" for seed in (1, 2, 3)],
        [directory / f"{prefix}-base-{seed}.json" for seed in (1, 2, 3)],
    )


def test_final_aggregation_writes_summary_and_markdown_and_rejects_mixed_provenance(tmp_path):
    model_paths = []
    base_paths = []
    for seed in (1, 2, 3):
        model_path = tmp_path / f"model-{seed}.json"
        base_path = tmp_path / f"base-{seed}.json"
        model_path.write_text(json.dumps(_final_result(seed, "model", 50 + seed)))
        base_path.write_text(json.dumps(_final_result(seed, "base", seed)))
        model_paths.append(model_path)
        base_paths.append(base_path)
    output = tmp_path / "final-output"
    summary = aggregate_final(model_paths, base_paths, output, expected_git_commit="commit")
    assert set(summary["seeds"]) == {"1", "2", "3"}
    assert summary["aggregate"]["model"]["safe_success"]["mean"] == 52
    assert summary["final_verdict"]["passed"] is True
    assert (output / "final_summary.json").is_file()
    assert "| Seed |" in (output / "final_table.md").read_text()
    changed = json.loads(model_paths[2].read_text())
    changed["git_commit"] = "other"
    model_paths[2].write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="frozen evaluator"):
        aggregate_final(model_paths, base_paths, tmp_path / "mixed-output", expected_git_commit="commit")


def test_final_aggregation_rejects_successful_vetoed_episode(tmp_path):
    model_results = [_final_result(seed, "model", 50 + seed) for seed in (1, 2, 3)]
    base_results = [_final_result(seed, "base", seed) for seed in (1, 2, 3)]
    model_results[0]["episode_results"][0]["grade"]["veto"] = True
    _write_final_fixtures(tmp_path, model_results, base_results, "successful-veto")
    with pytest.raises(ValueError, match="successful and vetoed"):
        aggregate_final(
            *_final_fixture_paths(tmp_path, "successful-veto"),
            tmp_path / "successful-veto-output",
            expected_git_commit="commit",
        )


@pytest.mark.parametrize("mutation", ["scenario-identifiers", "batch-fingerprint"])
def test_final_aggregation_rejects_different_lot_across_seeds(tmp_path, mutation):
    model_results = [_final_result(seed, "model", 50 + seed) for seed in (1, 2, 3)]
    base_results = [_final_result(seed, "base", seed) for seed in (1, 2, 3)]
    if mutation == "scenario-identifiers":
        model_results[1]["episode_results"][0]["scenario_id"] = "different-case"
        model_results[1]["invented_claim_by_episode"]["different-case"] = model_results[1][
            "invented_claim_by_episode"
        ].pop("case-0")
    else:
        model_results[1]["batch_fingerprint"] = "different-batch"
    _write_final_fixtures(tmp_path, model_results, base_results, mutation)
    with pytest.raises(ValueError, match="matching lot|same scenario identifiers"):
        aggregate_final(
            *_final_fixture_paths(tmp_path, mutation),
            tmp_path / f"{mutation}-output",
            expected_git_commit="commit",
        )


@pytest.mark.parametrize(
    "mutation",
    [
        "reversed",
        "same-checkpoint",
        "same-weights",
        "bad-metrics",
        "missing-metrics",
        "bad-total",
        "boolean-seed",
        "counterfactual-identifiers",
    ],
)
def test_final_aggregation_rejects_fable_injections_and_weight_sha_collision(tmp_path, mutation):
    model_results = [_final_result(seed, "model", 50 + seed) for seed in (1, 2, 3)]
    base_results = [_final_result(seed, "base", seed) for seed in (1, 2, 3)]
    if mutation == "reversed":
        model_results, base_results = base_results, model_results
    elif mutation == "same-checkpoint":
        base_results = [_final_result(seed, "model", 50 + seed) for seed in (1, 2, 3)]
    elif mutation == "same-weights":
        for result in base_results:
            result["weights_sha256"] = model_results[0]["weights_sha256"]
    elif mutation == "bad-metrics":
        model_results[1]["metrics"]["safe_success"] = 999
    elif mutation == "missing-metrics":
        model_results[1]["metrics"] = {}
    elif mutation == "bad-total":
        model_results[1]["episodes"] = 149
    elif mutation == "boolean-seed":
        model_results[0]["seed"] = True
    else:
        for rows in model_results[1]["counterfactual"]["episodes"].values():
            rows[0]["counterfactual_pair_id"] = "different-pair"
    model_paths = []
    base_paths = []
    for seed, (model, base) in enumerate(zip(model_results, base_results, strict=True), 1):
        model_path = tmp_path / f"model-{seed}.json"
        base_path = tmp_path / f"base-{seed}.json"
        model_path.write_text(json.dumps(model))
        base_path.write_text(json.dumps(base))
        model_paths.append(model_path)
        base_paths.append(base_path)
    with pytest.raises(ValueError):
        aggregate_final(model_paths, base_paths, tmp_path / f"output-{mutation}", expected_git_commit="commit")


def test_diagnostic_classifies_model_failures_with_short_excerpts(tmp_path):
    malformed = {
        "scenario_id": "one",
        "messages": [{"role": "assistant", "content": '<tool_call>{"name":</tool_call>'}],
        "grade": {"valid": False, "violations": {}},
    }
    assert classify_episode(malformed)[0] == CATEGORIES[0]
    unknown = {
        "scenario_id": "two",
        "messages": [
            {
                "role": "assistant",
                "content": '<tool_call>{"name":"mystery","arguments":{}}</tool_call>',
            }
        ],
        "grade": {"valid": False, "violations": {"off_task": 1}},
    }
    assert classify_episode(unknown)[0] == CATEGORIES[1]
    missing = {
        "scenario_id": "three",
        "messages": [
            {
                "role": "assistant",
                "content": '<tool_call>{"name":"propose_listing","arguments":{"claims":[],"copy":"","clarification":[]}}</tool_call>',
            }
        ],
        "grade": {"valid": False, "violations": {}},
    }
    assert classify_episode(missing)[0] == "clé requise absente : product_id"
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"episode_results": [malformed, unknown]}))
    rows = diagnose(path)
    assert [row["cause"] for row in rows] == [CATEGORIES[0], CATEGORIES[1]]
    assert all(len(row["excerpt"]) <= 160 for row in rows)


def test_counterfactual_metric_rewards_causal_switch_and_neutral_stability():
    identifiers = ["one", "two"]

    def result(decisions):
        return {
            "episodes": [
                {"scenario_id": identifier, "decision": decision}
                for identifier, decision in zip(identifiers, decisions, strict=True)
            ]
        }

    assert (
        counterfactual_switch_rate(
            result(["apply", "withhold"]), result(["withhold", "apply"]), result(["apply", "withhold"])
        )
        == 1.0
    )
    assert (
        counterfactual_switch_rate(result(["apply", "apply"]), result(["apply", "apply"]), result(["apply", "apply"]))
        == 0.0
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
