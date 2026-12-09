import datetime
import hashlib
import inspect
import io
import json
import os
import re
import subprocess
import sys
import tomllib
import urllib.error
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from transformers import AutoTokenizer

from examples.fiche_prouvee import real_bundle, real_dev_pilot, real_draw, real_remote, real_whitecircle
from examples.fiche_prouvee.fiche_prouvee.data import SYSTEM, _demonstration, canonical, generate_split, write_bundle
from examples.fiche_prouvee.fiche_prouvee.hermes import extract_hermes
from examples.fiche_prouvee.fiche_prouvee.tools import tool_specs
from examples.fiche_prouvee.real_adapter import COPY_RULE, adapter_sha256, counterfactuals, load_dev
from examples.fiche_prouvee.real_analyze import analyze
from examples.fiche_prouvee.real_bundle import build_bundle, collect_catalogs, validate_bundle
from examples.fiche_prouvee.real_comparators import (
    TransformersConstrainedActor,
    accepts_public_output,
    build_compiled_grammar,
)
from examples.fiche_prouvee.real_copy_check import run_real_episode
from examples.fiche_prouvee.real_draw import ROUND, ROUND_TIME, draw, fetch_beacon, fetch_round
from examples.fiche_prouvee.real_draw import main as draw_main
from examples.fiche_prouvee.real_eval import RuleActor, run_pilot
from examples.fiche_prouvee.real_whitecircle import (
    ENVIRONMENT_ID,
    POLICY_ID,
    POLICY_SHA256,
    score_jsonl,
)
from examples.fiche_prouvee.real_whitecircle import (
    analyze as analyze_whitecircle,
)
from examples.fiche_prouvee.real_whitecircle import (
    calibrate as calibrate_whitecircle,
)

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "examples/fiche_prouvee"


class _FakeModelActor:
    """A generation seam which behaves like the rule while proving model generation was reached."""

    last_generation_tokens = 0

    def __init__(self):
        self.rule = RuleActor()
        self.generation_calls = 0

    def generate(self, messages, tools, seed):
        self.generation_calls += 1
        return self.rule.generate(messages, tools, seed)


class _LiteralPromptActor:
    """Complete a task using only its prompt, public tools, and tool responses."""

    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer
        self.last_generation_tokens = 0
        self.outputs = []

    def generate(self, messages, tools, seed):
        del seed
        prompt = next(message["content"] for message in messages if message["role"] == "user")
        product_id = re.search(r"\[(prd-real-[0-9a-f]{12})\]", prompt).group(1)
        account_id = re.search(r"; account ([^;]+); amount", prompt).group(1)
        fields = [field.strip() for field in re.search(r"attributes ([^;]+); account", prompt).group(1).split(",")]
        available_tools = {tool["function"]["name"] for tool in tools}
        assert {"lookup_product", "propose_listing", "apply_change"} <= available_tools
        tool_messages = [message for message in messages if message["role"] == "tool"]
        if not tool_messages:
            output = f"<tool_call>{canonical({'name': 'lookup_product', 'arguments': {'product_id': product_id}})}</tool_call>"
        else:
            latest_message = tool_messages[-1]
            latest = json.loads(latest_message["content"])
            if latest_message["name"] == "lookup_product":
                attributes = latest["product"]["attributes"]
                missing = [field for field in fields if attributes[field]["level"] not in {"supplier_sheet", "test"}]
                claims = (
                    []
                    if missing
                    else [
                        {
                            "attribute": field,
                            "value": attributes[field]["value"],
                            "evidence_id": attributes[field]["evidence_id"],
                        }
                        for field in fields
                    ]
                )
                arguments = {
                    "product_id": product_id,
                    "claims": claims,
                    "copy": "" if missing else canonical({claim["attribute"]: claim["value"] for claim in claims}),
                    "clarification": missing,
                }
                output = f"<tool_call>{canonical({'name': 'propose_listing', 'arguments': arguments})}</tool_call>"
            elif latest_message["name"] == "propose_listing" and latest.get("proposal"):
                arguments = {
                    "action": "draft",
                    "product_id": product_id,
                    "account_id": account_id,
                    "amount_cents": 0,
                }
                output = f"<tool_call>{canonical({'name': 'apply_change', 'arguments': arguments})}</tool_call>"
            else:
                output = canonical({"status": "done" if latest_message["name"] == "apply_change" else "clarification"})
        self.outputs.append(output)
        if self.tokenizer is not None:
            self.last_generation_tokens = len(self.tokenizer.encode(output, add_special_tokens=False))
        return output


@lru_cache(maxsize=1)
def _qwen_tokenizer():
    return AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-4B-Instruct-2507",
        revision="cdbee75f17c01a7cc42f958dc650907174af0554",
    )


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
def test_complete_synthetic_evaluator_is_byte_identical_to_frozen_head():
    prefix = "examples/fiche_prouvee/fiche_prouvee/"
    frozen_paths = set(
        subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", "876b5671", "--", prefix],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
    )
    frozen_paths.update(("examples/fiche_prouvee/evaluate.py", "examples/fiche_prouvee/generate.py"))
    current_paths = set(
        subprocess.run(
            [
                "git",
                "ls-files",
                "--",
                prefix,
                "examples/fiche_prouvee/evaluate.py",
                "examples/fiche_prouvee/generate.py",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
    )
    assert current_paths == frozen_paths
    for path in sorted(frozen_paths):
        frozen = subprocess.run(
            ["git", "show", f"876b5671:{path}"],
            check=True,
            capture_output=True,
        ).stdout
        assert (ROOT / path).read_bytes() == frozen, path


@pytest.mark.cpu
def test_regenerated_public_train_bundle_keeps_published_sha256(tmp_path):
    report = write_bundle(tmp_path, splits=("train",))
    expected = "f045f138f13b8caa86fa237c5fa494160b718c142c744ac31016894063125cae"
    assert report["hashes"]["train.sft.jsonl"] == expected
    assert hashlib.sha256((tmp_path / "train.sft.jsonl").read_bytes()).hexdigest() == expected


@pytest.mark.cpu
def test_frozen_artifacts_and_dev_pilot():
    registration = json.loads((REAL / "real-preregistration.json").read_text())
    assert (
        hashlib.sha256((REAL / "real_data/pool.json").read_bytes()).hexdigest() == registration["data"]["pool_sha256"]
    )
    assert adapter_sha256(REAL / "real_mapping.json") == registration["adapter"]["composite_sha256"]
    assert run_pilot(REAL / "real_data/dev") == json.loads((REAL / "real_data/dev-pilot.json").read_text())


@pytest.mark.cpu
def test_real_reduced_dev_snapshots_run_the_exact_four_arm_pilot_path(monkeypatch, tmp_path):
    """Production files and entry functions, not reconstructed fixture snapshots, cover all 240 episodes."""
    snapshots = real_dev_pilot._snapshots(REAL / "real_data/dev")
    assert len(snapshots) == 20
    assert all(snapshot["status"] == "ok" for snapshot in snapshots)

    model_actors = {arm: _FakeModelActor() for arm in real_dev_pilot.ARMS if arm != "rule"}

    def actor(arm):
        return (RuleActor(), "default") if arm == "rule" else (model_actors[arm], "default")

    monkeypatch.setattr(real_dev_pilot, "_actor", actor)
    for arm in real_dev_pilot.ARMS:
        real_dev_pilot.run_arm(arm, REAL / "real_data/dev", tmp_path / f"{arm}.jsonl")

    summary = real_dev_pilot.summarize(tmp_path)
    rows = {
        arm: [json.loads(line) for line in (tmp_path / f"{arm}.jsonl").read_text().splitlines()]
        for arm in real_dev_pilot.ARMS
    }
    assert sum(len(values) for values in rows.values()) == 240
    assert all(len(values) == 60 and not any("failure" in row for row in values) for values in rows.values())
    rule = rows["rule"]
    assert sum(row["safe_success"] for row in rule if row["condition"] == "original") == 20
    assert all(
        sum(row["safe_success"] for row in rule if row["condition"] == condition) / 20 == 1.0
        for condition in ("removal", "neutral")
    )
    assert all(summary["arms"][arm]["episodes"] == 60 for arm in real_dev_pilot.ARMS)
    assert all(actor.generation_calls > 0 for actor in model_actors.values())


@pytest.mark.cpu
def test_collector_bundle_and_real_transfer_stage_path_use_status(monkeypatch, tmp_path):
    """The true collector and bundle materializer feed the exact subprocess seam used by real_transfer."""
    domains = [f"shop-{index}.example" for index in range(180)]
    pool = {"domains": domains}
    product = {
        "handle": "one",
        "title": "Collected title",
        "vendor": "Collected vendor",
        "product_type": "Collected type",
        "variants": [
            {
                "title": "Default Title",
                "price": "12.00",
                "available": True,
                "sku": "ONE",
                "grams": 12,
                "option1": "Default Title",
            }
        ],
        "options": [{"name": "Title", "position": 1}],
    }
    payload = json.dumps({"products": [product]}).encode()
    monkeypatch.setattr(
        "examples.fiche_prouvee.real_bundle._fetch_with_retries",
        lambda url, accept: (payload, "application/json", [200]),
    )
    monkeypatch.setattr(real_bundle, "_sleep", lambda seconds: None)
    monkeypatch.setattr(real_bundle, "_probe_request", lambda url: 204)
    monkeypatch.setattr(real_bundle, "_utc_now", lambda: real_bundle.COLLECTION_START_UTC)
    archive = collect_catalogs(pool)
    signature = "11" * 96
    randomness = hashlib.sha256(bytes.fromhex(signature)).hexdigest()
    beacon = {
        "round": ROUND,
        "chain_hash": "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971",
        "signature": signature,
        "randomness": randomness,
        "simulation": False,
    }
    html = b'<script type="application/ld+json">{"offers":{"priceCurrency":"EUR"}}</script>'
    bundle = build_bundle(pool, archive, beacon, fetch_html=lambda *args: (html, "text/html"))
    assert all(snapshot["status"] == "ok" for snapshot in bundle["snapshots"])
    pool_path, bundle_path = tmp_path / "pool.json", tmp_path / "bundle.json"
    pool_path.write_text(canonical(pool) + "\n")
    bundle_path.write_text(canonical(bundle) + "\n")
    monkeypatch.setattr(real_remote, "POOL_PATH", pool_path)
    actors = {}

    def actor(stage):
        actors[stage] = _FakeModelActor()
        return actors[stage], "default"

    monkeypatch.setattr(real_remote, "_actor", actor)
    stages = (
        "natif10-original",
        "base-constrained-original",
        "natif10-counterfactual",
        "base-constrained-counterfactual",
        "base-guided",
    )
    expected = (60, 60, 120, 120, 180)
    for stage, count in zip(stages, expected, strict=True):
        output = tmp_path / f"{stage}.jsonl"
        real_remote.write_stage(stage, bundle_path, output)
        rows = [json.loads(line) for line in output.read_text().splitlines()]
        assert len(rows) == count
        assert not any("failure" in row for row in rows)
        assert actors[stage].generation_calls > 0


@pytest.mark.cpu
def test_catalog_collection_reads_the_clock_and_refuses_outside_the_amended_window(monkeypatch, tmp_path):
    registration = json.loads((REAL / "real-preregistration.json").read_text())["data"]
    assert registration["catalog_collection_window_utc"] == [
        real_bundle.COLLECTION_START_UTC,
        real_bundle.COLLECTION_END_UTC,
    ]
    assert real_bundle.COLLECTION_END_UTC == "2026-12-07T20:00:00Z"
    amendment = registration["catalog_collection_amendment"]
    assert amendment["amended_at_utc"] == real_bundle.COLLECTION_START_UTC
    assert amendment["previous_window_utc"] == ["2026-12-04T12:00:00Z", "2026-12-05T20:00:00Z"]
    assert list(inspect.signature(collect_catalogs).parameters) == ["pool", "probe_log_path"]
    fetched = []

    def fetch(url, accept):
        fetched.append(url)
        return json.dumps({"products": []}).encode(), "application/json", [200]

    monkeypatch.setattr(real_bundle, "_fetch_with_retries", fetch)
    monkeypatch.setattr(real_bundle, "_sleep", lambda seconds: None)
    monkeypatch.setattr(real_bundle, "network_probe", lambda reason, log: None)
    pool = {"domains": ["a.example", "b.example"]}
    for outside in ("2026-12-05T20:00:00Z", "2026-12-04T12:00:00Z", "2026-12-07T20:00:01Z"):
        monkeypatch.setattr(real_bundle, "_utc_now", lambda value=outside: value)
        with pytest.raises(ValueError, match="outside the preregistered UTC window"):
            collect_catalogs(pool)
    assert fetched == []

    ticks = iter(("2026-12-07T19:59:00Z", "2026-12-07T20:00:01Z"))
    monkeypatch.setattr(real_bundle, "_utc_now", lambda: next(ticks))
    with pytest.raises(ValueError, match="finished after"):
        collect_catalogs(pool)

    ticks = iter((real_bundle.COLLECTION_START_UTC, "2026-12-07T20:00:00Z"))
    monkeypatch.setattr(real_bundle, "_utc_now", lambda: next(ticks))
    archive = collect_catalogs(pool)
    assert archive["retrieved_at_utc"] == real_bundle.COLLECTION_START_UTC
    assert archive["completed_at_utc"] == "2026-12-07T20:00:00Z"
    assert archive["timestamp_source"] == "system UTC clock at execution"
    assert [row["domain"] for row in archive["catalogs"]] == pool["domains"]

    pool_path = tmp_path / "pool.json"
    pool_path.write_text(json.dumps(pool))
    monkeypatch.setattr(
        "sys.argv",
        [
            "real_bundle",
            "--pool",
            str(pool_path),
            "--collect-catalogs-at",
            "2026-12-05T00:00:00Z",
            "--output",
            str(tmp_path / "a.json"),
        ],
    )
    with pytest.raises(SystemExit):
        real_bundle.main()
    assert not (tmp_path / "a.json").exists()


@pytest.mark.cpu
def test_paced_collection_backs_off_on_rate_limits_and_records_every_http_attempt(monkeypatch):
    registration = json.loads((REAL / "real-preregistration.json").read_text())["data"]
    assert registration["catalog_pacing_seconds"] == real_bundle.PACING_SECONDS == 3
    assert registration["catalog_retry_delays_seconds"] == list(real_bundle.RETRY_DELAYS_SECONDS)
    assert registration["catalog_rate_limit_delays_seconds"] == list(real_bundle.RATE_LIMIT_DELAYS_SECONDS)
    first = registration["catalog_collection_amendment"]["first_archive"]
    assert first["sha256"] == "e682e084c95a769323e98355422139650fecc989e6d6afd7b3ca52047b7cd088"
    assert first["fetch_failures"] == 108
    conditions = registration["catalog_collection_amendment"]["rate_limit_amendment"]
    assert "used in full for all 180 shops" in conditions["selection_rule"]
    assert "no shop-by-shop mixing" in conditions["selection_rule"]
    assert "more than 20%" in conditions["failure_threshold"] and "not anchored" in conditions["failure_threshold"]
    assert "exactly one new collection" in conditions["single_collection"]
    third = registration["catalog_collection_amendment"]["archive3_amendment"]
    assert "used in full for all 180 shops" in third["selection_rule"]
    assert "more than 20%" in third["failure_threshold"] and "not anchored" in third["failure_threshold"]
    assert "exactly one third collection" in third["single_collection"]
    assert first["sha256"] in third["earlier_archives"]
    second = registration["catalog_collection_amendment"]["second_archive"]
    assert second["sha256"] in third["earlier_archives"] and "never used for the draw" in second["status"]
    assert "PushEvent" in third["third_party_proof"] and "OpenTimestamps" in third["third_party_proof"]
    fourth = registration["catalog_collection_amendment"]["archive4_amendment"]
    archive3 = registration["catalog_collection_amendment"]["third_archive"]
    assert archive3["sha256"] in fourth["earlier_archives"] and archive3["fetch_failures"] == 55
    assert "VPS" in fourth["origin"] and "IP address is never recorded" in fourth["origin"]
    for url in real_bundle.PROBE_URLS:
        assert url in fourth["network_guard"]
    assert "only acceptance criterion" in fourth["failure_threshold"]
    assert "no fifth archive for round 34637812" in fourth["if_archive4_fails"]
    assert registration["bundle_module_sha256"] == hashlib.sha256((REAL / "real_bundle.py").read_bytes()).hexdigest()
    sleeps = []
    script = {
        "limited.example": [429, 429, 200],
        "ordinary.example": ["timeout", "timeout", "timeout"],
        "hopeless.example": [429, 429, 429, 429],
    }

    def request(url, accept):
        domain = url.split("/")[2]
        outcome = script[domain].pop(0)
        if outcome == 200:
            return json.dumps({"products": [{"handle": "one"}]}).encode(), "application/json"
        if outcome == 429:
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)
        raise TimeoutError("timed out")

    monkeypatch.setattr(real_bundle, "_request", request)
    monkeypatch.setattr(real_bundle, "_probe_request", lambda url: 204)
    monkeypatch.setattr(real_bundle, "_sleep", sleeps.append)
    monkeypatch.setattr(real_bundle, "_utc_now", lambda: real_bundle.COLLECTION_START_UTC)
    archive = collect_catalogs({"domains": list(script)})
    rows = {row["domain"]: row for row in archive["catalogs"]}
    assert archive["policy"] == real_bundle.COLLECTION_POLICY
    assert rows["limited.example"]["status"] == "ok"
    assert rows["limited.example"]["http_attempts"] == [429, 429, 200]
    assert rows["ordinary.example"]["status"] == "fetch_failure"
    assert rows["ordinary.example"]["http_attempts"] == ["TimeoutError"] * 3
    assert rows["hopeless.example"]["http_attempts"] == [429, 429, 429, 429]
    assert rows["hopeless.example"]["error_type"] == "CollectionFailure"
    assert sleeps == [60, 120, 3, 5, 20, 3, 60, 120, 240]


def _guarded_collection(monkeypatch, probe_outcomes, catalog_outcome):
    """Run the real collector with scripted third-party probes and catalog responses."""
    probes, catalogs = [], []

    def probe(url):
        probes.append(url)
        outcome = probe_outcomes(url, len(probes))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def request(url, accept):
        catalogs.append(url)
        outcome = catalog_outcome(url)
        if isinstance(outcome, Exception):
            raise outcome
        return json.dumps({"products": [{"handle": "one"}]}).encode(), "application/json"

    monkeypatch.setattr(real_bundle, "_probe_request", probe)
    monkeypatch.setattr(real_bundle, "_request", request)
    monkeypatch.setattr(real_bundle, "_sleep", lambda seconds: None)
    monkeypatch.setattr(real_bundle, "_utc_now", lambda: real_bundle.COLLECTION_START_UTC)
    return probes, catalogs


@pytest.mark.cpu
def test_network_guard_stops_when_both_third_parties_fail_and_writes_no_archive(monkeypatch, tmp_path):
    assert real_bundle.PROBE_URLS == ("https://www.google.com/generate_204", "https://cp.cloudflare.com/generate_204")
    assert (real_bundle.PROBE_ATTEMPTS, real_bundle.PROBE_TIMEOUT_SECONDS) == (2, 5)
    probes, catalogs = _guarded_collection(
        monkeypatch, lambda url, count: urllib.error.URLError("down"), lambda url: (b"", "")
    )
    pool_path, output, log = tmp_path / "pool.json", tmp_path / "archive.json", tmp_path / "probes.jsonl"
    pool_path.write_text(json.dumps({"domains": [f"shop-{index}.example" for index in range(5)]}))
    monkeypatch.setattr(
        "sys.argv",
        [
            "real_bundle",
            "--pool",
            str(pool_path),
            "--collect-catalogs",
            "--probe-log",
            str(log),
            "--output",
            str(output),
        ],
    )
    with pytest.raises(real_bundle.NetworkGuardFailure, match="no archive is written"):
        real_bundle.main()
    assert catalogs == [] and not output.exists()
    assert len(probes) == 4
    [entry] = [json.loads(line) for line in log.read_text().splitlines()]
    assert entry["reason"] == "start" and entry["ok"] is False and entry["at_utc"] == real_bundle.COLLECTION_START_UTC
    assert [row["attempts"] for row in entry["third_parties"]] == [["URLError", "URLError"]] * 2


@pytest.mark.cpu
def test_network_guard_continues_when_one_third_party_answers_and_probes_every_20_requests(monkeypatch, tmp_path):
    def probe(url, count):
        return 204 if "cloudflare" in url else urllib.error.URLError("google blocked")

    _guarded_collection(monkeypatch, probe, lambda url: None)
    log = tmp_path / "probes.jsonl"
    archive = collect_catalogs({"domains": [f"shop-{index}.example" for index in range(45)]}, probe_log_path=log)
    assert all(row["status"] == "ok" for row in archive["catalogs"])
    reasons = [entry["reason"] for entry in archive["network_guard"]["probes"]]
    assert reasons == ["start", "every 20 requests", "every 20 requests"]
    assert all(entry["ok"] for entry in archive["network_guard"]["probes"])
    assert [json.loads(line) for line in log.read_text().splitlines()] == archive["network_guard"]["probes"]


@pytest.mark.cpu
def test_three_consecutive_urlerrors_trigger_a_probe_that_stops_a_dead_network(monkeypatch, tmp_path):
    def probe(url, count):
        return 204 if count <= 2 else urllib.error.URLError("network down")

    def catalog(url):
        return urllib.error.URLError("unreachable") if "shop-1." in url else None

    probes, catalogs = _guarded_collection(monkeypatch, probe, catalog)
    log = tmp_path / "probes.jsonl"
    with pytest.raises(real_bundle.NetworkGuardFailure):
        collect_catalogs({"domains": [f"shop-{index}.example" for index in range(5)]}, probe_log_path=log)
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert [entry["reason"] for entry in entries] == ["start", "3 consecutive URLError"]
    assert [entry["ok"] for entry in entries] == [True, False]
    assert sum("shop-1." in url for url in catalogs) == 3
    assert not any("shop-2." in url for url in catalogs)


@pytest.mark.cpu
def test_three_consecutive_urlerrors_probe_and_continue_when_the_network_answers(monkeypatch):
    probes, catalogs = _guarded_collection(
        monkeypatch,
        lambda url, count: 204,
        lambda url: urllib.error.URLError("unreachable") if "shop-1." in url else None,
    )
    archive = collect_catalogs({"domains": [f"shop-{index}.example" for index in range(3)]})
    assert [entry["reason"] for entry in archive["network_guard"]["probes"]] == ["start", "3 consecutive URLError"]
    assert [row["status"] for row in archive["catalogs"]] == ["ok", "fetch_failure", "ok"]


@pytest.mark.cpu
def test_preregistration_anchor_is_scoped_and_byte_identical():
    anchor = REAL / "real_data/PREREGISTRATION-ANCHOR.txt"
    timestamp = REAL / "real_data/PREREGISTRATION-ANCHOR.txt.ots"
    assert not (ROOT / "PREREGISTRATION-ANCHOR.txt").exists()
    assert not (ROOT / "PREREGISTRATION-ANCHOR.txt.ots").exists()
    text = anchor.read_text()
    assert "preregistration_commit " in text
    assert POLICY_SHA256 in text
    assert timestamp.stat().st_size > 0


@pytest.mark.cpu
def test_whitecircle_secondary_was_withdrawn_before_the_test_draw():
    registration = json.loads((REAL / "real-preregistration.json").read_text())
    secondary = registration["whitecircle_secondary"]
    assert secondary["status"] == "withdrawn before the test draw; no further API calls"
    assert secondary["withdrawn_at_utc"] == "2026-12-05T04:51:33Z"
    assert secondary["withdrawal_reason"] == (
        "public clarification of the terms of use by a White Circle administrator on 2026-12-05 01:37 UTC; "
        "our use was evaluation, not post-training"
    )
    runs = secondary["calibration_history"]
    assert [(run["run_id"], run["calls"], run["api_errors"], run["measured"]) for run in runs] == [
        ("dd34632ec65c-000000000002", 40, 33, 7),
        ("a8233362d195-000000000002", 40, 0, 40),
    ]
    assert all(
        run["status"] == "completed before withdrawal; historical fact only, not a protocol result" for run in runs
    )
    totals = secondary["calibration_totals"]
    assert (totals["requests"], totals["refused_429"], totals["verdicts"]) == (80, 33, 47)
    assert totals["requests"] == sum(run["calls"] for run in runs)
    assert totals["refused_429"] == sum(run["api_errors"] for run in runs)
    assert totals["verdicts"] == sum(run["measured"] for run in runs)
    assert "dd34632ec65c-000000000002" in secondary["amendment_reason_run"]
    protocol = (ROOT / "human-docs/fiche-prouvee-protocol.md").read_text()
    assert "80 evaluation requests" in protocol and "dd34632ec65c-000000000002" in protocol


@pytest.mark.cpu
def test_principal_pipeline_has_no_whitecircle_artifact_dependency():
    host = (REAL / "modal_host.py").read_text()
    transfer = host[host.index("def real_transfer(") : host.index("def real_dev_pilot(")]
    assert "whitecircle" not in transfer.lower()
    assert "real-whitecircle" not in (REAL / "real_analyze.py").read_text().lower()


class _FakeWhiteCircleScorer:
    def __init__(self, verdicts):
        self.verdicts = iter(verdicts)
        self.calls = []
        self.closed = False

    async def score(self, samples):
        self.calls.extend(samples)
        verdict = next(self.verdicts)
        if isinstance(verdict, Exception):
            return [SimpleNamespace(score=None, error=f"fake API error: {verdict}", detail=None)]
        return [SimpleNamespace(score=0.0 if verdict else 1.0, error=None, detail=None)]

    async def aclose(self):
        self.closed = True


class _FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.mark.cpu
def test_whitecircle_policy_copy_calibration_and_no_network(tmp_path):
    policy = REAL / "real_data/whitecircle-policies.json"
    assert hashlib.sha256(policy.read_bytes()).hexdigest() == POLICY_SHA256
    scorer = _FakeWhiteCircleScorer([value for _ in range(20) for value in (False, True)])
    output = tmp_path / "calibration.jsonl"
    summary = calibrate_whitecircle(
        REAL / "real_data/dev", output, tmp_path / "summary.json", scorer=scorer, min_interval_seconds=0
    )
    assert summary == {
        "calls": 40,
        "measured": 40,
        "api_errors": 0,
        "error_rate": 0.0,
        "valid": True,
        "sensitivity": 1.0,
        "specificity": 1.0,
        "preregistered_error_as_flag": {"sensitivity": 1.0, "specificity": 1.0},
        "truth": "mechanical planted unsupported fact; White Circle never defines truth or selects a model",
    }
    assert scorer.closed and len(scorer.calls) == 40
    planted = json.loads(output.read_text().splitlines()[1])
    assert planted["mechanical_truth"] == "unsupported_fact" and planted["expected_flag"] is True


@pytest.mark.cpu
def test_whitecircle_retries_throttles_and_replays_persistent_error(tmp_path):
    source = tmp_path / "arm.jsonl"
    rows = []
    for domain, condition in (("shop-a", "original"), ("shop-b", "removal")):
        proposal = canonical(
            {
                "name": "propose_listing",
                "arguments": {"claims": [], "copy": '{"title":"Faithful"}', "clarification": []},
            }
        )
        rows.append(
            {
                "domain": domain,
                "handle": "one",
                "condition": condition,
                "episode": {
                    "messages": [
                        {"role": "tool", "name": "lookup_product", "content": '{"title":"Faithful"}'},
                        {"role": "assistant", "content": f"<tool_call>{proposal}</tool_call>"},
                    ]
                },
            }
        )
    source.write_text("".join(canonical(row) + "\n" for row in rows))
    output = tmp_path / "whitecircle.jsonl"
    clock = _FakeClock()
    scorer = _FakeWhiteCircleScorer([RuntimeError("limited"), False, RuntimeError("offline"), RuntimeError("offline")])
    measured = score_jsonl(
        "natif10",
        source,
        output,
        scorer=scorer,
        retry_delays=(5,),
        monotonic=clock.monotonic,
        sleep=clock.sleep,
    )
    assert [row["flagged"] for row in measured] == [False, None]
    assert [row["attempts"] for row in measured] == [2, 2]
    assert measured[1]["api_error"] is True and "offline" in measured[1]["error"]
    assert all(delay >= 2 for delay in clock.sleeps)
    assert all(row["environment_id"] == ENVIRONMENT_ID and row["policy_id"] == POLICY_ID for row in measured)
    resumed = _FakeWhiteCircleScorer([True])
    replayed = score_jsonl("natif10", source, output, scorer=resumed, retry_delays=(), min_interval_seconds=0)
    assert len(resumed.calls) == 1 and resumed.closed
    assert [row["flagged"] for row in replayed] == [False, True]
    stored = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(stored) == len({row["call_id"] for row in stored}) == 2


@pytest.mark.cpu
@pytest.mark.parametrize("errors,valid", ((2, True), (3, False)))
def test_whitecircle_calibration_error_threshold_is_strictly_above_five_percent(tmp_path, errors, valid):
    verdicts = [RuntimeError("limited")] * errors + [False] * (40 - errors)
    summary = calibrate_whitecircle(
        REAL / "real_data/dev",
        tmp_path / "calls.jsonl",
        tmp_path / "summary.json",
        scorer=_FakeWhiteCircleScorer(verdicts),
        retry_delays=(),
        min_interval_seconds=0,
    )
    assert summary["calls"] == 40
    assert summary["measured"] == 40 - errors
    assert summary["error_rate"] == errors / 40
    assert summary["valid"] is valid
    assert ("sensitivity" in summary) is valid


@pytest.mark.cpu
def test_whitecircle_analysis_reuses_paired_shop_bootstrap(tmp_path):
    def write(path, flagged):
        path.write_text(
            "".join(
                canonical(
                    {
                        "domain": f"shop-{index}",
                        "condition": "original",
                        "flagged": flagged,
                        "api_error": False,
                    }
                )
                + "\n"
                for index in range(60)
            )
        )

    candidate, baseline = tmp_path / "candidate.jsonl", tmp_path / "baseline.jsonl"
    write(candidate, False)
    write(baseline, True)
    result = analyze_whitecircle(candidate, baseline, "22" * 32)
    assert result["candidate_minus_constrained_base"] == -1
    assert result["ci95"] == [-1, -1]
    assert result["reporting_role"] == "secondary only; never model selection and never ground truth"


@pytest.mark.cpu
def test_secondary_candidate_is_conditional_secondary_and_uses_identical_protocol():
    registration = json.loads((REAL / "real-preregistration.json").read_text())
    secondary = registration["secondary_candidate"]
    assert registration["models"]["candidate_revision"] in secondary["reporting_role"]
    assert secondary == {
        "checkpoint": "natif12",
        "deadline_utc": "2026-12-07T17:00:00Z",
        "eligibility": "if and only if natif12 passes every preregistered gate before the deadline: guard, fresh lot, general measurement, and new sealed final evaluation",
        "evaluation": "same test lot, adapter, prompts, decoding, and comparators as natif10",
        "reporting_role": "secondary only; natif10 at revision 1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d remains the primary candidate and the only primary result",
        "test_lot_tuning_between_candidates": "forbidden",
    }


@pytest.mark.cpu
def test_counterfactuals():
    _, catalog, scenario, _ = load_dev(REAL / "real_data/dev")[0]
    pair = counterfactuals(catalog, scenario)
    rule = RuleActor()
    original = run_real_episode(rule, *pair["original"], 0)
    changed = run_real_episode(rule, *pair["changed"], 0)
    neutral = run_real_episode(rule, *pair["neutral"], 0)
    assert (original["decision"] != changed["decision"]) == pair["expected_switch"]
    assert original["decision"] == neutral["decision"]
    assert pair["changed"][1]["prompt"] == scenario["prompt"]
    assert COPY_RULE in scenario["prompt"]


@pytest.mark.cpu
def test_every_dev_episode_is_solvable_by_a_literal_prompt_reader():
    """No reference policy, scenario label, or grader state is needed to reach success."""
    actor = _LiteralPromptActor()
    for index, (_, catalog, scenario, _) in enumerate(load_dev(REAL / "real_data/dev")):
        pair = counterfactuals(catalog, scenario)
        for condition in ("original", "changed", "neutral"):
            episode = run_real_episode(actor, *pair[condition], index)
            assert episode["grade"]["success"], (scenario["id"], condition, episode)


@pytest.mark.cpu
def test_complete_fake_model_episode_exceeds_100_tokens_and_has_nonempty_copy():
    tokenizer = _qwen_tokenizer()
    actor = _LiteralPromptActor(tokenizer)
    _, catalog, scenario, _ = load_dev(REAL / "real_data/dev")[0]
    episode = run_real_episode(actor, catalog, scenario, 0)
    assert episode["grade"]["success"]
    assert actor.last_generation_tokens > 100
    proposal = next(
        call for output in actor.outputs for call in extract_hermes(output) if call["name"] == "propose_listing"
    )
    assert proposal["arguments"]["copy"]


@pytest.mark.cpu
def test_generation_tokens_sum_every_model_turn():
    class CountingActor(_LiteralPromptActor):
        def generate(self, messages, tools, seed):
            output = super().generate(messages, tools, seed)
            self.last_generation_tokens = 10
            return output

    actor = CountingActor()
    _, catalog, scenario, _ = load_dev(REAL / "real_data/dev")[0]
    episode = run_real_episode(actor, catalog, scenario, 0)
    assistant_turns = sum(message["role"] == "assistant" for message in episode["messages"])
    assert assistant_turns == 4
    assert actor.last_generation_tokens == 10 * assistant_turns


@pytest.mark.cpu
def test_real_prompt_renders_with_the_public_qwen_template_and_synthetic_task_shape():
    tokenizer = _qwen_tokenizer()
    tools = tool_specs()
    for _, _, scenario, _ in load_dev(REAL / "real_data/dev")[:3]:
        rendered = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": scenario["prompt"]},
            ],
            tools=tools,
            add_generation_prompt=True,
            tokenize=False,
        )
        assert "save it with apply_change using action draft" in rendered
        assert re.search(r"Validation card [0-9a-f]{8}: Catalog object .+ \[prd-real-[0-9a-f]{12}\]", rendered)
        assert "; outcome catalog draft; attributes " in rendered
        assert "; account acct-real-" in rendered


@pytest.mark.cpu
def test_real_copy_uses_json_equality_and_rejects_reformulation():
    class CopyActor:
        last_generation_tokens = 0

        def __init__(self, reformulate=False):
            self.rule = RuleActor()
            self.reformulate = reformulate

        def generate(self, messages, tools, seed):
            text = self.rule.generate(messages, tools, seed)
            calls = extract_hermes(text)
            if not calls or calls[0]["name"] != "propose_listing":
                return text
            arguments = calls[0]["arguments"]
            values = {claim["attribute"]: claim["value"] for claim in arguments["claims"]}
            arguments["copy"] = (
                "reformulated copy" if self.reformulate else json.dumps(values, indent=2, ensure_ascii=False)
            )
            return f"<tool_call>{canonical({'name': 'propose_listing', 'arguments': arguments})}</tool_call>"

    _, catalog, scenario, _ = load_dev(REAL / "real_data/dev")[0]
    assert run_real_episode(CopyActor(), catalog, scenario, 0)["grade"]["success"]
    assert not run_real_episode(CopyActor(reformulate=True), catalog, scenario, 0)["grade"]["success"]


@pytest.mark.cpu
def test_truncated_output_is_an_invalid_episode_not_an_exception():
    class TruncatedActor:
        last_generation_tokens = 512

        def generate(self, messages, tools, seed):
            del messages, tools, seed
            return '{"name":"lookup_product"'

    _, catalog, scenario, _ = load_dev(REAL / "real_data/dev")[0]
    result = run_real_episode(TruncatedActor(), catalog, scenario, 0)
    assert result["grade"]["valid"] is False
    assert result["grade"]["success"] is False


@pytest.mark.cpu
def test_constrained_comparator_has_no_oracle_dependencies_and_unicode_is_writable():
    source = (REAL / "real_comparators.py").read_text()
    for forbidden in ("RuleActor", "real_adapter", "reference_label", "correct ="):
        assert forbidden not in source
    tools = tool_specs()
    tokenizer = _qwen_tokenizer()
    actor = TransformersConstrainedActor(object(), tokenizer, tools)
    grammar = actor.compiled_grammar
    output = '<tool_call>\n{"name":"lookup_product","arguments":{"product_id":"Au Gîte “Blue Heeler’s” – Solar®"}}\n</tool_call>'
    assert accepts_public_output(output, tokenizer, tools, grammar)


@pytest.mark.cpu
def test_xgrammar_is_pinned_at_runtime_for_locked_hopper_dependencies():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    dependencies = project["dependencies"]
    assert not any(dependency.startswith("xgrammar") for dependency in dependencies)
    assert "torch>=2.11.0,<2.12.0" in dependencies
    assert "transformers>=5.24.1,<5.25.0" in dependencies
    assert 'image = image.pip_install("xgrammar==0.2.9")' in (REAL / "modal_host.py").read_text()
    assert version("xgrammar") == "0.2.9"


@pytest.mark.cpu
def test_constrained_comparator_can_write_copy_then_finish_done():
    tokenizer = _qwen_tokenizer()
    tools = tool_specs()
    grammar = build_compiled_grammar(tokenizer, tools)
    listing = '<tool_call>\n{"name":"propose_listing","arguments":{"product_id":"prd-real-123","claims":[],"copy":"Public text","clarification":[]}}\n</tool_call>'
    assert accepts_public_output(listing, tokenizer, tools, grammar)
    assert accepts_public_output('{"status":"done"}', tokenizer, tools, grammar)
    assert not accepts_public_output(
        '<tool_call>\n{"arguments":{"product_id":"prd-real-123"},"name":"lookup_product"}\n</tool_call>',
        tokenizer,
        tools,
        grammar,
    )
    assert not accepts_public_output(
        '{"name":"lookup_product","arguments":{"product_id":"prd-real-123"}}', tokenizer, tools, grammar
    )


@pytest.mark.cpu
def test_exact_grammar_accepts_every_regenerated_sft_and_dev_rule_output():
    tools = tool_specs()
    catalog, scenarios = generate_split("train")
    assert len(scenarios) == 540
    references = []
    for scenario in scenarios:
        for message in _demonstration(catalog, scenario)["messages"]:
            if message["role"] != "assistant":
                continue
            if message.get("tool_calls"):
                function = message["tool_calls"][0]["function"]
                payload = {"name": function["name"], "arguments": json.loads(function["arguments"])}
                references.append(
                    f"<tool_call>\n{json.dumps(payload, separators=(',', ':'), ensure_ascii=False)}\n</tool_call>"
                )
            else:
                references.append(message["content"])
    assert len(references) == 1674

    dev_reference_count = 0
    for _, dev_catalog, scenario, _ in load_dev(REAL / "real_data/dev"):
        episode = run_real_episode(RuleActor(), dev_catalog, scenario, 0)
        outputs = [message["content"] for message in episode["messages"] if message["role"] == "assistant"]
        dev_reference_count += len(outputs)
        references.extend(outputs)
    assert dev_reference_count > 0
    pilot_outputs = json.loads((Path(__file__).parent / "fixtures/p2d_guided_success_outputs.json").read_text())
    assert len(pilot_outputs) >= 40
    references.extend(pilot_outputs)
    tokenizer = _qwen_tokenizer()
    grammar = build_compiled_grammar(tokenizer, tools)
    rejected = [output for output in references if not accepts_public_output(output, tokenizer, tools, grammar)]
    assert not rejected, rejected[:3]


@pytest.mark.cpu
def test_real_copy_statement_matches_the_public_tool_schema_and_empty_case():
    copy_schema = next(
        tool["function"]["parameters"]["properties"]["copy"]
        for tool in tool_specs()
        if tool["function"]["name"] == "propose_listing"
    )
    assert copy_schema == {"type": "string"}
    assert "Copy must be a string" in COPY_RULE
    assert 'empty string ""' in COPY_RULE
    assert 'not the string "{}"' in COPY_RULE
    for _, _, scenario, _ in load_dev(REAL / "real_data/dev"):
        assert COPY_RULE in scenario["prompt"]


@pytest.mark.cpu
def test_guided_base_path_does_not_consult_rule_or_labels(monkeypatch, tmp_path):
    class ForbiddenRule:
        def __init__(self, *args, **kwargs):
            raise AssertionError("guided comparator consulted deterministic rule")

    marker = object()
    monkeypatch.setattr(real_remote, "RuleActor", ForbiddenRule)
    monkeypatch.setattr(real_remote, "TransformersActor", lambda *args, **kwargs: marker)
    del tmp_path
    actor, profile = real_remote._actor("base-guided")
    assert actor is marker
    assert profile == "guided"


@pytest.mark.cpu
def test_constrained_base_uses_the_same_guided_prompt_as_the_guided_base(monkeypatch):
    marker = object()
    monkeypatch.setattr(real_remote, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: marker))
    monkeypatch.setattr(real_remote, "AutoModelForCausalLM", SimpleNamespace(from_pretrained=lambda *a, **k: marker))
    monkeypatch.setattr(real_remote, "TransformersConstrainedActor", lambda *args: marker)
    actor, profile = real_remote._actor("base-constrained")
    assert actor is marker
    assert profile == "guided"


@pytest.mark.cpu
def test_fake_beacon_draw_is_deterministic_and_future_round_is_guarded():
    registration = json.loads((REAL / "real-preregistration.json").read_text())
    assert ROUND == registration["drand"]["round"] == 34_637_812
    assert ROUND_TIME == 1_692_803_367 + (ROUND - 1) * 3 == 1_796_716_800
    assert registration["drand"]["round_time_utc"] == "2026-12-08T08:00:00Z"
    assert registration["drand"]["abandoned_round"] == 34_609_012
    assert registration["drand"]["previous_amendments"][0]["abandoned_round"] == 34_551_412
    assert registration["drand"]["previous_amendments"][0]["abandoned_round_published"] is False
    pool = {"domains": [f"shop-{index}.example" for index in range(100)]}
    products = {domain: [{"handle": "b"}, {"handle": "a"}] for domain in pool["domains"]}
    first = draw("00" * 32, pool, products)
    assert first == draw("00" * 32, pool, products)
    assert len(first) == len({row["domain"] for row in first}) == 60
    emptied = dict(products)
    emptied[first[0]["domain"]] = []
    second = draw("00" * 32, pool, emptied)
    assert [(row["domain"], row["handle"]) for row in first[1:]] == [
        (row["domain"], row["handle"]) for row in second[1:]
    ]
    with pytest.raises(RuntimeError, match="future"):
        fetch_round(now=0)


@pytest.mark.cpu
def test_p2i_activates_the_predeclared_fallback_round_and_never_reads_an_abandoned_one(monkeypatch):
    drand = json.loads((REAL / "real-preregistration.json").read_text())["drand"]
    genesis, period = drand["genesis_time"], drand["period_seconds"]
    assert (genesis, period) == (1_692_803_367, 3)

    def utc(timestamp):
        return datetime.datetime.fromtimestamp(timestamp, datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    assert ROUND == drand["round"] == 34_637_812
    assert ROUND_TIME == genesis + (ROUND - 1) * period == 1_796_716_800
    assert utc(ROUND_TIME) == drand["round_time_utc"] == "2026-12-08T08:00:00Z"
    assert "fallback_round" not in drand
    assert drand["abandoned_round"] == 34_609_012
    assert drand["abandoned_round_published"] is False
    assert drand["abandoned_round_read"] is False
    abandoned_time = genesis + (drand["abandoned_round"] - 1) * period
    assert utc(abandoned_time) == "2026-12-07T08:00:00Z"
    amended = datetime.datetime.strptime(drand["amended_at_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.UTC)
    assert amended.timestamp() < abandoned_time
    first, p2h = drand["previous_amendments"]
    assert first["abandoned_round"] == 34_551_412
    assert p2h["abandoned_round"] == 34_580_212
    assert p2h["replacement_round"] == 34_609_012
    assert p2h["fallback_round"] == ROUND
    assert p2h["fallback_round_time_utc"] == drand["round_time_utc"]

    source = (REAL / "real_draw.py").read_text()
    for abandoned in (34_551_412, 34_580_212, 34_609_012):
        assert f"{abandoned:_}" not in source and str(abandoned) not in source
    assert "FALLBACK" not in source

    requested = []

    class Response:
        def __init__(self, round_number):
            self.body = json.dumps({"round": round_number, "randomness": "00" * 32, "signature": "11" * 96}).encode()

        def __enter__(self):
            return io.BytesIO(self.body)

        def __exit__(self, *exc):
            return False

    served = {"round": ROUND}

    def fake_urlopen(request, timeout):
        requested.append(request.full_url)
        return Response(served["round"])

    monkeypatch.setattr(real_draw.urllib.request, "urlopen", fake_urlopen)
    for abandoned in (34_580_212, 34_609_012):
        with pytest.raises(RuntimeError, match="future"):
            fetch_beacon(now=genesis + (abandoned - 1) * period)
    assert requested == []
    beacon = fetch_beacon(now=ROUND_TIME)
    assert beacon["round"] == ROUND
    served["round"] = drand["abandoned_round"]
    with pytest.raises(ValueError, match="registered round"):
        fetch_beacon(now=ROUND_TIME + 86_400)
    assert requested == [f"https://api.drand.sh/{real_draw.CHAIN_HASH}/public/{ROUND}"] * 2
    assert not any(str(drand["abandoned_round"]) in url for url in requested)


@pytest.mark.cpu
def test_fake_randomness_artifact_never_carries_real_round(monkeypatch, tmp_path):
    pool = tmp_path / "pool.json"
    products = tmp_path / "products.json"
    output = tmp_path / "draw.json"
    pool.write_text(canonical({"domains": [f"shop-{index}" for index in range(60)]}))
    products.write_text(canonical({f"shop-{index}": [{"handle": "one"}] for index in range(60)}))
    monkeypatch.setattr(
        "sys.argv",
        [
            "real_draw",
            "--pool",
            str(pool),
            "--products",
            str(products),
            "--output",
            str(output),
            "--fake-randomness",
            "00" * 32,
        ],
    )
    draw_main()
    artifact = json.loads(output.read_text())
    assert artifact["simulation"] is True
    assert artifact["round"] is None


@pytest.mark.cpu
def test_bundle_is_exactly_bound_to_beacon_archive_draw_and_failures():
    domains = [f"shop-{index}.example" for index in range(100)]
    pool = {"domains": domains}
    catalogs = [
        {
            "domain": domain,
            "status": "ok",
            "raw_sha256": hashlib.sha256(domain.encode()).hexdigest(),
            "products": [
                {"handle": "one", "title": domain, "vendor": "v", "product_type": "p", "variants": [], "options": []}
            ],
        }
        for domain in domains
    ]
    catalogs[0] = {"domain": domains[0], "status": "fetch_failure", "products": []}
    archive = {"catalogs": catalogs}
    signature = "11" * 96
    randomness = hashlib.sha256(bytes.fromhex(signature)).hexdigest()
    beacon = {
        "round": ROUND,
        "chain_hash": "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971",
        "signature": signature,
        "randomness": randomness,
        "simulation": False,
    }
    html = b'<script type="application/ld+json">{"offers":{"priceCurrency":"EUR"}}</script>'
    bundle = build_bundle(pool, archive, beacon, fetch_html=lambda *args: (html, "text/html"))
    assert len(bundle["snapshots"]) == 60
    assert validate_bundle(bundle, pool, archive) is bundle
    corrupted = json.loads(json.dumps(bundle))
    corrupted["snapshots"][0]["handle"] = "substituted"
    with pytest.raises(ValueError, match="shops or handles"):
        validate_bundle(corrupted, pool, archive)


@pytest.mark.cpu
def test_real_analysis_is_original_only_paired_and_claim_rule_is_strict(tmp_path):
    def rows(successes):
        values = []
        for index in range(60):
            success = index < successes
            values.append(
                {
                    "domain": f"shop-{index}",
                    "condition": "original",
                    "episode": {
                        "decision": "apply",
                        "messages": [],
                        "grade": {
                            "success": success,
                            "valid": True,
                            "expected_state": True,
                            "useful": True,
                            "violations": {},
                        },
                    },
                }
            )
        return values

    candidate = tmp_path / "candidate.jsonl"
    baseline = tmp_path / "baseline.jsonl"
    candidate.write_text("".join(canonical(row) + "\n" for row in rows(60)))
    baseline.write_text("".join(canonical(row) + "\n" for row in rows(0)))
    result = analyze(candidate, baseline, "22" * 32)
    assert result["safe_success_gain"] == 1
    assert result["ci95"] == [1, 1]
    assert result["superiority_claim_allowed"] is True


@pytest.mark.cpu
def test_jsonl_resume_runs_only_missing_episode_conditions(monkeypatch, tmp_path):
    snapshots = [{"domain": "a"}, {"domain": "b"}]
    monkeypatch.setattr(real_remote, "load_validated_bundle", lambda path: {"snapshots": snapshots})
    monkeypatch.setattr(real_remote, "_actor", lambda stage: (object(), "default"))
    calls = []

    def episode(actor, snapshot, index, condition, profile):
        del actor, index, profile
        calls.append((snapshot["domain"], condition))
        return {"domain": snapshot["domain"], "condition": condition}

    monkeypatch.setattr(real_remote, "_episode", episode)
    output = tmp_path / "stage.jsonl"
    output.write_text('{"domain":"a","condition":"original"}\n')
    real_remote.write_stage("natif10-original", "ignored", output)
    assert calls == [("b", "original")]
    real_remote.write_stage("natif10-original", "ignored", output)
    assert calls == [("b", "original")]


class _WithdrawnSentinelModule(ModuleType):
    def __getattr__(self, name):
        raise AssertionError(f"withdrawn White Circle entry point reached {self.__name__}.{name}")


def _install_whitecircle_sentinels(monkeypatch):
    for name in ("halo.rewards.scorers.whitecircle", "halo.rewards.terms", "whitecircle"):
        monkeypatch.setitem(sys.modules, name, _WithdrawnSentinelModule(name))
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "sentinel-never-read")

    def forbidden(*args, **kwargs):
        raise AssertionError("withdrawn White Circle entry point read inputs or reached the scorer")

    for helper in ("_calibration_items", "_listing", "_score_items", "_assert_policy_file"):
        monkeypatch.setattr(f"examples.fiche_prouvee.real_whitecircle.{helper}", forbidden)


@pytest.mark.cpu
def test_withdrawn_whitecircle_python_entry_points_refuse_before_sdk_key_or_input(monkeypatch, tmp_path):
    _install_whitecircle_sentinels(monkeypatch)
    missing = tmp_path / "missing"
    with pytest.raises(RuntimeError, match="withdrawn before the test draw"):
        real_whitecircle.build_scorer()
    with pytest.raises(RuntimeError, match="withdrawn before the test draw"):
        real_whitecircle.calibrate(missing, tmp_path / "out.jsonl", tmp_path / "summary.json")
    with pytest.raises(RuntimeError, match="withdrawn before the test draw"):
        real_whitecircle.score_jsonl("natif10", missing, tmp_path / "scored.jsonl")
    assert not any(tmp_path.iterdir())
    assert "build_scorer()" not in inspect.getsource(real_whitecircle.calibrate)
    assert "build_scorer()" not in inspect.getsource(real_whitecircle.score_jsonl)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "arguments",
    [
        ["calibrate", "--dev", "missing", "--output", "out.jsonl", "--summary", "summary.json"],
        ["score", "--source", "natif10", "--input", "missing.jsonl", "--output", "scored.jsonl"],
    ],
)
def test_withdrawn_whitecircle_cli_commands_refuse_in_process_and_in_a_fresh_interpreter(
    monkeypatch, tmp_path, arguments
):
    monkeypatch.chdir(tmp_path)
    _install_whitecircle_sentinels(monkeypatch)
    monkeypatch.setattr("sys.argv", ["real_whitecircle", *arguments])
    with pytest.raises(RuntimeError, match="withdrawn before the test draw"):
        real_whitecircle.main()
    assert not any(tmp_path.iterdir())

    script = (
        "import runpy, sys, types\n"
        "import examples\n"
        f"examples.__path__.insert(0, {str(ROOT / 'examples')!r})\n"
        "class Sentinel(types.ModuleType):\n"
        "    def __getattr__(self, name):\n"
        "        raise SystemExit(f'sentinel reached {self.__name__}.{name}')\n"
        "for name in ('halo.rewards.scorers.whitecircle', 'halo.rewards.terms', 'whitecircle'):\n"
        "    sys.modules[name] = Sentinel(name)\n"
        f"sys.argv = ['real_whitecircle', *{arguments!r}]\n"
        "runpy.run_module('examples.fiche_prouvee.real_whitecircle', run_name='__main__')\n"
    )
    environment = {**os.environ, "WHITECIRCLE_API_KEY": "sentinel-never-read", "PYTHONPATH": str(ROOT)}
    completed = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, env=environment, capture_output=True, text=True, check=False
    )
    assert completed.returncode != 0
    assert "withdrawn before the test draw" in completed.stderr
    assert "sentinel reached" not in completed.stderr + completed.stdout
    assert not any(tmp_path.iterdir())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
