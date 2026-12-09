import hashlib
import json
import os
import random
import site
import subprocess
import sys
import tarfile
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.fiche_prouvee import general_guard, hf_jobs_host


def test_hf_archive_retains_its_standalone_examples_package_init():
    content = hf_jobs_host.build_archive("a" * 40)
    with tarfile.open(fileobj=BytesIO(content), mode="r:gz") as archive:
        member = archive.getmember("examples/__init__.py")
        assert archive.extractfile(member).read() == hf_jobs_host.ARCHIVE_EXAMPLES_INIT
        package_init = Path("examples/fiche_prouvee/fiche_prouvee/__init__.py")
        assert package_init.as_posix() in archive.getnames()
        assert (package_init.parent.parent / package_init.name).as_posix() not in archive.getnames()


def test_committed_general_guard_samples_are_deterministic():
    specification = json.loads(general_guard.INDICES.read_text())
    assert specification["sample_seed"] == 20_261_205
    for name, size in (("gsm8k", 200), ("bfcl_simple", 100), ("bfcl_irrelevance", 100)):
        item = specification[name]
        assert item["indices"] == sorted(random.Random(20_261_205).sample(range(item["population"]), size))
    assert hashlib.sha256(general_guard.INDICES.read_bytes()).hexdigest() == general_guard.file_sha256(
        general_guard.INDICES
    )
    assert general_guard.file_sha256(general_guard.FRESH_BFCL_INDICES) == general_guard.FRESH_BFCL_INDICES_SHA256


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("work\n#### 1,234", "1234"),
        ("The last number is -2.50", "-2.5"),
        ("no numeric answer", None),
    ],
)
def test_gsm8k_reference_extraction(text, expected):
    assert general_guard.extract_gsm8k_answer(text) == expected


def test_bfcl_published_simple_and_irrelevance_reference_cases():
    function = {
        "name": "calculate_triangle_area",
        "parameters": {
            "type": "dict",
            "properties": {"base": {"type": "integer"}, "height": {"type": "integer"}},
            "required": ["base", "height"],
        },
    }
    answer = [{"calculate_triangle_area": {"base": [10], "height": [5]}}]
    output = '<tool_call>\n{"name":"calculate_triangle_area","arguments":{"base":10,"height":5}}\n</tool_call>'
    assert general_guard.minimal_ast_score([function], answer, output)
    assert not general_guard.minimal_ast_score([function], answer, "I cannot call a relevant tool.")
    assert general_guard.minimal_ast_score([function], [], "I cannot call a relevant tool.")
    assert not general_guard.minimal_ast_score([function], [], output)


def test_ifeval_published_cases_flow_through_official_result_keys(monkeypatch):
    rows = [
        {"key": 1, "prompt": "Do not use commas.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
        {
            "key": 2,
            "prompt": "End with DONE.",
            "instruction_id_list": ["detectable_content:number_placeholders"],
            "kwargs": [{}],
        },
    ]

    def process_results(row, results):
        response = results[0]
        passed = (row["key"] == 1 and "," not in response) or (row["key"] == 2 and response.endswith("DONE"))
        return {"prompt_level_strict_acc": passed, "prompt_level_loose_acc": passed}

    original_import = general_guard.importlib.import_module

    def import_module(name):
        if name == "lm_eval.tasks.ifeval.utils":
            return SimpleNamespace(process_results=process_results)
        return original_import(name)

    monkeypatch.setattr(general_guard.importlib, "import_module", import_module)
    function = {"name": "f", "parameters": {"type": "dict", "properties": {}, "required": []}}
    tasks = {
        "ifeval": rows,
        "gsm8k": [{"answer": "#### 2"}],
        "bfcl_simple": [{"function": [function], "ground_truth": [{"f": {}}]}],
        "bfcl_irrelevance": [{"function": [function]}],
    }
    outputs = {
        "ifeval": ["plain response", "answer DONE"],
        "gsm8k": ["2"],
        "bfcl_simple": ['<tool_call>{"name":"f","arguments":{}}</tool_call>'],
        "bfcl_irrelevance": ["No relevant tool."],
    }
    result = general_guard.score_tasks(tasks, outputs, outputs)
    assert result["ifeval_strict"]["model_acc"] == 1
    assert result["ifeval_loose"]["base_acc"] == 1


def test_paired_result_uses_requested_names_and_exact_mcnemar():
    result = general_guard.paired_result([True, True, False, False], [True, False, True, False])
    assert result["model_acc"] == result["base_acc"] == 0.5
    assert result["paired_difference"] == 0
    assert result["mcnemar_two_sided_p"] == 1


def test_real_scorer_preflight_uses_official_bfcl_and_fixed_references():
    result = general_guard.run_preflight()
    assert result["bfcl_scorer"] == general_guard.BFCL_OFFICIAL
    assert result["bfcl_fallback_reason"] is None
    assert result["references"]["ifeval_strict"] == [True, False]
    assert result["references"]["gsm8k"] == [True, False]
    assert result["references"]["bfcl"] == {
        "valid": True,
        "broken_json": False,
        "unknown_function": False,
        "wrong_argument_type": False,
        "irrelevant": True,
    }


def test_preflight_refuses_non_official_bfcl(monkeypatch):
    monkeypatch.setattr(
        general_guard,
        "_bfcl_backend",
        lambda: (general_guard.BFCL_FALLBACK, None, "official package unavailable"),
    )
    with pytest.raises(RuntimeError, match="official BFCL scorer is required"):
        general_guard.run_preflight()


@pytest.mark.parametrize(
    "response",
    [
        "<tool_call>\n{broken\n</tool_call>",
        '<tool_call>\n{"name":"unknown","arguments":{"x":6,"y":7}}\n</tool_call>',
        '<tool_call>\n{"name":"multiply","arguments":{"x":"six","y":7}}\n</tool_call>',
    ],
)
def test_official_bfcl_bad_output_is_an_item_failure(response):
    fixture = json.loads(general_guard.PREFLIGHT_CASES.read_text())["bfcl"]
    assert not general_guard.official_bfcl_score(fixture["functions"], fixture["possible_answers"], response)


def test_cpu_rescore_reads_persisted_generations_without_model_loading(tmp_path, monkeypatch):
    fixture = json.loads(general_guard.PREFLIGHT_CASES.read_text())
    function = fixture["bfcl"]["functions"][0]
    tasks = {
        "ifeval": [fixture["ifeval"]["row"]],
        "gsm8k": [{"answer": fixture["gsm8k"]["reference"]}],
        "bfcl_simple": [{"function": [function], "ground_truth": fixture["bfcl"]["possible_answers"]}],
        "bfcl_irrelevance": [{"function": [function]}],
    }
    responses = {
        "ifeval": fixture["ifeval"]["responses"][0],
        "gsm8k": fixture["gsm8k"]["responses"][0],
        "bfcl_simple": fixture["bfcl"]["responses"]["valid"],
        "bfcl_irrelevance": fixture["bfcl"]["responses"]["irrelevant"],
    }
    for label in ("model", "base"):
        for task, response in responses.items():
            (tmp_path / f"generations-{label}-{task}.jsonl").write_text(
                json.dumps({"task": task, "index": 0, "response": response}) + "\n"
            )
    (tmp_path / "generation-parity.json").write_text(json.dumps({"verified": True}))
    monkeypatch.setattr(general_guard, "load_tasks", lambda: tasks)
    monkeypatch.setattr(sys, "argv", ["general_guard", "--rescore", str(tmp_path)])
    general_guard.main()
    result = json.loads((tmp_path / "general-guard.json").read_text())
    assert json.loads((tmp_path / "status.json").read_text()) == {
        "stage": "scoring",
        "status": "completed",
    }
    assert result["platform"] == "local-rescore"
    assert result["results"]["bfcl"]["model_acc"] == 1
    assert result["results"]["ifeval_strict"]["model_acc"] == 1
    assert not result["g1_decision"]["natif11_triggered"]


def test_generation_token_caps_and_persistence_interval_are_frozen():
    assert general_guard.MAX_NEW_TOKENS == {
        "ifeval": 1024,
        "gsm8k": 512,
        "bfcl_simple": 256,
        "bfcl_irrelevance": 256,
    }
    assert general_guard.BATCH_SIZE == 32
    assert general_guard.PERSIST_EVERY == 8


def test_complete_generation_tasks_are_reused_without_model_loading(tmp_path):
    tasks = {"ifeval": [{"prompt": "one"}], "gsm8k": [{"question": "two"}]}
    for task in tasks:
        (tmp_path / f"generations-model-{task}.jsonl").write_text(
            json.dumps({"task": task, "index": 0, "response": f"saved-{task}"}) + "\n"
        )
    assert general_guard.generate_tasks("unused", "unused", tasks, tmp_path, "model") == {
        "ifeval": ["saved-ifeval"],
        "gsm8k": ["saved-gsm8k"],
    }


def test_g1_base_reuse_requires_exact_parity_decoding_and_revision(tmp_path):
    tasks = {"ifeval": [{"prompt": "one"}]}
    evidence = {"base": {"template": "same"}, "model": {"template": "same"}}
    result = {
        "generation_parity": evidence,
        "decoding": {
            "do_sample": False,
            "batch_size": 32,
            "max_new_tokens": general_guard.MAX_NEW_TOKENS,
        },
        "models": {
            "base": {"id": general_guard.BASE_MODEL, "revision": general_guard.BASE_REVISION},
        },
        "datasets": {
            "ifeval": {"id": general_guard.IFEVAL_DATASET, "revision": general_guard.IFEVAL_REVISION},
            "gsm8k": {"id": general_guard.GSM8K_DATASET, "revision": general_guard.GSM8K_REVISION},
            "bfcl": {"id": general_guard.BFCL_DATASET, "revision": general_guard.BFCL_REVISION},
        },
        "indices_sha256": general_guard.file_sha256(general_guard.INDICES),
    }
    (tmp_path / "general-guard.json").write_text(json.dumps(result))
    (tmp_path / "generations-base-ifeval.jsonl").write_text(
        json.dumps({"task": "ifeval", "index": 0, "response": "saved"}) + "\n"
    )
    assert general_guard.load_reused_g1_base(tmp_path, tasks, evidence) == {"ifeval": ["saved"]}
    result["decoding"]["batch_size"] = 31
    (tmp_path / "general-guard.json").write_text(json.dumps(result))
    with pytest.raises(RuntimeError, match="generation_parity or decoding differs"):
        general_guard.load_reused_g1_base(tmp_path, tasks, evidence)


@pytest.mark.skipif(
    not os.environ.get("HALO_TEST_NETWORK"),
    reason="set HALO_TEST_NETWORK=1 to install the pinned tqdm-multiprocess wheel",
)
def test_modal_general_guard_paths_survive_tqdm_multiprocess(tmp_path):
    venv = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)], check=True)
    python = venv / "bin/python"
    subprocess.run(
        [str(python), "-m", "pip", "install", "--quiet", "tqdm-multiprocess==0.0.11"],
        check=True,
    )
    venv_site = venv / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    (venv_site / "halo-test-parent.pth").write_text("\n".join(site.getsitepackages()) + "\n")
    source = str(Path("examples").resolve())
    shadowed = subprocess.run(
        [
            str(python),
            "-c",
            "import examples; print(examples.__file__); from examples.fiche_prouvee import general_guard",
        ],
        env={**os.environ, "PYTHONPATH": str(Path.cwd())},
        capture_output=True,
        text=True,
    )
    assert shadowed.returncode == 0, shadowed.stderr
    assert Path(shadowed.stdout.strip()) == Path("examples/__init__.py").resolve()

    modal_source = Path("examples/fiche_prouvee/modal_host.py").read_text()
    assert 'from fiche_prouvee.general_guard import run_preflight' in modal_source
    assert '[sys.executable, "-m", "fiche_prouvee.general_guard"' in modal_source
    assert '"PYTHONPATH": "/workspace/examples"' in modal_source
    assert 'finally:\n        _commit_outputs("general guard")' in modal_source
    imported = subprocess.run(
        [str(python), "-c", "from fiche_prouvee.general_guard import run_preflight; print(run_preflight.__name__)"],
        env={**os.environ, "PYTHONPATH": source},
        check=True,
        capture_output=True,
        text=True,
    )
    assert imported.stdout == "run_preflight\n"
    launched = subprocess.run(
        [str(python), "-m", "fiche_prouvee.general_guard", "--help"],
        env={**os.environ, "PYTHONPATH": source},
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--output-dir" in launched.stdout


def test_g1_decision_includes_mmlu_and_uses_strict_registered_thresholds():
    safe = {"paired_difference": -0.02, "paired_difference_ci95": [-0.05, 0.01]}
    harmful = {"paired_difference": -0.0201, "paired_difference_ci95": [-0.0501, 0.01]}
    results = {"ifeval_strict": safe, "gsm8k_200": safe, "bfcl": harmful}
    decision = general_guard.g1_decision(safe, results)
    assert set(decision["tasks"]) == {"mmlu_500", "ifeval_strict", "gsm8k_200", "bfcl"}
    assert decision["natif11_triggered"]
    assert not decision["tasks"]["mmlu_500"]["triggered"]


def test_natif11_requires_a_matching_mmlu_result(tmp_path):
    with pytest.raises(ValueError, match="--mmlu-result is required"):
        general_guard.load_mmlu_result(None, "candidate", "new-revision")
    path = tmp_path / "mmlu.json"
    path.write_text(
        json.dumps(
            {
                "model": "candidate",
                "model_revision": "new-revision",
                "base_model": general_guard.BASE_MODEL,
                "base_revision": general_guard.BASE_REVISION,
                "accuracy_difference": -0.02,
                "accuracy_difference_ci95": [-0.04, 0.0],
            }
        )
    )
    assert general_guard.load_mmlu_result(path, "candidate", "new-revision") == {
        "accuracy_difference": -0.02,
        "accuracy_difference_ci95": [-0.04, 0.0],
    }


def test_fresh_only_skips_g1_mmlu_and_reuse_and_checks_parity_before_generation(tmp_path, monkeypatch):
    events = []
    tasks = {"bfcl_irrelevance": [{"function": []}]}
    preflight = {"bfcl_scorer": general_guard.BFCL_OFFICIAL}
    monkeypatch.setattr(general_guard, "run_preflight", lambda: preflight)
    monkeypatch.setattr(general_guard, "load_fresh_bfcl_tasks", lambda: tasks)
    monkeypatch.setattr(
        general_guard,
        "_tokenizer_evidence",
        lambda *_args: events.append("parity") or {"verified": True},
    )
    monkeypatch.setattr(
        general_guard,
        "generate_tasks",
        lambda _model, _revision, _tasks, _output, label: events.append(label)
        or {"bfcl_irrelevance": ["No tool needed."]},
    )
    monkeypatch.setattr(
        general_guard,
        "_score_fresh_irrelevance",
        lambda *_args: {
            "paired_difference": 0.0,
            "paired_difference_ci95": [0.0, 0.0],
            "mcnemar_two_sided_p": 1.0,
        },
    )
    for name in ("load_tasks", "load_mmlu_result", "load_reused_g1_base"):
        monkeypatch.setattr(
            general_guard,
            name,
            lambda *_args, forbidden=name: pytest.fail(f"fresh-only called {forbidden}"),
        )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "general_guard",
            "--output-dir",
            str(tmp_path),
            "--model",
            "candidate",
            "--model-revision",
            "revision",
            "--fresh-only",
        ],
    )
    general_guard.main()
    assert events == ["parity", "model-fresh", "base-fresh"]
    result = json.loads((tmp_path / "fresh-bfcl-irrelevance.json").read_text())
    assert result["fresh_bfcl_irrelevance"]["non_inferior"]
    assert result["fresh_bfcl_irrelevance"]["result"]["paired_difference_ci95"] == [0.0, 0.0]
    assert result["fresh_bfcl_irrelevance"]["result"]["mcnemar_two_sided_p"] == 1.0


def test_complete_mode_validates_reused_g1_before_generation(tmp_path, monkeypatch):
    events = []
    tasks = {"ifeval": [{}], "gsm8k": [{}], "bfcl_simple": [{}], "bfcl_irrelevance": [{}]}
    monkeypatch.setattr(general_guard, "run_preflight", lambda: {})
    monkeypatch.setattr(general_guard, "load_mmlu_result", lambda *_args: {})
    monkeypatch.setattr(general_guard, "load_tasks", lambda: tasks)
    monkeypatch.setattr(general_guard, "_tokenizer_evidence", lambda *_args: {})
    monkeypatch.setattr(
        general_guard,
        "load_reused_g1_base",
        lambda *_args: events.append("reuse") or (_ for _ in ()).throw(RuntimeError("reuse checked")),
    )
    monkeypatch.setattr(
        general_guard,
        "generate_tasks",
        lambda *_args: pytest.fail("generation started before G1 reuse validation"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "general_guard",
            "--output-dir",
            str(tmp_path),
            "--reuse-g1-base",
            str(tmp_path / "g1"),
        ],
    )
    with pytest.raises(RuntimeError, match="reuse checked"):
        general_guard.main()
    assert events == ["reuse"]


def test_hf_submission_api_has_no_name_and_uses_unique_bucket_directory(monkeypatch):
    captured = {}
    monkeypatch.setattr(hf_jobs_host, "upload_archive", lambda api, content: "archive-revision")
    monkeypatch.setattr(hf_jobs_host, "HfApi", lambda token: object())

    def run_job(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(id="job", url="url")

    monkeypatch.setattr(hf_jobs_host, "run_job", run_job)
    _, run_id = hf_jobs_host.submit_job("a" * 40, b"archive", "secret")
    assert "name" not in captured
    assert captured["flavor"] == "h200"
    assert captured["timeout"] == "90m"
    command = captured["command"][2]
    assert f"/outputs/general-guard/{run_id}" in command
    assert "'lm-eval[ifeval]==0.4.9.2'" in command
    assert "python3 -m nltk.downloader punkt" in command


def test_hf_submission_reuses_resume_run_directory(monkeypatch):
    captured = {}
    monkeypatch.setattr(hf_jobs_host, "upload_archive", lambda api, content: "archive-revision")
    monkeypatch.setattr(hf_jobs_host, "HfApi", lambda token: object())
    monkeypatch.setattr(
        hf_jobs_host,
        "run_job",
        lambda **kwargs: captured.update(kwargs) or SimpleNamespace(id="job", url="url"),
    )
    resume_run_id = "127ad954be55-012345abcdef"
    _, run_id = hf_jobs_host.submit_job("a" * 40, b"archive", "secret", resume_run_id)
    assert run_id == resume_run_id
    assert f"--output-dir /outputs/general-guard/{resume_run_id}" in captured["command"][2]


@pytest.mark.parametrize(
    "run_id",
    ["", "127ad954be55", "127AD954BE55-012345ABCDEF", "127ad954be55-012345abcdeg", "../0123456789ab"],
)
def test_hf_submission_refuses_invalid_resume_run_id_before_upload(monkeypatch, run_id):
    monkeypatch.setattr(
        hf_jobs_host,
        "upload_archive",
        lambda *args, **kwargs: pytest.fail("invalid run ID reached archive upload"),
    )
    with pytest.raises(ValueError, match="resume_run_id must match"):
        hf_jobs_host.submit_job("a" * 40, b"archive", "secret", run_id)


def test_modal_hf_submission_forwards_resume_run_id():
    source = Path("examples/fiche_prouvee/modal_host.py").read_text()
    assert "def submit_hf_general_guard(resume_run_id=None):" in source
    assert "submit_job(revision, content, token, resume_run_id)" in source


def test_modal_general_guard_exposes_fresh_only_and_strict_resume():
    source = Path("examples/fiche_prouvee/modal_host.py").read_text()
    assert "GENERAL_REGRESSION_TIMEOUT_SECONDS = 1_200" in source
    assert "fresh_only=False" in source
    assert 'command.append("--fresh-only")' in source
    assert "resume_run_id=None" in source
    assert "RUN_ID_PATTERN.fullmatch(resume_run_id)" in source
    assert "run_id = resume_run_id or" in source
    assert source.index('finally:\n        _commit_outputs("general guard")') > source.index("def general_guard(")


def test_general_guard_resumes_a_valid_jsonl_prefix(tmp_path, monkeypatch):
    path = tmp_path / "generations-model-bfcl_irrelevance.jsonl"
    path.write_text(json.dumps({"task": "bfcl_irrelevance", "index": 0, "response": "kept"}) + "\n")
    assert general_guard._load_task_generation_prefix(
        path,
        "bfcl_irrelevance",
        [{"function": []}, {"function": []}],
    ) == ["kept"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
