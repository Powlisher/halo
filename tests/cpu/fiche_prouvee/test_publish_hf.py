"""Offline tests for private Hub publication."""

import inspect
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from huggingface_hub import HfApi

from examples.fiche_prouvee import publish_hf


class FakeApi:
    def __init__(self, repositories=None, tags=None):
        self.calls = []
        self.repositories = dict(repositories or {})
        self.tags = dict(tags or {})

    def whoami(self, *, token=None):
        self.calls.append(("whoami", {"token": token}))
        return {"name": "offline-user"}

    def create_repo(self, repo_id, *, token=None, private=None, repo_type=None, exist_ok=False, **kwargs):
        self.calls.append(
            (
                "create_repo",
                repo_id,
                {"token": token, "private": private, "repo_type": repo_type, "exist_ok": exist_ok, **kwargs},
            )
        )
        self.repositories.setdefault((repo_type, repo_id), private)

    def repo_info(self, repo_id, *, repo_type=None, token=None, **kwargs):
        self.calls.append(("repo_info", repo_id, {"repo_type": repo_type, "token": token, **kwargs}))
        return SimpleNamespace(private=self.repositories[(repo_type, repo_id)])

    def upload_folder(self, *, repo_id, folder_path, repo_type=None, token=None, **kwargs):
        folder = Path(folder_path)
        files = {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()}
        allow_patterns = kwargs.get("allow_patterns")
        sent = files if allow_patterns is None else files.intersection(allow_patterns)
        self.calls.append(
            (
                "upload_folder",
                repo_id,
                repo_type,
                sent,
                {"folder_path": folder_path, "token": token, **kwargs},
            )
        )
        return SimpleNamespace(oid="f" * 40)

    def update_repo_settings(self, repo_id, *, gated=None, private=None, token=None, repo_type=None, **kwargs):
        self.calls.append(
            (
                "update_repo_settings",
                repo_id,
                {"gated": gated, "private": private, "token": token, "repo_type": repo_type, **kwargs},
            )
        )
        self.repositories[(repo_type, repo_id)] = private

    def create_tag(self, repo_id, *, tag, tag_message=None, revision=None, token=None, repo_type=None, exist_ok=False):
        self.calls.append(
            (
                "create_tag",
                repo_id,
                {
                    "tag": tag,
                    "tag_message": tag_message,
                    "revision": revision,
                    "token": token,
                    "repo_type": repo_type,
                    "exist_ok": exist_ok,
                },
            )
        )
        self.tags[(repo_type, repo_id, tag)] = revision

    def list_repo_refs(self, repo_id, *, repo_type=None, token=None):
        self.calls.append(("list_repo_refs", repo_id, {"repo_type": repo_type, "token": token}))
        tags = [
            SimpleNamespace(name=name, target_commit=revision)
            for (kind, repository, name), revision in self.tags.items()
            if (kind, repository) == (repo_type, repo_id)
        ]
        return SimpleNamespace(tags=tags)


@pytest.fixture
def generated_sha(monkeypatch):
    content = b"{}\n"
    digest = __import__("hashlib").sha256(content).hexdigest()

    def write_bundle(output, splits):
        assert splits == ("train",)
        output.mkdir(parents=True)
        (output / "train.sft.jsonl").write_bytes(content)
        (output / "proof.json").write_text("{}\n")
        return {"hashes": {"train.sft.jsonl": digest}}

    monkeypatch.setattr(publish_hf, "write_bundle", write_bundle)
    monkeypatch.setattr(publish_hf, "EXPECTED_DATASET_SHA256", digest)
    return digest


def test_documented_module_command_publishes_dataset_only(monkeypatch):
    called = []
    monkeypatch.setattr(publish_hf, "publish", lambda *args, **kwargs: called.append((args, kwargs)))
    monkeypatch.setattr(sys, "argv", ["publish_hf", "--dataset-repo", "offline-user/fiche-prouvee-sft"])
    publish_hf.main()
    assert called == [
        (
            ("offline-user/fiche-prouvee-sft", None, None),
            {"make_public": False, "run_name": None},
        )
    ]


def test_documented_module_command_is_executable_from_repository_root(tmp_path):
    root = Path(__file__).parents[3]
    (tmp_path / "sitecustomize.py").write_text(
        f"import examples\nexamples.__path__.insert(0, {str(root / 'examples')!r})\n"
    )
    result = subprocess.run(
        [sys.executable, "-m", "examples.fiche_prouvee.publish_hf", "--help"],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
    )
    assert result.returncode == 0, result.stderr
    assert "--model-dir" in result.stdout


def test_dataset_only_is_private_and_never_creates_or_uploads_a_model(generated_sha):
    api = FakeApi()
    result = publish_hf.publish(api=api, token="offline-token")
    assert result["dataset_repo"] == "Powlisher/fiche-prouvee-sft"
    assert result["model_repo"] is None
    assert result["dataset_sha256"] == generated_sha
    assert [call[2]["repo_type"] for call in api.calls if call[0] == "create_repo"] == ["dataset"]
    assert [call[2] for call in api.calls if call[0] == "upload_folder"] == ["dataset"]


def test_default_model_repository_is_powlisher(tmp_path, generated_sha):
    del generated_sha
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"weights")
    (model / "config.json").write_text("{}\n")
    (model / "tokenizer_config.json").write_text('{"chat_template":"template"}\n')
    result = publish_hf.publish(
        model_dir=model,
        run_name="one",
        api=FakeApi(),
        token="offline-token",
    )
    assert result["model_repo"] == "Powlisher/qwen3-4b-fiche-prouvee"
    assert publish_hf.COMPETITION_NAME in (model / "README.md").read_text()


def test_existing_public_or_unknown_visibility_is_refused_before_upload(generated_sha):
    del generated_sha
    repo = "offline-user/fiche-prouvee-sft"
    for visibility in (False, None):
        api = FakeApi({("dataset", repo): visibility})
        with pytest.raises(RuntimeError, match="is not private"):
            publish_hf.publish(dataset_repo=repo, api=api, token="offline-token")
        assert not any(call[0] == "upload_folder" for call in api.calls)


def test_existing_public_model_is_refused_before_any_upload(tmp_path, generated_sha):
    del generated_sha
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"weights")
    (model / "config.json").write_text("{}\n")
    (model / "tokenizer_config.json").write_text('{"chat_template":"template"}\n')
    model_repo = "offline-user/model"
    api = FakeApi({("model", model_repo): False})
    with pytest.raises(RuntimeError, match="model repository .* is not private"):
        publish_hf.publish(
            model_repo=model_repo,
            model_dir=model,
            run_name="one",
            api=api,
            token="offline-token",
        )
    assert not any(call[0] == "upload_folder" for call in api.calls)


def test_existing_run_tag_is_refused_before_any_upload(tmp_path, generated_sha):
    del generated_sha
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"weights")
    (model / "config.json").write_text("{}\n")
    (model / "tokenizer_config.json").write_text('{"chat_template":"template"}\n')
    repo = "offline-user/model"
    api = FakeApi(tags={("model", repo, "run-one"): "a" * 40})

    with pytest.raises(FileExistsError, match="run-one.*already exists"):
        publish_hf.publish(model_repo=repo, model_dir=model, run_name="one", api=api, token="offline-token")

    assert not any(call[0] == "upload_folder" for call in api.calls)


def test_model_upload_uses_allowlist_creates_run_tag_and_can_make_public(tmp_path, generated_sha):
    del generated_sha
    model = tmp_path / "model"
    model.mkdir()
    for name in (
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "README.md",
        ".env",
        "optimizer.pt",
        "training.log",
    ):
        (model / name).write_text("not-sensitive\n")
    (model / "tokenizer_config.json").write_text('{"chat_template":"template"}\n')
    checkpoint = model / "checkpoint-1"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_text("intermediate\n")
    api = FakeApi()

    result = publish_hf.publish(
        model_dir=model,
        run_name="sft2-seed-1",
        make_public=True,
        api=api,
        token="offline-token",
    )

    model_upload = next(call for call in api.calls if call[:3] == ("upload_folder", result["model_repo"], "model"))
    assert model_upload[3] == {
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "README.md",
    }
    assert not ({".env", "optimizer.pt", "training.log", "checkpoint-1/model.safetensors"} & model_upload[3])
    assert model_upload[4]["allow_patterns"] == sorted(model_upload[3])
    tag = next(call for call in api.calls if call[0] == "create_tag")
    assert tag[2]["tag"] == "run-sft2-seed-1"
    assert tag[2]["revision"] == "f" * 40
    updates = [call for call in api.calls if call[0] == "update_repo_settings"]
    assert len(updates) == 2
    assert all(call[2]["private"] is False for call in updates)


def test_model_upload_refuses_unmerged_adapter_and_symlinks(tmp_path, generated_sha):
    del generated_sha
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}\n")
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    with pytest.raises(ValueError, match="unmerged PEFT adapter.*merge-peft-adapters"):
        publish_hf.publish(model_dir=adapter, run_name="one", api=FakeApi(), token="offline-token")

    merged = tmp_path / "merged"
    merged.mkdir()
    (merged / "config.json").write_text("{}\n")
    (merged / "model.safetensors").write_bytes(b"weights")
    (merged / "tokenizer_config.json").write_text('{"chat_template":"template"}\n')
    (merged / "tokenizer.json").symlink_to(tmp_path / "outside-tokenizer.json")
    with pytest.raises(ValueError, match="symbolic link"):
        publish_hf.publish(model_dir=merged, run_name="one", api=FakeApi(), token="offline-token")


def test_huggingface_hub_133_signatures_match_the_calls():
    assert "private" in inspect.signature(HfApi.update_repo_settings).parameters
    assert "repo_type" in inspect.signature(HfApi.update_repo_settings).parameters
    assert "allow_patterns" in inspect.signature(HfApi.upload_folder).parameters
    assert "tag" in inspect.signature(HfApi.create_tag).parameters
    assert "repo_type" in inspect.signature(HfApi.list_repo_refs).parameters
    assert not hasattr(HfApi, "update_repo_visibility")


def test_publish_requires_environment_token(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        publish_hf.publish("u/d", "u/m", tmp_path, api=FakeApi())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
