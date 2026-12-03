"""Offline tests for private Hub publication."""

from pathlib import Path

import pytest

from examples.fiche_prouvee import publish_hf


class FakeApi:
    def __init__(self):
        self.calls = []

    def whoami(self, **kwargs):
        self.calls.append(("whoami", kwargs))
        return {"name": "offline-user"}

    def create_repo(self, repo_id, **kwargs):
        self.calls.append(("create_repo", repo_id, kwargs))

    def upload_folder(self, **kwargs):
        folder = Path(kwargs["folder_path"])
        self.calls.append(
            ("upload_folder", kwargs["repo_id"], kwargs["repo_type"], {path.name for path in folder.iterdir()})
        )

    def update_repo_visibility(self, repo_id, **kwargs):
        self.calls.append(("update_repo_visibility", repo_id, kwargs))


def test_publish_uses_private_repositories_verifies_data_and_can_make_public(tmp_path, monkeypatch):
    generated = tmp_path / "generated"
    report = publish_hf.write_bundle(generated, splits=("train",))
    monkeypatch.setattr(publish_hf, "EXPECTED_DATASET_SHA256", report["hashes"]["train.sft.jsonl"])
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}\n")
    api = FakeApi()

    result = publish_hf.publish(None, None, model, make_public=True, api=api, token="offline-token")

    assert result["dataset_repo"] == "offline-user/fiche-prouvee-sft"
    assert result["model_repo"] == "offline-user/qwen3-4b-fiche-prouvee"
    creates = [call for call in api.calls if call[0] == "create_repo"]
    assert all(call[2]["private"] is True for call in creates)
    assert {call[2]["repo_type"] for call in creates} == {"dataset", "model"}
    dataset_upload = next(
        call for call in api.calls if call[:3] == ("upload_folder", result["dataset_repo"], "dataset")
    )
    assert {"train.sft.jsonl", "README.md", "proof.json"} <= dataset_upload[3]
    assert len([call for call in api.calls if call[0] == "update_repo_visibility"]) == 2
    assert all(call[-1]["private"] is False for call in api.calls if call[0] == "update_repo_visibility")


def test_publish_requires_environment_token(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        publish_hf.publish("u/d", "u/m", tmp_path, api=FakeApi())
