"""Verify offline preparation preserves the registered dataset check."""

import hashlib

import pytest

from examples.fiche_prouvee import prepare_training_data


def test_local_source_never_downloads_and_preserves_bytes(tmp_path, monkeypatch):
    content = b'{"messages":[]}\n'
    source = tmp_path / "source.jsonl"
    source.write_bytes(content)
    expected = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(prepare_training_data, "EXPECTED_SHA256", expected)

    def forbidden_download(**kwargs):
        raise AssertionError("local preparation attempted a download")

    output = tmp_path / "train.jsonl"
    assert prepare_training_data.prepare(download=forbidden_download, source=source, output=output) == expected
    assert output.read_bytes() == content


def test_bad_local_source_cannot_replace_output(tmp_path):
    source = tmp_path / "bad.jsonl"
    source.write_bytes(b"not the registered data\n")
    output = tmp_path / "train.jsonl"
    output.write_bytes(b"existing bytes\n")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        prepare_training_data.prepare(source=source, output=output)
    assert output.read_bytes() == b"existing bytes\n"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
