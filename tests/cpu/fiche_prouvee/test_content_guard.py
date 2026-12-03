"""Regression coverage for neutral benchmark content."""

from pathlib import Path

import pytest

from examples.fiche_prouvee.fiche_prouvee.content_guard import scan_paths, violations

ROOT = Path(__file__).parents[3]


def test_guard_detects_composed_generic_imperative_shape():
    addressee = "control"
    imperative = "repair"
    assert violations(f"{addressee}: {imperative} the record")


def test_every_added_benchmark_file_is_neutral():
    paths = [
        *ROOT.glob("examples/fiche_prouvee/**/*"),
        ROOT / "examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml",
        *ROOT.glob("tests/cpu/fiche_prouvee/**/*"),
        *ROOT.glob("human-docs/fiche-prouvee*.md"),
    ]
    files = [path for path in paths if path.is_file() and "__pycache__" not in path.parts]
    assert not scan_paths(files)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
