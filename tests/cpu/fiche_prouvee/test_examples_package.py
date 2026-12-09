"""Check CLI imports when another distribution ships an examples package."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_checkout_examples_wins_over_installed_package(tmp_path):
    root = Path(__file__).resolve().parents[3]
    foreign = tmp_path / "site-packages" / "examples"
    foreign.mkdir(parents=True)
    (foreign / "__init__.py").write_text("raise RuntimeError('foreign examples imported')\n")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from examples.fiche_prouvee.fiche_prouvee import data; print(data.__file__)",
        ],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(foreign.parent)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert Path(result.stdout.strip()) == root / "examples/fiche_prouvee/fiche_prouvee/data.py"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
