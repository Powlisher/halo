"""Torch-free import and CLI coverage for the native smoke diagnostic."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

FIXTURE = Path(__file__).with_name("fixtures") / "natif8-smoke-two-episodes.json"
ROOT = Path(__file__).parents[3]


@pytest.mark.cpu
def test_diagnose_imports_and_runs_when_torch_is_unavailable(tmp_path):
    (tmp_path / "torch.py").write_text('raise AssertionError("diagnose imported torch")\n')
    (tmp_path / "sitecustomize.py").write_text(
        f"import examples\nexamples.__path__.insert(0, {str(ROOT / 'examples')!r})\n"
    )
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join((str(tmp_path), str(ROOT)))}
    process = subprocess.run(
        [sys.executable, "-m", "examples.fiche_prouvee.diagnose", str(FIXTURE)],
        cwd=ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(process.stdout) == [
        {
            "cause": "clé requise absente : product_id",
            "excerpt": '<tool_call> {"name":"propose_listing","arguments":{"claims":[],"copy":"","clarification":[]}} </tool_call>',
            "scenario_id": "scenario-decision-bd9d3f1570ed",
        }
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
