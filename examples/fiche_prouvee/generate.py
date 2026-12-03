"""Command-line entry point for deterministic dataset generation."""

import importlib
import os
import sys
from pathlib import Path


def _direct_to_module():
    """Re-enter through the repository package when invoked by file path."""
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    os.execv(
        sys.executable,
        [sys.executable, "-m", "examples.fiche_prouvee.generate", *sys.argv[1:]],
    )


if __name__ == "__main__":
    if not __package__:
        _direct_to_module()
    importlib.import_module("examples.fiche_prouvee.fiche_prouvee.data").main()
