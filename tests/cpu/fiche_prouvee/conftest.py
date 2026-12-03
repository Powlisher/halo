"""Imports the self-contained competition example as a local package."""

import sys
from pathlib import Path

EXAMPLE_ROOT = Path(__file__).parents[3] / "examples" / "fiche_prouvee"
sys.path.insert(0, str(EXAMPLE_ROOT))
