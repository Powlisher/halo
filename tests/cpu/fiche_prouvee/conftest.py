"""Make this repository's ``examples`` namespace visible beside installed example packages."""

from pathlib import Path

import examples

_LOCAL_EXAMPLES = str(Path(__file__).resolve().parents[3] / "examples")
if _LOCAL_EXAMPLES not in examples.__path__:
    examples.__path__.insert(0, _LOCAL_EXAMPLES)
