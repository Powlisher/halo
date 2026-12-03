"""Evidence-grounded catalog benchmark and deterministic simulator."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .data import generate_bundle

__all__ = ["generate_bundle"]


def __getattr__(name):
    if name == "generate_bundle":
        return import_module(".data", __name__).generate_bundle
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
