"""Modal entry points must remain importable without the ML dependency stack."""

import subprocess
import sys
import textwrap


def test_modal_entry_points_do_not_import_ml_dependencies():
    script = textwrap.dedent(
        """
        import importlib.abc
        import os
        import sys
        import types

        blocked = {"torch", "transformers", "huggingface_hub", "pydantic"}
        sys.path.insert(0, os.getcwd())

        class BlockHeavyImports(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                del path, target
                if fullname.split(".", 1)[0] in blocked:
                    raise ImportError(f"blocked heavyweight dependency: {fullname}")
                return None

        class Imports:
            def __enter__(self):
                return None

            def __exit__(self, exception_type, exception, traceback):
                del exception, traceback
                return exception_type is ImportError

        class Image:
            @classmethod
            def from_registry(cls, *args, **kwargs):
                del args, kwargs
                return cls()

            def __getattr__(self, name):
                del name
                return lambda *args, **kwargs: self

            def imports(self):
                return Imports()

        class App:
            def __init__(self, *args, **kwargs):
                del args, kwargs

            def function(self, **options):
                del options
                return lambda function: function

        class NamedObject:
            @classmethod
            def from_name(cls, *args, **kwargs):
                del args, kwargs
                return cls()

        modal = types.ModuleType("modal")
        modal.App = App
        modal.Image = Image
        modal.Secret = NamedObject
        modal.Volume = NamedObject
        sys.modules["modal"] = modal
        sys.meta_path.insert(0, BlockHeavyImports())

        from examples.fiche_prouvee.fiche_prouvee import freeze

        freeze.assert_final_reveal_ready = lambda *args, **kwargs: "0" * 40
        import examples.fiche_prouvee.modal_host
        import examples.fiche_prouvee.modal_reveal

        assert blocked.isdisjoint(sys.modules)
        print("light imports ok")
        """
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script],
        check=True,
        capture_output=True,
        text=True,
        cwd=".",
    )
    assert completed.stdout == "light imports ok\n"
