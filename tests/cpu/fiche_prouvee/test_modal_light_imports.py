"""Modal entry points must remain importable without the ML dependency stack."""

import subprocess
import sys
import textwrap

import pytest


def test_modal_entry_points_do_not_import_ml_dependencies():
    script = textwrap.dedent(
        """
        import importlib.abc
        import os
        import sys
        import types

        blocked = {"torch", "transformers", "huggingface_hub", "pydantic"}
        sys.path.insert(0, os.getcwd())
        import examples
        examples.__path__.insert(0, os.path.join(os.getcwd(), "examples"))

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
        modal.is_local = lambda: True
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


def test_modal_reveal_remote_import_defers_freeze_check_but_function_checks_embedded_revision():
    script = textwrap.dedent(
        """
        import os
        import sys
        import types

        sys.path.insert(0, os.getcwd())
        import examples
        examples.__path__.insert(0, os.path.join(os.getcwd(), "examples"))
        revision = "a" * 40
        os.environ["HALO_SUBMISSION_REVISION"] = revision
        os.environ["HALO_SEALED_SEEDS_JSON"] = "{}"
        calls = []

        class App:
            def __init__(self, *args, **kwargs):
                pass

            def function(self, **options):
                return lambda function: function

        class NamedObject:
            @classmethod
            def from_name(cls, *args, **kwargs):
                return cls()

        modal = types.ModuleType("modal")
        modal.App = App
        modal.Secret = NamedObject
        modal.is_local = lambda: False
        sys.modules["modal"] = modal

        host = types.ModuleType("examples.fiche_prouvee.modal_host")
        host.OUTPUT_MOUNT = "/outputs"
        host.PAID_EVALUATION_STARTUP_TIMEOUT_SECONDS = 60
        host.PAID_EVALUATION_TIMEOUT_SECONDS = 100
        host._run_evaluation = lambda *args, **kwargs: None
        host.hf_secret = object()
        host.image = object()
        host.outputs = object()
        sys.modules[host.__name__] = host

        from examples.fiche_prouvee.fiche_prouvee import freeze

        original_check = freeze.assert_final_reveal_ready
        freeze.subprocess.run = lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError("no git"))

        def check(*, require_git=True):
            assert os.environ["HALO_SUBMISSION_REVISION"] == revision
            calls.append(require_git)
            return original_check(require_git=require_git)

        freeze.assert_final_reveal_ready = check
        import examples.fiche_prouvee.modal_reveal as reveal_module

        assert calls == []
        reveal_module.reveal("model", 1, "split")
        assert calls == [False]
        """
    )
    subprocess.run([sys.executable, "-I", "-c", script], check=True, cwd=".")


def test_modal_reveal_local_import_fails_freeze_check_without_revision():
    script = textwrap.dedent(
        """
        import os
        import sys
        import types

        sys.path.insert(0, os.getcwd())
        import examples
        examples.__path__.insert(0, os.path.join(os.getcwd(), "examples"))
        os.environ.pop("HALO_SUBMISSION_REVISION", None)

        modal = types.ModuleType("modal")
        modal.is_local = lambda: True
        sys.modules["modal"] = modal

        host = types.ModuleType("examples.fiche_prouvee.modal_host")
        for name in (
            "OUTPUT_MOUNT",
            "PAID_EVALUATION_STARTUP_TIMEOUT_SECONDS",
            "PAID_EVALUATION_TIMEOUT_SECONDS",
            "_run_evaluation",
            "hf_secret",
            "image",
            "outputs",
        ):
            setattr(host, name, object())
        sys.modules[host.__name__] = host

        from examples.fiche_prouvee.fiche_prouvee import freeze

        def reject_missing_revision(*args, **kwargs):
            assert "HALO_SUBMISSION_REVISION" not in os.environ
            raise RuntimeError("final reveal requires HALO_SUBMISSION_REVISION")

        freeze.assert_final_reveal_ready = reject_missing_revision
        try:
            import examples.fiche_prouvee.modal_reveal
        except RuntimeError as error:
            assert "HALO_SUBMISSION_REVISION" in str(error)
        else:
            raise AssertionError("local import must enforce the freeze check")
        """
    )
    subprocess.run([sys.executable, "-I", "-c", script], check=True, cwd=".")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
