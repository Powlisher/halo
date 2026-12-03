"""Native YAML parity with the previously used InlineConfig values."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

RECIPE = Path(__file__).parents[3] / "examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml"
MODAL_HOST = Path(__file__).parents[3] / "examples/fiche_prouvee/modal_host.py"
EVAL_SCRIPT = Path(__file__).parents[3] / "examples/fiche_prouvee/eval.sh"
INLINE_EQUIVALENT = {
    "model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507",
    "conversation_field": "messages",
    "tools_field": "tools",
    "train_on_completions_only": True,
    "assistant_message_template": "<|im_start|>assistant\n",
    "use_peft": True,
    "lora_r": 64,
    "lora_alpha": 128,
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "num_train_epochs": 1.5,
    "gradient_checkpointing_kwargs": {"use_reentrant": False},
    "learning_rate": 1.0e-4,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 0.1,
    "max_length": 4096,
    "packing": True,
    "packing_strategy": "bfd_split",
    "save_strategy": "steps",
    "save_steps": 5,
    "save_total_limit": 3,
    "save_only_model": False,
    "logging_steps": 1,
    "logging_first_step": True,
    "report_to": "none",
    "dataloader_num_workers": 4,
}


def test_yaml_matches_inline_training_keys_and_uses_public_data():
    recipe = yaml.safe_load(RECIPE.read_text())
    assert {key: recipe[key] for key in INLINE_EQUIVALENT} == INLINE_EQUIVALENT
    assert recipe["dataset"] == ["Powlisher/fiche-prouvee-sft@train"]
    assert recipe["output_dir"].startswith("/tmp/")


def test_eval_script_defaults_to_powlisher_model():
    assert "Powlisher/qwen3-4b-fiche-prouvee" in EVAL_SCRIPT.read_text()


def test_modal_host_scopes_seeds_to_reveal_and_persists_outputs():
    source = MODAL_HOST.read_text()
    public_evaluate = source[
        source.index("def evaluate(") : source.index("@app.function(", source.index("def evaluate("))
    ]
    reveal = source[source.index("def reveal(") :]
    assert 'modal.Secret.from_name("huggingface-secret")' in source
    assert 'modal.Secret.from_name("fiche-prouvee-seeds")' in source
    assert 'modal.Volume.from_name("fiche-prouvee-outputs"' in source
    assert "seed_secret" not in public_evaluate
    assert 'os.environ["HALO_SEALED_SEEDS_JSON"]' in reveal
    assert 'dir="/dev/shm"' in reveal
    assert 'HALO_EVAL_OUTPUT": f"{OUTPUT_MOUNT}/eval"' in source
    assert "_require_saved_model(adapter_dir, adapter=True)" in source
    assert "_require_saved_model(merged_dir)" in source
    assert '"merge-peft-adapters"' in source
    assert '"bfloat16"' in source
    assert '"2GB"' in source


def test_modal_host_imports_without_huggingface_hub_and_declares_exact_secrets(monkeypatch):
    functions = {}

    class Imports:
        def __enter__(self):
            return None

        def __exit__(self, exception_type, exception, traceback):
            return exception_type is ModuleNotFoundError and exception.name == "huggingface_hub"

    class Image:
        @classmethod
        def from_registry(cls, *args, **kwargs):
            return cls()

        def entrypoint(self, *args, **kwargs):
            return self

        def add_local_dir(self, *args, **kwargs):
            return self

        def env(self, *args, **kwargs):
            return self

        def imports(self):
            return Imports()

    class App:
        def __init__(self, *args, **kwargs):
            pass

        def function(self, **options):
            def decorate(function):
                functions[function.__name__] = options
                return function

            return decorate

    class Secret:
        def __init__(self, name):
            self.name = name

        @classmethod
        def from_name(cls, name):
            return cls(name)

    class Volume:
        @classmethod
        def from_name(cls, *args, **kwargs):
            return cls()

        def commit(self):
            pass

    modal = ModuleType("modal")
    modal.App = App
    modal.Image = Image
    modal.Secret = Secret
    modal.Volume = Volume
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    spec = importlib.util.spec_from_file_location("modal_host_without_huggingface_hub", MODAL_HOST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    declared = {name: [secret.name for secret in options["secrets"]] for name, options in functions.items()}
    assert declared == {
        "whoami": ["huggingface-secret"],
        "train": ["huggingface-secret"],
        "evaluate": ["huggingface-secret"],
        "reveal": ["huggingface-secret", "fiche-prouvee-seeds"],
    }


def test_modal_whoami_prints_only_the_hub_account_name():
    source = MODAL_HOST.read_text()
    body = source[source.index("def whoami(") : source.index("@app.function(", source.index("def whoami("))]
    assert 'sys.stdout.write(HfApi().whoami()["name"] + "\\n")' in body
    assert "HF_TOKEN" not in body


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
