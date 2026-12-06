"""Native YAML parity with the previously used InlineConfig values."""

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from examples.fiche_prouvee import prepare_training_data

RECIPE = Path(__file__).parents[3] / "examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml"
MODAL_HOST = Path(__file__).parents[3] / "examples/fiche_prouvee/modal_host.py"
MODAL_REVEAL = Path(__file__).parents[3] / "examples/fiche_prouvee/modal_reveal.py"
GENERATE = Path(__file__).parents[3] / "examples/fiche_prouvee/fiche_prouvee/data.py"
EVALUATE = Path(__file__).parents[3] / "examples/fiche_prouvee/evaluate.py"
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


def test_yaml_matches_inline_training_keys_and_uses_verified_data():
    recipe = yaml.safe_load(RECIPE.read_text())
    assert {key: recipe[key] for key in INLINE_EQUIVALENT} == INLINE_EQUIVALENT
    assert recipe["dataset"] == ["/tmp/fiche-prouvee-train.sft.jsonl"]
    assert recipe["output_dir"].startswith("/tmp/")


def test_eval_script_defaults_to_powlisher_model():
    assert "Powlisher/qwen3-4b-fiche-prouvee" in EVAL_SCRIPT.read_text()


def test_published_seed_mode_is_available_to_generation_and_evaluation():
    assert 'choice.add_argument("--published-seeds")' in GENERATE.read_text()
    assert '"--published-seeds"' in EVALUATE.read_text()
    assert "--published-seeds" not in MODAL_REVEAL.read_text()


def test_modal_host_has_no_sealed_secret_and_persists_outputs():
    source = MODAL_HOST.read_text()
    assert 'modal.Secret.from_name("huggingface-secret")' in source
    assert "fiche-prouvee-seeds" not in source
    assert "def reveal(" not in source
    assert 'modal.Volume.from_name("fiche-prouvee-outputs"' in source
    assert 'HALO_EVAL_OUTPUT": f"{OUTPUT_MOUNT}/eval"' in source
    assert "_run_training(command, adapter_dir)" in source
    assert "checkpoint_dir = checkpoints[-1]" in source
    assert "_require_saved_model(merged_dir)" in source
    assert '"merge-peft-adapters"' in source
    assert '"bfloat16"' in source
    assert '"2GB"' in source
    assert "def merge_and_publish(" in source

    reveal = MODAL_REVEAL.read_text()
    assert 'modal.App("fiche-prouvee-native-reveal")' in reveal
    assert 'modal.Secret.from_name("fiche-prouvee-seeds")' in reveal
    assert 'os.environ["HALO_SEALED_SEEDS_JSON"]' in reveal
    assert 'dir="/dev/shm"' in reveal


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
    monkeypatch.setenv("HALO_SUBMISSION_REVISION", "a" * 40)
    spec = importlib.util.spec_from_file_location("modal_host_without_huggingface_hub", MODAL_HOST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    declared = {name: [secret.name for secret in options.get("secrets", [])] for name, options in functions.items()}
    assert declared == {
        "whoami": ["huggingface-secret"],
        "train": ["huggingface-secret"],
        "evaluate": ["huggingface-secret"],
        "evaluate_full": ["huggingface-secret"],
        "merge_and_publish": ["huggingface-secret"],
        "aggregate": [],
        "general_regression": ["huggingface-secret"],
        "ifeval_regression": ["huggingface-secret"],
        "general_guard": ["huggingface-secret"],
        "submit_hf_general_guard": ["huggingface-secret"],
        "real_rule": [],
        "real_transfer": ["huggingface-secret"],
        "real_prewarm": ["huggingface-secret"],
        "real_warm_check": ["huggingface-secret"],
        "real_dev_pilot": ["huggingface-secret"],
        "real_whitecircle_calibration": [],
        "real_whitecircle_measure": [],
    }

    def forbidden_subprocess(*args, **kwargs):
        raise AssertionError("withdrawn entry point attempted to launch a scorer")

    monkeypatch.setattr(module.subprocess, "run", forbidden_subprocess)
    with pytest.raises(RuntimeError, match="withdrawn before the test draw"):
        module.real_whitecircle_calibration("invalid")
    with pytest.raises(RuntimeError, match="withdrawn before the test draw"):
        module.real_whitecircle_measure("invalid", "invalid", "invalid")


def test_native_training_data_preparation_pins_revision_and_hash(tmp_path, monkeypatch):
    content = b"pinned\n"
    source = tmp_path / "downloaded.jsonl"
    source.write_bytes(content)
    monkeypatch.setattr(prepare_training_data, "EXPECTED_SHA256", hashlib.sha256(content).hexdigest())

    def download(**kwargs):
        assert kwargs["revision"] == "main"
        return source

    output = tmp_path / "prepared.jsonl"
    prepare_training_data.prepare(download=download, output=output)
    assert output.read_bytes() == content


def test_last_complete_halo_checkpoint_is_used_for_merge(tmp_path, monkeypatch):
    monkeypatch.setenv("HALO_SUBMISSION_REVISION", "a" * 40)

    class Imports:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return True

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
            return lambda function: function

    class Named:
        @classmethod
        def from_name(cls, *args, **kwargs):
            return cls()

        def commit(self):
            pass

    modal = ModuleType("modal")
    modal.App, modal.Image, modal.Secret, modal.Volume = App, Image, Named, Named
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    spec = importlib.util.spec_from_file_location("modal_host_checkpoints", MODAL_HOST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for step in (5, 10):
        checkpoint = tmp_path / f"checkpoint-{step}"
        checkpoint.mkdir()
        (checkpoint / "trainer_state.json").write_text(__import__("json").dumps({"global_step": step}))
        (checkpoint / "adapter_config.json").write_text("{}")
        (checkpoint / "adapter_model.safetensors").write_text("weights")
    torn = tmp_path / "checkpoint-15"
    torn.mkdir()
    (torn / "adapter_config.json").write_text("{}")
    (torn / "adapter_model.safetensors").write_text("weights")

    assert module._complete_checkpoints(tmp_path) == [tmp_path / "checkpoint-5", tmp_path / "checkpoint-10"]

    commits = []
    monkeypatch.setattr(module.outputs, "commit", lambda: commits.append("commit"))
    module._commit_new_checkpoints(tmp_path, set(), [])
    assert commits == [], "an incomplete checkpoint must block a concurrent Volume commit"
    for path in torn.iterdir():
        path.unlink()
    torn.rmdir()
    module._commit_new_checkpoints(tmp_path, set(), [])
    assert commits == ["commit", "commit"]

    publication = tmp_path / "publication.json"
    publication.write_text('{"model_revision":"abc"}\n')
    assert module._published_revision_matches(publication, "abc") is True
    assert module._published_revision_matches(publication, "other") is False
    publication.write_text("not-json")
    assert module._published_revision_matches(publication, "abc") is False


def test_modal_dataset_hash_and_commit_retries(tmp_path, monkeypatch):
    monkeypatch.setenv("HALO_SUBMISSION_REVISION", "a" * 40)
    source = MODAL_HOST.read_text()
    source = source.replace("    from huggingface_hub import HfApi, hf_hub_download", "    pass")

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
            return __import__("contextlib").nullcontext()

    class App:
        def __init__(self, *args, **kwargs):
            pass

        def function(self, **options):
            return lambda function: function

    class Named:
        @classmethod
        def from_name(cls, *args, **kwargs):
            return cls()

        def commit(self):
            pass

    modal = ModuleType("modal")
    modal.App, modal.Image, modal.Secret, modal.Volume = App, Image, Named, Named
    namespace = {"__name__": "modal_host_test", "__file__": str(MODAL_HOST)}
    monkeypatch.setitem(sys.modules, "modal", modal)
    exec(compile(source, str(MODAL_HOST), "exec"), namespace)

    content = b"verified\n"
    downloaded = tmp_path / "downloaded.jsonl"
    downloaded.write_bytes(content)
    namespace["EXPECTED_DATASET_SHA256"] = hashlib.sha256(content).hexdigest()
    namespace["TRAINING_DATASET_PATH"] = tmp_path / "training.jsonl"
    assert namespace["_verify_training_dataset"](lambda **kwargs: downloaded) == hashlib.sha256(content).hexdigest()
    assert (tmp_path / "training.jsonl").read_bytes() == content

    attempts = []

    def flaky_commit():
        attempts.append(1)
        if len(attempts) < 3:
            raise OSError("transient")

    namespace["outputs"].commit = flaky_commit
    namespace["_commit_outputs"]("test", attempts=3, delay=0)
    assert len(attempts) == 3
    namespace["outputs"].commit = lambda: (_ for _ in ()).throw(OSError("persistent"))
    with pytest.raises(RuntimeError, match="after 2 attempts for test"):
        namespace["_commit_outputs"]("test", attempts=2, delay=0)


def test_modal_whoami_prints_only_the_hub_account_name():
    source = MODAL_HOST.read_text()
    body = source[source.index("def whoami(") : source.index("@app.function(", source.index("def whoami("))]
    assert 'sys.stdout.write(HfApi().whoami()["name"] + "\\n")' in body
    assert "HF_TOKEN" not in body


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
