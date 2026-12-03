"""Native YAML parity with the previously used InlineConfig values."""

from pathlib import Path

import pytest
import yaml

RECIPE = Path(__file__).parents[3] / "examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml"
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
