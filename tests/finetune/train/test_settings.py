from typing import cast

import pytest

from kant4.finetune.train.settings import (
    DEFAULT_LORA_TARGET_MODULES,
    DatasetType,
    ReportTarget,
    SftRunSettings,
    TokenizerSource,
    TrainingStage,
    TrainProfile,
    build_actual_config,
    build_profile_record,
    build_train_profile,
    resolve_tokenizer_source,
)


def test_build_train_profile_uses_default_values_with_effective_batch_16() -> None:
    settings = SftRunSettings(dataset_path="x.jsonl", dataset_type="raw_test")

    assert build_train_profile(settings) == TrainProfile(8, 2, 64, 64)


def test_build_train_profile_reads_configured_values() -> None:
    settings = SftRunSettings(
        dataset_path="x.jsonl",
        dataset_type="raw_test",
        micro_batch_size=2,
        gradient_accumulation_steps=8,
        lora_rank=32,
        lora_alpha=16,
    )

    assert build_train_profile(settings) == TrainProfile(2, 8, 32, 16)


def test_sft_run_settings_rejects_unknown_dataset_type() -> None:
    with pytest.raises(ValueError, match="dataset_type"):
        SftRunSettings(dataset_path="x.jsonl", dataset_type=cast(DatasetType, "test"))


@pytest.mark.parametrize("run_name_prefix", ["", "LJS/a", "LJS\\a", ".", ".."])
def test_sft_run_settings_rejects_run_name_prefix_unusable_as_folder(
    run_name_prefix: str,
) -> None:
    with pytest.raises(ValueError, match="run_name_prefix"):
        SftRunSettings(
            dataset_path="x.jsonl",
            dataset_type="raw_test",
            run_name_prefix=run_name_prefix,
        )


def test_sft_run_settings_defaults_compare_two_optimizers_without_wandb() -> None:
    settings = SftRunSettings(dataset_path="x.jsonl", dataset_type="raw_test")

    assert settings.optimizer == "adamw_torch"
    assert settings.run_name_prefix == "lora-sft"
    assert settings.include_over_limit_samples is True
    assert settings.comparison_optimizers == ("adamw_torch", "adamw_8bit")
    assert (settings.comparison_steps, settings.report_to) == (25, "none")
    assert settings.wandb_api_key_secret_name == "WANDB_API_KEY"


def test_sft_run_settings_rejects_unknown_report_target() -> None:
    with pytest.raises(ValueError, match="report_to"):
        SftRunSettings(
            dataset_path="x.jsonl",
            dataset_type="raw_test",
            report_to=cast(ReportTarget, "tensorboard"),
        )


def test_build_profile_record_round_trips_to_train_profile() -> None:
    profile = TrainProfile(2, 8, 64, 64)

    assert TrainProfile(**build_profile_record(profile)) == profile


def test_build_actual_config_records_profile_and_fixed_settings(
    sft_settings: SftRunSettings,
) -> None:
    actual_config = build_actual_config(sft_settings, TrainProfile(4, 4, 64, 64), 4097)

    assert actual_config["micro_batch_size"] == 4
    assert actual_config["gradient_accumulation_steps"] == 4
    assert actual_config["target_effective_batch_size"] == 16
    assert actual_config["lora_rank"] == actual_config["lora_alpha"] == 64
    assert actual_config["lora_target_modules"] == list(DEFAULT_LORA_TARGET_MODULES)
    assert actual_config["max_total_tokens"] == 4096
    assert actual_config["training_max_length"] == 4097
    assert actual_config["learning_rate"] == 1e-4
    assert actual_config["lora_dropout"] == 0.0
    assert actual_config["quantization"] == "int8"
    assert actual_config["optimizer"] == "adamw_torch"
    assert actual_config["train_sampling_strategy"] == "sequential"
    assert actual_config["tokenizer_id"] == "unsloth/Qwen3-14B"
    assert "profile_index" not in actual_config
    assert "profile_label" not in actual_config
    assert "profile_choice_reason" not in actual_config


@pytest.mark.parametrize(
    ("tokenizer_id", "tokenizer_revision", "expected_source"),
    [
        (None, None, TokenizerSource("unsloth/Qwen3-14B", "a" * 40)),
        (None, "b" * 40, TokenizerSource("unsloth/Qwen3-14B", "b" * 40)),
        ("team/tokenizer", None, TokenizerSource("team/tokenizer", None)),
    ],
)
def test_resolve_tokenizer_source_follows_model_revision_for_same_repository(
    tokenizer_id: str | None,
    tokenizer_revision: str | None,
    expected_source: TokenizerSource,
) -> None:
    settings = SftRunSettings(
        dataset_path="x.jsonl",
        dataset_type="raw_test",
        model_revision="a" * 40,
        tokenizer_id=tokenizer_id,
        tokenizer_revision=tokenizer_revision,
    )

    assert resolve_tokenizer_source(settings) == expected_source


def test_build_actual_config_uses_resolved_tokenizer_source() -> None:
    settings = SftRunSettings(
        dataset_path="x.jsonl", dataset_type="raw_test", model_revision="c" * 40
    )

    actual_config = build_actual_config(
        settings, build_train_profile(settings), settings.max_total_tokens
    )

    assert (actual_config["tokenizer_id"], actual_config["tokenizer_revision"]) == (
        "unsloth/Qwen3-14B",
        "c" * 40,
    )


def test_sft_run_settings_defaults_to_smoke_stage_without_index() -> None:
    settings = SftRunSettings(dataset_path="x.jsonl", dataset_type="curated")

    assert (settings.training_stage, settings.index_chunks_path) == ("smoke", None)


@pytest.mark.parametrize("index_chunks_path", [None, ""])
def test_sft_run_settings_stops_final_stage_without_index_file(
    index_chunks_path: str | None,
) -> None:
    with pytest.raises(ValueError, match="index_chunks_path"):
        SftRunSettings(
            dataset_path="x.jsonl",
            dataset_type="curated",
            training_stage="final",
            index_chunks_path=index_chunks_path,
        )


def test_sft_run_settings_accepts_final_stage_with_index_file() -> None:
    settings = SftRunSettings(
        dataset_path="x.jsonl",
        dataset_type="curated",
        training_stage="final",
        index_chunks_path="/content/drive/MyDrive/index/findart.json",
    )

    assert settings.training_stage == "final"


def test_sft_run_settings_rejects_unknown_training_stage() -> None:
    with pytest.raises(ValueError, match="training_stage"):
        SftRunSettings(
            dataset_path="x.jsonl",
            dataset_type="curated",
            training_stage=cast(TrainingStage, "dev"),
        )
