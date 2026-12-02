from typing import cast

import pytest

from kant4.finetune.train.settings import (
    DEFAULT_LORA_TARGET_MODULES,
    OOM_FALLBACK_PROFILES,
    DatasetType,
    ProfileChoice,
    ReportTarget,
    SftRunSettings,
    TokenizerSource,
    TrainProfile,
    build_actual_config,
    build_indexed_profile_choice,
    build_profile_label,
    build_profile_record,
    resolve_tokenizer_source,
)


def test_oom_fallback_profiles_follow_requested_order_with_effective_batch_16() -> None:
    assert [
        (
            profile.micro_batch_size,
            profile.gradient_accumulation_steps,
            profile.lora_rank,
            profile.lora_alpha,
        )
        for profile in OOM_FALLBACK_PROFILES
    ] == [
        (8, 2, 64, 64),
        (4, 4, 64, 64),
        (2, 8, 64, 64),
        (1, 16, 64, 64),
        (1, 16, 32, 32),
        (1, 16, 16, 16),
    ]
    assert {
        profile.micro_batch_size * profile.gradient_accumulation_steps
        for profile in OOM_FALLBACK_PROFILES
    } == {16}


def test_sft_run_settings_rejects_unknown_dataset_type() -> None:
    with pytest.raises(ValueError, match="dataset_type"):
        SftRunSettings(dataset_path="x.jsonl", dataset_type=cast(DatasetType, "test"))


def test_sft_run_settings_defaults_compare_two_optimizers_without_wandb() -> None:
    settings = SftRunSettings(dataset_path="x.jsonl", dataset_type="raw_test")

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


@pytest.mark.parametrize(
    ("profile_index", "expected_label"),
    [(0, "initial"), (1, "fallback-1"), (5, "fallback-5")],
)
def test_build_profile_label_names_initial_and_fallbacks(
    profile_index: int, expected_label: str
) -> None:
    assert build_profile_label(profile_index) == expected_label


def test_build_indexed_profile_choice_picks_profile_and_rejects_out_of_range() -> None:
    choice = build_indexed_profile_choice(4, "rank 하향")

    assert choice == ProfileChoice(
        4, TrainProfile(1, 16, 32, 32), "fallback-4", "rank 하향"
    )
    for invalid_index in (-1, len(OOM_FALLBACK_PROFILES)):
        with pytest.raises(ValueError, match="profile_index"):
            build_indexed_profile_choice(invalid_index, None)


def test_build_profile_record_round_trips_to_train_profile() -> None:
    profile = TrainProfile(2, 8, 64, 64)

    assert TrainProfile(**build_profile_record(profile)) == profile


def test_build_actual_config_records_profile_and_fixed_settings(
    sft_settings: SftRunSettings,
) -> None:
    actual_config = build_actual_config(
        sft_settings, build_indexed_profile_choice(1, "OOM"), 4500
    )

    assert actual_config["micro_batch_size"] == 4
    assert actual_config["gradient_accumulation_steps"] == 4
    assert actual_config["target_effective_batch_size"] == 16
    assert actual_config["lora_rank"] == actual_config["lora_alpha"] == 64
    assert actual_config["lora_target_modules"] == list(DEFAULT_LORA_TARGET_MODULES)
    assert actual_config["max_total_tokens"] == 4096
    assert actual_config["training_max_length"] == 4500
    assert actual_config["learning_rate"] == 1e-4
    assert actual_config["lora_dropout"] == 0.0
    assert actual_config["quantization"] == "nf4"
    assert actual_config["train_sampling_strategy"] == "sequential"
    assert actual_config["tokenizer_id"] == "unsloth/Qwen3-14B"
    assert actual_config["profile_label"] == "fallback-1"
    assert actual_config["profile_choice_reason"] == "OOM"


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
        settings, build_indexed_profile_choice(0, None), settings.max_total_tokens
    )

    assert (actual_config["tokenizer_id"], actual_config["tokenizer_revision"]) == (
        "unsloth/Qwen3-14B",
        "c" * 40,
    )
