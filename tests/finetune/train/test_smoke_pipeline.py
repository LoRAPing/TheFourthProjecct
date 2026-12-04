import dataclasses
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from peft import PeftModel
from transformers import (
    PreTrainedTokenizerBase,
    PreTrainedTokenizerFast,
    Trainer,
    TrainerState,
)
from trl.trainer.sft_trainer import SFTTrainer

from kant4.finetune.train import (
    chat_tokenization,
    context_headers,
    conversation_turns,
    manifests,
    sft_training,
    smoke_pipeline,
)
from kant4.finetune.train.chat_tokenization import PreparedRow, build_chat_messages
from kant4.finetune.train.index_chunks import IndexChunksReadError
from kant4.finetune.train.jsonl_source import (
    JsonValue,
    compute_file_sha256,
    read_jsonl_rows,
)
from kant4.finetune.train.manifests import (
    DATASET_MANIFEST_FILENAME,
    ResumeMismatchError,
    RunManifest,
    read_dataset_manifest,
    read_run_manifest,
    validate_resume_inputs,
)
from kant4.finetune.train.model_setup import (
    QuantizationReport,
    TrainableParameterReport,
    TrainingSession,
    WeightIdentity,
)
from kant4.finetune.train.oom_search import AttemptOutcome
from kant4.finetune.train.session_check import (
    FreeVramReport,
    PeakVramReading,
    SessionReport,
)
from kant4.finetune.train.settings import (
    SftRunSettings,
    TrainingStage,
    TrainProfile,
    build_actual_config,
    build_profile_record,
    build_train_profile,
)
from kant4.finetune.train.sft_training import (
    REQUIRED_CHECKPOINT_FILES,
    SftTrainerParts,
    TrainingOutcome,
)
from kant4.finetune.train.smoke_pipeline import (
    PREPARE_DATA_AGAIN_GUIDANCE,
    PreparedData,
    PreparedDataMismatchError,
    ProfileAttemptResult,
    build_data_checks,
    build_initial_run_manifest,
    build_oom_guidance,
    build_profile_run_label,
    build_run_paths,
    compute_first_segment_target_step,
    convert_passed_to_check_status,
    describe_index_change_since_preparation,
    ensure_prepared_data_matches_settings,
    has_enough_free_vram,
    list_prepared_data_changes,
    prepare_training_data,
    rebuild_train_profile,
    record_loaded_model,
    record_pipeline_check,
    resume_run,
    run_profile_attempt,
    split_source_rows,
    start_run,
    summarize_dataset_rows,
    verify_resume_rejection,
)
from kant4.finetune.train.source_checks import describe_unconfirmed_source_rows
from kant4.finetune.train.training_log import (
    TRAINER_END_LOG_SOURCE,
    build_training_log,
    read_trainer_end_log_entries,
)
from kant4.rag.prompting import PROMPT_VERSION, AnswerPromptTemplate, answer_prompt
from kant4.rag.prompting.instructions import SYSTEM_INSTRUCTION
from kant4.shared_model.types import Chunk, ContextItem
from tests.finetune.train.conftest import (
    DIALOG_EXCLUDED_REASON_CODES,
    DIALOG_VALID_ROW_NUMBERS,
    SMOKE_CONTEXT_REPEATS,
    SMOKE_SENTENCE,
    SMOKE_SOURCE,
    add_legacy_profile_keys,
    build_index_chunk,
    build_plain_record,
    build_run_dir_at_fixed_time,
    build_smoke_record,
    rewrite_as_previous_format_manifests,
    write_index_chunks_file,
)
from tests.finetune.train.fakes import FakeQwenTokenizer
from tests.finetune.train.stack_builders import QUANTIZATION_STUB, TRAINABLE_STUB

OLD_LADDER_PROFILES = (
    TrainProfile(8, 2, 64, 64),
    TrainProfile(4, 4, 64, 64),
    TrainProfile(2, 8, 64, 64),
)
LOADED_8BIT_REPORT = QuantizationReport(
    load_in_8bit=True,
    load_in_4bit=False,
    linear_8bit_module_count=280,
    int8_weight_module_count=280,
)
LOADED_4BIT_REPORT = QuantizationReport(
    load_in_8bit=False,
    load_in_4bit=True,
    linear_8bit_module_count=0,
    int8_weight_module_count=0,
)
UNQUANTIZED_8BIT_LAYERS_REPORT = QuantizationReport(
    load_in_8bit=True,
    load_in_4bit=False,
    linear_8bit_module_count=280,
    int8_weight_module_count=0,
)
ALT_RAG_ANSWER = json.dumps(
    {
        "status": "answered",
        "answer": "전기 대비 99.9% 증가했다.",
        "source_ids": ["S1"],
    },
    ensure_ascii=False,
)
TOO_LONG_ROW_NUMBER = 7
BY_ID_CONTEXT = "### II. 사업의 내용\n당사는 반도체를 만든다."
BY_TEXT_CONTEXT = "당사는 해운업을 영위한다.\n선박 12척을 운용한다."
INDEX_BY_ID_CHUNK = build_index_chunk(
    "가나전자_사업보고서.md", 2, BY_ID_CONTEXT, "II. 사업의 내용", (12, 13)
)
INDEX_BY_TEXT_CHUNK = build_index_chunk(
    "다라해운_사업보고서.md", 0, BY_TEXT_CONTEXT, "1. 회사의 개요"
)
INDEX_OTHER_TEXT_CHUNK = build_index_chunk("다라해운_사업보고서.md", 1, "### 3. 기타")
SOURCE_POLICY_RECORDS: list[dict[str, JsonValue]] = [
    {
        **build_plain_record("by-id", "가나전자", "정정사업보고서", BY_ID_CONTEXT),
        "chunk_id": INDEX_BY_ID_CHUNK.chunk_id,
    },
    build_plain_record("by-text", "다라해운", "사업보고서", f"\n{BY_TEXT_CONTEXT}  "),
    build_plain_record(
        "other-text", "다라해운", "사업보고서", "### 2. 주요 제품\n컨테이너 운송"
    ),
    build_plain_record("unknown", "마바화학", "사업보고서", SMOKE_SENTENCE),
    {
        **build_plain_record("unknown-id", "마바화학", "사업보고서", SMOKE_SENTENCE),
        "chunk_id": "없는문서#0",
    },
    {
        **build_plain_record("row-source", "사바물산", "사업보고서", SMOKE_SENTENCE),
        "source": "사바물산_감사보고서.md",
    },
    {
        **build_plain_record("cross-id", "다라해운", "사업보고서", BY_TEXT_CONTEXT),
        "chunk_id": INDEX_BY_ID_CHUNK.chunk_id,
    },
]
SOURCE_POLICY_STATUSES = [
    (1, "가나전자_사업보고서.md", "index_chunk_id"),
    (2, "다라해운_사업보고서.md", "index_chunk_text"),
    (3, "다라해운_사업보고서.md", "index_file_name_only"),
    (4, "마바화학_사업보고서.md", "derived_unconfirmed"),
    (5, "마바화학_사업보고서.md", "derived_unconfirmed"),
    (6, "사바물산_감사보고서.md", "row_unconfirmed"),
    (7, "가나전자_사업보고서.md", "index_chunk_conflict"),
]
SOURCE_POLICY_STATUS_COUNTS = {
    "index_chunk_id": 1,
    "index_chunk_text": 1,
    "index_file_name_only": 1,
    "index_chunk_conflict": 1,
    "row_unconfirmed": 1,
    "derived_unconfirmed": 2,
}
CROSS_ID_CONFLICT_REASON = (
    "evidence_conflict: 색인 근거 청크와 행 지문이 충돌한다: chunk_id "
    f"{INDEX_BY_ID_CHUNK.chunk_id!r} 가 가리키는 색인 청크(가나전자_사업보고서.md) "
    "본문이 행 지문과 다르다"
)
CHANGED_SYSTEM_INSTRUCTION = SYSTEM_INSTRUCTION[::-1]
CHANGED_PROMPT_VERSION = "v-changed"


@dataclass(frozen=True)
class SearchInputs:
    settings: SftRunSettings
    tokenizer: PreTrainedTokenizerFast
    prepared: PreparedData
    environment: SessionReport


@dataclass
class FakeTrainingCalls:
    loads: list[TrainProfile] = field(default_factory=list[TrainProfile])
    load_lengths: list[int] = field(default_factory=list[int])
    trainer_parts: list[SftTrainerParts] = field(default_factory=list[SftTrainerParts])
    trainer_outcomes: list[TrainingOutcome] = field(
        default_factory=list[TrainingOutcome]
    )
    resume_checkpoints: list[str | None] = field(default_factory=list[str | None])
    releases: int = 0


@dataclass
class StateOnlyTrainer:
    state: TrainerState

    def train(self, resume_from_checkpoint: str | None = None) -> None:
        return None


def build_stub_session(model: PeftModel) -> TrainingSession:
    return TrainingSession(
        model=model,
        weight_identity=WeightIdentity("Qwen/Qwen3-14B", "a" * 40),
        quantization_report=QUANTIZATION_STUB,
        trainable_report=TRAINABLE_STUB,
    )


def build_outcome(
    outcome: AttemptOutcome, global_step: int, error_summary: str | None = None
) -> TrainingOutcome:
    return TrainingOutcome(
        outcome=outcome,
        global_step=global_step,
        final_loss=1.5 if global_step else None,
        first_step_passed=global_step >= 1,
        training_time_seconds=0.5,
        error_summary=error_summary,
    )


def run_attempt(
    search_inputs: SearchInputs, settings: SftRunSettings | None = None
) -> ProfileAttemptResult:
    return run_profile_attempt(
        settings or search_inputs.settings,
        search_inputs.tokenizer,
        search_inputs.prepared,
        search_inputs.environment,
    )


def build_unused_trainer(*arguments: object) -> SimpleNamespace:
    return SimpleNamespace()


def write_checkpoint(
    run_paths: smoke_pipeline.RunPaths,
    step: int,
    filenames: tuple[str, ...] = REQUIRED_CHECKPOINT_FILES,
) -> Path:
    checkpoint_path = run_paths.checkpoint_dir / f"checkpoint-{step}"
    checkpoint_path.mkdir(parents=True)
    for filename in filenames:
        (checkpoint_path / filename).write_text("x", encoding="utf-8")
    return checkpoint_path


def run_passed_attempt_with_checkpoint(
    fake_training: FakeTrainingCalls, search_inputs: SearchInputs
) -> smoke_pipeline.RunPaths:
    fake_training.trainer_outcomes = [build_outcome("passed", 2)]
    attempt_result = run_attempt(search_inputs)
    assert attempt_result.status == "passed", attempt_result.message
    write_checkpoint(attempt_result.run_paths, 2)
    return attempt_result.run_paths


def resume_from_run_dir(
    search_inputs: SearchInputs, run_paths: smoke_pipeline.RunPaths
) -> smoke_pipeline.ResumeResult:
    return resume_run(
        dataclasses.replace(
            search_inputs.settings, resume_run_dir=str(run_paths.run_dir)
        ),
        search_inputs.tokenizer,
        search_inputs.prepared,
        search_inputs.environment,
        None,
    )


def write_alt_answer_dataset(tmp_path: Path) -> Path:
    records = [
        {
            **build_smoke_record(f"q{index}", repeat),
            "alt_answer": ALT_RAG_ANSWER,
        }
        for index, repeat in enumerate(SMOKE_CONTEXT_REPEATS, start=1)
    ]
    dataset_path = tmp_path / "with_alt_answer.jsonl"
    dataset_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return dataset_path


def rebuild_search_inputs(
    search_inputs: SearchInputs, settings: SftRunSettings
) -> SearchInputs:
    return dataclasses.replace(
        search_inputs,
        settings=settings,
        prepared=prepare_training_data(settings, search_inputs.tokenizer),
    )


def summarize_batch_check(
    run_manifest: RunManifest,
) -> tuple[int, JsonValue, JsonValue]:
    batch_detail = run_manifest["pipeline_checks"]["trainer_batch_preserved"]["detail"]
    assert isinstance(batch_detail, dict)
    assert isinstance(batch_detail["rows"], list)
    return (
        len(batch_detail["rows"]),
        batch_detail["micro_batch_size"],
        batch_detail["failed_row_positions"],
    )


@pytest.fixture
def prepared(
    smoke_settings: SftRunSettings, fake_tokenizer: FakeQwenTokenizer
) -> PreparedData:
    return prepare_training_data(smoke_settings, fake_tokenizer)


@pytest.fixture
def search_inputs(
    smoke_settings: SftRunSettings,
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
    prepared: PreparedData,
    session_report_stub: SessionReport,
) -> SearchInputs:
    return SearchInputs(
        settings=smoke_settings,
        tokenizer=tiny_chat_tokenizer,
        prepared=prepared,
        environment=session_report_stub,
    )


@pytest.fixture
def fake_training(
    monkeypatch: pytest.MonkeyPatch, tiny_lora_model_factory: Callable[[], PeftModel]
) -> FakeTrainingCalls:
    calls = FakeTrainingCalls()

    def load_stub_session(
        settings: SftRunSettings,
        profile: TrainProfile,
        tokenizer: PreTrainedTokenizerBase,
        training_max_length: int,
    ) -> TrainingSession:
        calls.loads.append(profile)
        calls.load_lengths.append(training_max_length)
        return build_stub_session(tiny_lora_model_factory())

    def pop_trainer_outcome(
        build_trainer: object, checkpoint: str | None, expected_global_step: int
    ) -> TrainingOutcome:
        calls.resume_checkpoints.append(checkpoint)
        if isinstance(build_trainer, partial) and isinstance(
            build_trainer.args[0], SftTrainerParts
        ):
            calls.trainer_parts.append(build_trainer.args[0])
        return calls.trainer_outcomes.pop(0)

    def release_with_ample_vram() -> FreeVramReport:
        calls.releases += 1
        return FreeVramReport(free_vram_gib=22.0, total_vram_gib=22.5)

    monkeypatch.setattr(smoke_pipeline, "load_training_session", load_stub_session)
    monkeypatch.setattr(smoke_pipeline, "build_sft_trainer", build_unused_trainer)
    monkeypatch.setattr(smoke_pipeline, "run_trainer", pop_trainer_outcome)
    monkeypatch.setattr(smoke_pipeline, "release_gpu_memory", release_with_ample_vram)
    return calls


def test_build_run_paths_follows_run_layout(tmp_path: Path) -> None:
    run_paths = build_run_paths(tmp_path / "run-1", tmp_path)

    assert run_paths.run_id == "run-1"

    assert (
        run_paths.dataset_manifest_path == tmp_path / "run-1" / "dataset_manifest.json"
    )
    assert run_paths.run_manifest_path == tmp_path / "run-1" / "run_manifest.json"
    assert run_paths.checkpoint_dir.name == "checkpoints"
    assert run_paths.final_adapter_dir.name == "final_adapter"
    assert run_paths.hub_download_dir.name == "hub_download"
    assert run_paths.trainer_end_log_path == (
        tmp_path / "run-1" / "trainer_end_log_history.json"
    )


def test_build_profile_run_label_and_check_status_helpers() -> None:
    assert build_profile_run_label(TrainProfile(8, 2, 64, 64)) == "b8x2-r64"
    assert build_profile_run_label(TrainProfile(1, 16, 16, 16)) == "b1x16-r16"
    assert convert_passed_to_check_status(True) == "passed"
    assert convert_passed_to_check_status(False) == "failed"


def test_split_source_rows_keeps_valid_rows_and_reports_reasons(
    smoke_settings: SftRunSettings,
    smoke_dataset_path: Path,
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    source_rows = read_jsonl_rows(smoke_dataset_path, {})

    prepared_rows, excluded_rows = split_source_rows(
        source_rows, fake_tokenizer, smoke_settings
    )

    assert len(prepared_rows) == 9
    assert [row["row_number"] for row in excluded_rows] == [5, 6, 7]
    assert [row["reason"].split(":")[0] for row in excluded_rows] == [
        "parse_error",
        "missing_fields",
        "token_limit",
    ]
    assert excluded_rows[2]["record_id"] == "too-long"
    assert [row["token_count"] is None for row in excluded_rows] == [
        True,
        True,
        False,
    ]


def test_summarize_dataset_rows_counts_turns_and_header_origins_of_valid_rows(
    smoke_settings: SftRunSettings,
    dialog_dataset_path: Path,
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    source_rows = read_jsonl_rows(dialog_dataset_path, {})
    prepared_rows, excluded_rows = split_source_rows(
        source_rows, fake_tokenizer, smoke_settings
    )

    row_summary = summarize_dataset_rows(
        source_rows,
        prepared_rows,
        excluded_rows,
        [prepared_row.row_number for prepared_row in prepared_rows],
        smoke_settings.max_total_tokens,
    )

    assert (row_summary.total_samples, row_summary.valid_samples) == (
        len(source_rows),
        len(DIALOG_VALID_ROW_NUMBERS),
    )
    assert row_summary.excluded_rows == excluded_rows
    assert row_summary.over_limit_rows == []
    assert row_summary.conversation_turn_counts == {
        "three_turn_rows": 2,
        "five_turn_rows": 2,
    }
    assert row_summary.context_header_origins == {
        "source_from_row": 1,
        "source_from_company_doc_type": 3,
        "source_from_index_chunk": 0,
        "title_from_row": 1,
        "title_from_heading": 2,
        "title_from_index_chunk": 0,
        "title_missing": 1,
        "pages_from_row": 1,
        "pages_from_index_chunk": 0,
        "pages_missing": 3,
    }


def test_prepare_training_data_orders_rows_and_builds_dataset_manifest(
    smoke_dataset_path: Path, prepared: PreparedData
) -> None:
    manifest = prepared.dataset_manifest

    assert (
        manifest["total_samples"],
        manifest["valid_samples"],
        manifest["excluded_samples"],
    ) == (
        12,
        9,
        3,
    )
    assert manifest["file_sha256"] == compute_file_sha256(smoke_dataset_path)
    assert prepared.selected_row_numbers[0] == 3
    assert sorted(prepared.selected_row_numbers) == [1, 2, 3, 8, 9, 10, 11, 12, 13]
    assert prepared.template_alignment["passed"] is True
    assert prepared.longest_example_length == len(
        prepared.ordered_rows[0].example.input_ids
    )
    assert prepared.end_of_turn_id == 2
    assert manifest.get("conversation_turn_counts") == {
        "three_turn_rows": 9,
        "five_turn_rows": 0,
    }
    assert manifest.get("context_header_origins") == {
        "source_from_row": 0,
        "source_from_company_doc_type": 9,
        "source_from_index_chunk": 0,
        "title_from_row": 0,
        "title_from_heading": 0,
        "title_from_index_chunk": 0,
        "title_missing": 9,
        "pages_from_row": 0,
        "pages_from_index_chunk": 0,
        "pages_missing": 9,
    }


def build_dialog_settings(
    smoke_settings: SftRunSettings, dialog_dataset_path: Path
) -> SftRunSettings:
    return dataclasses.replace(smoke_settings, dataset_path=str(dialog_dataset_path))


def test_prepare_training_data_builds_three_and_five_turn_rows_from_plain_answers(
    smoke_settings: SftRunSettings,
    dialog_dataset_path: Path,
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    dialog_prepared = prepare_training_data(
        build_dialog_settings(smoke_settings, dialog_dataset_path), fake_tokenizer
    )

    manifest = dialog_prepared.dataset_manifest
    prepared_by_number = {
        prepared_row.row_number: prepared_row
        for prepared_row in dialog_prepared.ordered_rows
    }
    asked_example = prepared_by_number[2].example
    assert sorted(dialog_prepared.selected_row_numbers) == DIALOG_VALID_ROW_NUMBERS
    assert [
        excluded_row["reason"].partition(":")[0]
        for excluded_row in manifest["excluded_rows"]
    ] == DIALOG_EXCLUDED_REASON_CODES
    assert manifest.get("conversation_turn_counts") == {
        "three_turn_rows": 2,
        "five_turn_rows": 2,
    }
    assert manifest.get("context_header_origins") == {
        "source_from_row": 1,
        "source_from_company_doc_type": 3,
        "source_from_index_chunk": 0,
        "title_from_row": 1,
        "title_from_heading": 2,
        "title_from_index_chunk": 0,
        "title_missing": 1,
        "pages_from_row": 1,
        "pages_from_index_chunk": 0,
        "pages_missing": 3,
    }
    assert json.loads(
        fake_tokenizer.decode(
            asked_example.labels[asked_example.prompt_length :]
        ).removesuffix("<|im_end|>")
    ) == {
        "status": "answered",
        "answer": "다라해운 공시에 따르면 확인되는 값입니다.",
        "source_ids": ["S1"],
    }


def change_clarification_message(monkeypatch: pytest.MonkeyPatch) -> None:
    changed_message = "어느 회사의 공시인지 알려 주세요."
    monkeypatch.setattr(
        answer_prompt, "COMPANY_NAME_CLARIFICATION_MESSAGE", changed_message
    )
    monkeypatch.setattr(
        conversation_turns, "COMPANY_NAME_CLARIFICATION_MESSAGE", changed_message
    )


def change_source_file_name_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(context_headers, "SOURCE_NAME_SEPARATOR", "-")


def build_cited_plain_answer_payload(
    answer_text: str, source_id: str
) -> dict[str, JsonValue]:
    return {
        "status": "answered",
        "answer": f"{answer_text} ({source_id})",
        "source_ids": [source_id],
    }


def change_plain_answer_conversion(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        chat_tokenization,
        "build_plain_answer_payload",
        build_cited_plain_answer_payload,
    )


@dataclass(frozen=True)
class ExampleRuleChange:
    apply: Callable[[pytest.MonkeyPatch], None]
    expected_reasons: tuple[str, ...]


@pytest.fixture
def dialog_inputs(
    search_inputs: SearchInputs, dialog_dataset_path: Path
) -> SearchInputs:
    return rebuild_search_inputs(
        search_inputs,
        build_dialog_settings(search_inputs.settings, dialog_dataset_path),
    )


@pytest.mark.parametrize(
    "rule_change",
    [
        ExampleRuleChange(
            change_clarification_message,
            ("clarification_message_sha256", "training_examples_sha256"),
        ),
        ExampleRuleChange(change_source_file_name_rule, ("training_examples_sha256",)),
        ExampleRuleChange(
            change_plain_answer_conversion, ("training_examples_sha256",)
        ),
    ],
    ids=["clarification_message", "source_file_name", "plain_answer_conversion"],
)
def test_resume_run_blocks_when_dialog_header_or_conversion_rule_changes(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    dialog_inputs: SearchInputs,
    rule_change: ExampleRuleChange,
) -> None:
    run_paths = run_passed_attempt_with_checkpoint(fake_training, dialog_inputs)
    manifest_bytes_before = read_manifest_bytes(run_paths)
    rule_change.apply(monkeypatch)
    changed_inputs = rebuild_search_inputs(dialog_inputs, dialog_inputs.settings)

    with pytest.raises(ResumeMismatchError) as raised:
        resume_from_run_dir(changed_inputs, run_paths)

    assert str(raised.value).startswith("재개를 중단한다.")
    for expected_reason in rule_change.expected_reasons:
        assert expected_reason in str(raised.value)
    assert fake_training.resume_checkpoints == [None]
    assert read_manifest_bytes(run_paths) == manifest_bytes_before


def write_boundary_dataset(
    tmp_path: Path, fake_tokenizer: FakeQwenTokenizer, settings: SftRunSettings
) -> Path:
    base_record = build_smoke_record("base", 0)
    base_context_length = len(fake_tokenizer.encode("가", add_special_tokens=False))
    probe_path = tmp_path / "probe.jsonl"
    probe_path.write_text(
        json.dumps({**base_record, "context": "가"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    probe_length = len(
        prepare_training_data(
            dataclasses.replace(settings, dataset_path=str(probe_path)), fake_tokenizer
        )
        .ordered_rows[0]
        .example.input_ids
    )
    fitting_context = "가" * (
        settings.max_total_tokens - probe_length + base_context_length
    )
    boundary_records = [
        {**base_record, "id": "fits", "context": fitting_context},
        {**base_record, "id": "over", "context": fitting_context + "가"},
        build_smoke_record("short", 2),
    ]
    dataset_path = tmp_path / "boundary.jsonl"
    dataset_path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False) + "\n" for record in boundary_records
        ),
        encoding="utf-8",
    )
    return dataset_path


def prepare_boundary_data(
    tmp_path: Path, fake_tokenizer: FakeQwenTokenizer, include_over_limit: bool
) -> tuple[SftRunSettings, PreparedData]:
    default_settings = SftRunSettings(
        dataset_path="unused.jsonl", dataset_type="raw_test"
    )
    boundary_settings = dataclasses.replace(
        default_settings,
        dataset_path=str(
            write_boundary_dataset(tmp_path, fake_tokenizer, default_settings)
        ),
        include_over_limit_samples=include_over_limit,
    )
    return boundary_settings, prepare_training_data(boundary_settings, fake_tokenizer)


def test_prepare_training_data_includes_4097_token_row_by_default_and_records_it(
    tmp_path: Path, fake_tokenizer: FakeQwenTokenizer
) -> None:
    boundary_settings, boundary_prepared = prepare_boundary_data(
        tmp_path, fake_tokenizer, include_over_limit=True
    )

    manifest = boundary_prepared.dataset_manifest
    token_counts = {
        prepared_row.row_number: len(prepared_row.example.input_ids)
        for prepared_row in boundary_prepared.ordered_rows
    }
    assert SftRunSettings.include_over_limit_samples is True
    assert boundary_settings.max_total_tokens == 4096
    assert sorted(boundary_prepared.selected_row_numbers) == [1, 2, 3]
    assert (token_counts[1], token_counts[2]) == (4096, 4097)
    assert manifest["excluded_rows"] == []
    assert manifest.get("include_over_limit_samples") is True
    assert manifest.get("over_limit_rows") == [
        {"row_number": 2, "record_id": "over", "token_count": 4097, "included": True}
    ]
    assert boundary_prepared.longest_example_length == 4097
    assert boundary_prepared.training_max_length == 4097


def test_prepare_training_data_excludes_4097_token_row_when_option_is_off(
    tmp_path: Path, fake_tokenizer: FakeQwenTokenizer
) -> None:
    boundary_settings, boundary_prepared = prepare_boundary_data(
        tmp_path, fake_tokenizer, include_over_limit=False
    )

    manifest = boundary_prepared.dataset_manifest
    assert boundary_settings.max_total_tokens == 4096
    assert sorted(boundary_prepared.selected_row_numbers) == [1, 3]
    assert boundary_prepared.longest_example_length == 4096
    assert boundary_prepared.training_max_length == 4096
    assert manifest["excluded_rows"] == [
        {
            "row_number": 2,
            "record_id": "over",
            "reason": "token_limit: 합산 4097 토큰 > 상한 4096",
            "token_count": 4097,
            "source": SMOKE_SOURCE,
            "source_status": "derived_unconfirmed",
        }
    ]
    assert manifest.get("include_over_limit_samples") is False
    assert manifest.get("over_limit_rows") == [
        {"row_number": 2, "record_id": "over", "token_count": 4097, "included": False}
    ]
    assert manifest["max_total_tokens"] == 4096


def write_soft_block_oom_attempts(settings: SftRunSettings, file_sha256: str) -> Path:
    attempt_log_path = Path(settings.output_root) / "oom_attempts.json"
    attempt_log_path.parent.mkdir(parents=True, exist_ok=True)
    attempt_log_path.write_text(
        json.dumps(
            [
                {
                    "run_id": f"run-{profile_index}",
                    "search_key": {
                        "model_id": settings.model_id,
                        "model_revision": settings.model_revision,
                        "max_total_tokens": settings.max_total_tokens,
                        "file_sha256": file_sha256,
                        "over_limit_included": True,
                    },
                    "profile_index": profile_index,
                    "profile": build_profile_record(old_profile),
                    "label": f"fallback-{profile_index}",
                    "reason": None,
                    "outcome": "oom",
                    "failure_stage": "training",
                    "peak_vram_gib": None,
                    "peak_vram_basis": None,
                    "first_step_passed": False,
                    "recorded_at": "2026-12-02T03:00:00+00:00",
                }
                for profile_index, old_profile in enumerate(OLD_LADDER_PROFILES)
            ]
        ),
        encoding="utf-8",
    )
    return attempt_log_path


def test_old_oom_attempts_change_neither_data_nor_profile_nor_the_file(
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    settings = search_inputs.settings
    attempt_log_path = write_soft_block_oom_attempts(
        settings, search_inputs.prepared.file_sha256
    )
    attempt_log_bytes = attempt_log_path.read_bytes()
    fake_training.trainer_outcomes = [build_outcome("passed", 2)]

    prepared_with_old_log = prepare_training_data(settings, fake_tokenizer)
    attempt_result = run_attempt(
        dataclasses.replace(search_inputs, prepared=prepared_with_old_log)
    )

    assert prepared_with_old_log.selected_row_numbers == (
        search_inputs.prepared.selected_row_numbers
    )
    assert (
        prepared_with_old_log.dataset_manifest["training_examples_sha256"]
        == search_inputs.prepared.dataset_manifest["training_examples_sha256"]
    )
    assert fake_training.loads == [TrainProfile(8, 2, 64, 64)]
    assert attempt_result.profile == TrainProfile(8, 2, 64, 64)
    assert attempt_log_path.read_bytes() == attempt_log_bytes


def test_prepare_training_data_rejects_file_without_valid_rows(
    tmp_path: Path, fake_tokenizer: FakeQwenTokenizer
) -> None:
    empty_dataset = tmp_path / "empty.jsonl"
    empty_dataset.write_text("{oops\n", encoding="utf-8")
    settings = SftRunSettings(dataset_path=str(empty_dataset), dataset_type="curated")

    with pytest.raises(ValueError, match="유효한 학습 행이 없다"):
        prepare_training_data(settings, fake_tokenizer)


def test_build_data_checks_marks_unmet_sample_and_length_thresholds(
    smoke_settings: SftRunSettings, prepared: PreparedData
) -> None:
    strict_settings = dataclasses.replace(
        smoke_settings,
        min_valid_samples=prepared.dataset_manifest["valid_samples"] + 1,
        long_sample_min_tokens=prepared.longest_example_length + 1,
    )

    data_checks = build_data_checks(strict_settings, prepared)

    assert {
        check_name: check["status"] for check_name, check in data_checks.items()
    } == {
        "template_alignment": "passed",
        "valid_sample_count": "failed",
        "long_sample_in_first_batch": "failed",
    }
    long_sample_detail = data_checks["long_sample_in_first_batch"]["detail"]
    assert isinstance(long_sample_detail, dict)
    assert long_sample_detail["row_number"] == prepared.selected_row_numbers[0]


def test_build_initial_run_manifest_starts_pending_without_hub_results(
    tmp_path: Path,
    smoke_settings: SftRunSettings,
    prepared: PreparedData,
    session_report_stub: SessionReport,
) -> None:
    hub_settings = dataclasses.replace(
        smoke_settings, hub_repo_id="", hub_branch="smoke"
    )
    run_paths = build_run_paths(tmp_path / "run-7", tmp_path)

    run_manifest = build_initial_run_manifest(
        hub_settings,
        prepared,
        TrainProfile(1, 16, 64, 64),
        run_paths,
        session_report_stub,
    )

    assert run_manifest["experiment_id"] == "run-7"
    assert run_manifest["dataset_manifest"] == str(run_paths.dataset_manifest_path)
    assert (run_manifest["status"], run_manifest["training_steps"]) == ("pending", None)
    assert run_manifest["requested_config"]["micro_batch_size"] == 8
    assert run_manifest["actual_config"]["micro_batch_size"] == 1
    assert "profile_label" not in run_manifest["actual_config"]
    assert (
        run_manifest["huggingface_repo_id"],
        run_manifest["huggingface_branch"],
    ) == (
        None,
        "smoke",
    )
    assert {
        run_manifest["upload_status"],
        run_manifest["hub_reload_status"],
        run_manifest["base_weights_restore_status"],
    } == {"not_run"}
    assert run_manifest["environment"] == session_report_stub


def test_start_run_writes_manifests_under_name_and_date_and_refuses_existing_dir(
    monkeypatch: pytest.MonkeyPatch,
    smoke_settings: SftRunSettings,
    prepared: PreparedData,
    session_report_stub: SessionReport,
) -> None:
    monkeypatch.setattr(smoke_pipeline, "build_run_dir", build_run_dir_at_fixed_time)
    profile = TrainProfile(4, 4, 64, 64)

    run_paths = start_run(smoke_settings, prepared, profile, session_report_stub)
    run_manifest = read_run_manifest(run_paths.run_manifest_path)

    assert run_paths.run_dir == (
        Path(smoke_settings.output_root)
        / "lora-sft"
        / "20261203"
        / "151500-raw_test-b4x4-r64"
    )
    assert run_paths.run_id == "lora-sft-20261203-151500-raw_test-b4x4-r64"
    assert run_manifest["experiment_id"] == run_paths.run_id

    assert (
        read_dataset_manifest(run_paths.dataset_manifest_path)
        == prepared.dataset_manifest
    )
    assert run_manifest["status"] == "pending"
    assert run_manifest["selected_row_numbers"] == prepared.selected_row_numbers
    assert run_manifest["requested_config"]["micro_batch_size"] == 8
    assert run_manifest["actual_config"]["micro_batch_size"] == 4
    assert (
        run_manifest["pipeline_checks"]["long_sample_in_first_batch"]["status"]
        == "passed"
    )
    with pytest.raises(FileExistsError):
        start_run(smoke_settings, prepared, profile, session_report_stub)


def build_broken_run_dir(output_root: str | Path, *arguments: object) -> Path:
    return Path(output_root) / "broken-run"


def test_record_pipeline_check_adds_entry_without_dropping_others(
    smoke_settings: SftRunSettings,
    prepared: PreparedData,
    session_report_stub: SessionReport,
) -> None:
    run_paths = start_run(
        smoke_settings,
        prepared,
        build_train_profile(smoke_settings),
        session_report_stub,
    )

    record_pipeline_check(
        run_paths.run_manifest_path, "extra", "unverified", {"note": "x"}
    )

    pipeline_checks = read_run_manifest(run_paths.run_manifest_path)["pipeline_checks"]
    assert pipeline_checks["extra"] == {"status": "unverified", "detail": {"note": "x"}}
    assert "template_alignment" in pipeline_checks


@pytest.mark.parametrize(
    ("quantization_report", "only_lora_trainable", "expected_status"),
    [
        (LOADED_8BIT_REPORT, True, "passed"),
        (LOADED_4BIT_REPORT, True, "failed"),
        (UNQUANTIZED_8BIT_LAYERS_REPORT, True, "failed"),
        (LOADED_8BIT_REPORT, False, "failed"),
    ],
)
def test_record_loaded_model_passes_only_int8_base_with_lora_only_training(
    search_inputs: SearchInputs,
    quantization_report: QuantizationReport,
    only_lora_trainable: bool,
    expected_status: str,
) -> None:
    run_paths = start_run(
        search_inputs.settings,
        search_inputs.prepared,
        build_train_profile(search_inputs.settings),
        search_inputs.environment,
    )
    loaded_session = TrainingSession(
        model=None,
        weight_identity=WeightIdentity("Qwen/Qwen3-14B", "a" * 40),
        quantization_report=quantization_report,
        trainable_report=TrainableParameterReport(
            trainable_parameters=1,
            total_parameters=2,
            trainable_tensor_count=1,
            only_lora_trainable=only_lora_trainable,
        ),
    )

    record_loaded_model(run_paths, loaded_session)

    pipeline_checks = read_run_manifest(run_paths.run_manifest_path)["pipeline_checks"]
    assert pipeline_checks["base_weights_8bit_frozen"]["status"] == expected_status


@pytest.mark.parametrize(
    ("free_vram", "expected"),
    [
        ({"free_vram_gib": 21.0, "total_vram_gib": 22.5}, True),
        ({"free_vram_gib": 15.0, "total_vram_gib": 22.5}, False),
        ({"free_vram_gib": None, "total_vram_gib": None}, True),
    ],
)
def test_has_enough_free_vram_requires_ninety_percent(
    free_vram: FreeVramReport, expected: bool
) -> None:
    assert has_enough_free_vram(free_vram) is expected


def test_rebuild_train_profile_reads_profile_from_actual_config(
    smoke_settings: SftRunSettings,
) -> None:
    profile = TrainProfile(1, 16, 32, 32)

    assert rebuild_train_profile(
        build_actual_config(smoke_settings, profile, smoke_settings.max_total_tokens)
    ) == (profile)


def test_run_profile_attempt_passes_with_default_profile_and_keeps_session(
    fake_training: FakeTrainingCalls, search_inputs: SearchInputs
) -> None:
    fake_training.trainer_outcomes = [build_outcome("passed", 2)]

    result = run_attempt(search_inputs)

    passed_manifest = read_run_manifest(result.run_paths.run_manifest_path)
    assert result.status == "passed"
    assert result.session is not None
    assert result.profile == TrainProfile(8, 2, 64, 64)
    assert "[b8x2-r64] 통과" in result.message
    assert result.run_paths.run_id.startswith("lora-sft-")
    assert result.run_paths.run_dir.name.endswith("-raw_test-b8x2-r64")
    assert fake_training.loads == [TrainProfile(8, 2, 64, 64)]
    assert fake_training.releases == 0
    assert passed_manifest["status"] == "interrupted"
    assert passed_manifest["weight_revision"] == "a" * 40
    assert (
        passed_manifest["pipeline_checks"]["first_optimizer_step"]["status"] == "passed"
    )
    assert (
        passed_manifest["pipeline_checks"]["trainer_batch_preserved"]["status"]
        == "failed"
    )
    assert "vram_released_after_oom" not in passed_manifest["pipeline_checks"]


def read_fixed_peak_vram(basis_description: str) -> PeakVramReading:
    return PeakVramReading(
        peak_reserved_gib=21.5, peak_allocated_gib=20.25, basis=basis_description
    )


def test_run_profile_attempt_records_training_oom_once_and_stops(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
) -> None:
    monkeypatch.setattr(smoke_pipeline, "read_peak_vram", read_fixed_peak_vram)
    fake_training.trainer_outcomes = [
        build_outcome("oom", 0, "OutOfMemoryError: CUDA out of memory"),
        build_outcome("passed", 2),
    ]

    result = run_attempt(search_inputs)

    oom_manifest = read_run_manifest(result.run_paths.run_manifest_path)
    vram_check = oom_manifest["pipeline_checks"]["vram_released_after_oom"]
    first_step_detail = oom_manifest["pipeline_checks"]["first_optimizer_step"][
        "detail"
    ]
    assert (result.status, result.session) == ("oom", None)
    assert fake_training.loads == [TrainProfile(8, 2, 64, 64)]
    assert fake_training.resume_checkpoints == [None]
    assert len(fake_training.trainer_outcomes) == 1
    assert fake_training.releases == 1
    assert (oom_manifest["status"], oom_manifest["failure_stage"]) == (
        "failed",
        "training",
    )
    assert oom_manifest["actual_config"]["micro_batch_size"] == 8
    assert oom_manifest["peak_vram_gib"] == 21.5
    assert oom_manifest["peak_vram_basis"] == smoke_pipeline.ATTEMPT_PEAK_VRAM_BASIS
    assert "peak reserved 21.5 GiB" in result.message
    assert vram_check["status"] == "passed"
    assert vram_check["detail"] == {
        "free_vram_gib": 22.0,
        "total_vram_gib": 22.5,
        "min_free_vram_ratio": 0.9,
    }
    assert isinstance(first_step_detail, dict)
    assert first_step_detail["error_summary"] == "OutOfMemoryError: CUDA out of memory"
    assert "micro_batch_size 를 줄이고" in result.message
    assert "lora_rank·lora_alpha 를 낮추거나" in result.message
    assert "include_over_limit_samples=False" in result.message
    assert "런타임을 다시 시작" not in result.message
    assert (
        len(list(Path(search_inputs.settings.output_root).rglob("run_manifest.json")))
        == 1
    )


def test_run_profile_attempt_records_model_load_oom_once(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
) -> None:
    loaded_profiles: list[TrainProfile] = []

    def raise_load_oom(
        settings: SftRunSettings,
        profile: TrainProfile,
        tokenizer: PreTrainedTokenizerBase,
        training_max_length: int,
    ) -> TrainingSession:
        loaded_profiles.append(profile)
        raise RuntimeError("CUDA out of memory while loading")

    monkeypatch.setattr(smoke_pipeline, "load_training_session", raise_load_oom)

    result = run_attempt(search_inputs)

    oom_manifest = read_run_manifest(result.run_paths.run_manifest_path)
    assert result.status == "oom"
    assert loaded_profiles == [TrainProfile(8, 2, 64, 64)]
    assert fake_training.resume_checkpoints == []
    assert (oom_manifest["status"], oom_manifest["failure_stage"]) == (
        "failed",
        "model_load",
    )
    assert "vram_released_after_oom" in oom_manifest["pipeline_checks"]


def test_run_profile_attempt_asks_for_restart_when_vram_stays_used(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
) -> None:
    def release_with_little_vram() -> FreeVramReport:
        return FreeVramReport(free_vram_gib=10.0, total_vram_gib=22.5)

    monkeypatch.setattr(smoke_pipeline, "release_gpu_memory", release_with_little_vram)
    fake_training.trainer_outcomes = [build_outcome("oom", 0, "OutOfMemoryError: x")]

    result = run_attempt(search_inputs)

    vram_check = read_run_manifest(result.run_paths.run_manifest_path)[
        "pipeline_checks"
    ]["vram_released_after_oom"]
    assert result.status == "oom"
    assert "런타임을 다시 시작" in result.message
    assert "10.0 / 22.5 GiB" in result.message
    assert vram_check["status"] == "failed"
    assert fake_training.loads == [TrainProfile(8, 2, 64, 64)]


def test_run_profile_attempt_uses_configured_profile_once_on_oom(
    fake_training: FakeTrainingCalls, search_inputs: SearchInputs
) -> None:
    configured_settings = dataclasses.replace(
        search_inputs.settings,
        micro_batch_size=2,
        gradient_accumulation_steps=8,
        lora_rank=32,
        lora_alpha=16,
    )
    fake_training.trainer_outcomes = [build_outcome("oom", 0, "OutOfMemoryError: x")]

    result = run_attempt(search_inputs, configured_settings)

    actual_config = read_run_manifest(result.run_paths.run_manifest_path)[
        "actual_config"
    ]
    assert (result.status, result.session) == ("oom", None)
    assert result.profile == TrainProfile(2, 8, 32, 16)
    assert result.message.startswith("[b2x8-r32] oom")
    assert fake_training.loads == [TrainProfile(2, 8, 32, 16)]
    assert fake_training.resume_checkpoints == [None]
    assert (
        actual_config["micro_batch_size"],
        actual_config["gradient_accumulation_steps"],
        actual_config["target_effective_batch_size"],
        actual_config["lora_rank"],
        actual_config["lora_alpha"],
    ) == (2, 8, 16, 32, 16)


@pytest.mark.parametrize(
    ("free_vram", "expect_restart"),
    [
        ({"free_vram_gib": 21.0, "total_vram_gib": 22.5}, False),
        ({"free_vram_gib": 15.0, "total_vram_gib": 22.5}, True),
    ],
)
def test_build_oom_guidance_adds_restart_only_when_vram_stays_used(
    free_vram: FreeVramReport, expect_restart: bool
) -> None:
    guidance = build_oom_guidance(free_vram)

    assert "gradient_accumulation_steps 를 늘리거나" in guidance
    assert ("런타임을 다시 시작" in guidance) is expect_restart


def test_run_profile_attempt_marks_manifest_failed_on_unexpected_error(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
) -> None:
    def raise_unexpected_error(
        build_trainer: object, checkpoint: str | None, expected_global_step: int
    ) -> None:
        raise ValueError("unexpected")

    monkeypatch.setattr(smoke_pipeline, "run_trainer", raise_unexpected_error)
    monkeypatch.setattr(smoke_pipeline, "build_run_dir", build_broken_run_dir)

    with pytest.raises(ValueError, match="unexpected"):
        run_attempt(search_inputs)

    run_manifest = read_run_manifest(
        build_run_paths(
            search_inputs.settings.output_root + "/broken-run",
            search_inputs.settings.output_root,
        ).run_manifest_path
    )
    assert (run_manifest["status"], run_manifest["failure_stage"]) == (
        "failed",
        "unexpected_error",
    )


def test_resume_run_requires_passed_attempt_or_resume_dir(
    search_inputs: SearchInputs,
) -> None:
    with pytest.raises(ValueError, match="재개할 실행이 없다"):
        resume_run(
            search_inputs.settings,
            search_inputs.tokenizer,
            search_inputs.prepared,
            search_inputs.environment,
            None,
        )


def assert_stopped_at_checkpoint_two_with_passed_checks(
    stopped_manifest: RunManifest,
) -> None:
    stopped_checkpoint_path = stopped_manifest["checkpoint_path"]
    assert (stopped_manifest["status"], stopped_manifest["training_steps"]) == (
        "interrupted",
        2,
    )
    assert stopped_checkpoint_path is not None
    assert stopped_checkpoint_path.endswith("checkpoint-2")
    for check_name in (
        "first_optimizer_step",
        "trainer_batch_preserved",
        "checkpoint_saved",
    ):
        assert stopped_manifest["pipeline_checks"][check_name]["status"] == "passed", (
            check_name
        )
    assert summarize_batch_check(stopped_manifest) == (8, 8, [])


def assert_resume_completed_at_step_three(
    resume_result: smoke_pipeline.ResumeResult,
) -> None:
    assert (resume_result.global_step, resume_result.reached_total_steps) == (3, True)
    completed_manifest = read_run_manifest(resume_result.run_paths.run_manifest_path)
    assert completed_manifest["status"] == "completed"
    assert (
        completed_manifest["pipeline_checks"]["final_checkpoint_saved"]["status"]
        == "passed"
    )


def assert_reordered_resume_blocked_without_manifest_change(
    smoke_settings: SftRunSettings,
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
    session_report_stub: SessionReport,
    completed_run_dir: Path,
) -> None:
    completed_manifest_path = build_run_paths(
        completed_run_dir, smoke_settings.output_root
    ).run_manifest_path
    reordered_settings = dataclasses.replace(
        smoke_settings,
        data_seed=smoke_settings.data_seed + 1,
        resume_run_dir=str(completed_run_dir),
    )
    manifest_text_before = completed_manifest_path.read_text(encoding="utf-8")
    with pytest.raises(ResumeMismatchError, match="selected_row_numbers"):
        resume_run(
            reordered_settings,
            tiny_chat_tokenizer,
            prepare_training_data(reordered_settings, tiny_chat_tokenizer),
            session_report_stub,
            None,
        )
    manifest_text_after = completed_manifest_path.read_text(encoding="utf-8")
    assert manifest_text_after == manifest_text_before
    assert json.loads(manifest_text_after)["training_steps"] == 3


def assert_training_log_keeps_steps_before_and_after_resume(
    run_paths: smoke_pipeline.RunPaths,
) -> None:
    checkpoint_log = build_training_log(
        run_paths.checkpoint_dir, 3, run_paths.trainer_end_log_path
    )
    trainer_end_entries = read_trainer_end_log_entries(run_paths.trainer_end_log_path)
    (run_paths.checkpoint_dir / "checkpoint-3" / "trainer_state.json").unlink()
    fallback_log = build_training_log(
        run_paths.checkpoint_dir, 3, run_paths.trainer_end_log_path
    )

    assert checkpoint_log["source"] == "checkpoints/checkpoint-3/trainer_state.json"
    assert [entry["step"] for entry in checkpoint_log["entries"]] == [1, 2, 3]
    assert all(entry["loss"] is not None for entry in checkpoint_log["entries"])
    assert trainer_end_entries == checkpoint_log["entries"]
    assert fallback_log["source"] == TRAINER_END_LOG_SOURCE
    assert fallback_log["entries"] == checkpoint_log["entries"]


def test_smoke_flow_trains_stops_resumes_and_blocks_changed_selection_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
    smoke_settings: SftRunSettings,
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
    tiny_lora_model_factory: Callable[[], PeftModel],
    session_report_stub: SessionReport,
) -> None:
    def load_tiny_session(
        settings: SftRunSettings,
        profile: TrainProfile,
        tokenizer: PreTrainedTokenizerBase,
        training_max_length: int,
    ) -> TrainingSession:
        return build_stub_session(tiny_lora_model_factory())

    monkeypatch.setattr(SFTTrainer, "compute_loss", Trainer.compute_loss)
    monkeypatch.setattr(smoke_pipeline, "load_training_session", load_tiny_session)
    prepared_data = prepare_training_data(smoke_settings, tiny_chat_tokenizer)

    attempt_result = run_profile_attempt(
        smoke_settings, tiny_chat_tokenizer, prepared_data, session_report_stub
    )
    assert attempt_result.status == "passed", attempt_result.message
    stopped_manifest = read_run_manifest(attempt_result.run_paths.run_manifest_path)
    assert stopped_manifest["actual_config"]["training_max_length"] == (
        prepared_data.training_max_length
    )
    assert prepared_data.training_max_length == smoke_settings.max_total_tokens
    resume_result = resume_run(
        smoke_settings,
        tiny_chat_tokenizer,
        prepared_data,
        session_report_stub,
        attempt_result,
    )
    rejection_check = verify_resume_rejection(prepared_data, resume_result.run_paths)

    assert_stopped_at_checkpoint_two_with_passed_checks(stopped_manifest)
    assert_resume_completed_at_step_three(resume_result)
    assert rejection_check["passed"] is True

    assert_reordered_resume_blocked_without_manifest_change(
        smoke_settings,
        tiny_chat_tokenizer,
        session_report_stub,
        resume_result.run_paths.run_dir,
    )
    assert_training_log_keeps_steps_before_and_after_resume(resume_result.run_paths)


@pytest.mark.parametrize(
    ("stop_step", "total_steps", "expected_step"),
    [(2, 3, 2), (None, 3, 3), (5, 3, 3)],
)
def test_compute_first_segment_target_step_uses_stop_step_within_total(
    smoke_settings: SftRunSettings,
    stop_step: int | None,
    total_steps: int,
    expected_step: int,
) -> None:
    settings = dataclasses.replace(
        smoke_settings,
        stop_after_checkpoint_step=stop_step,
        total_steps=total_steps,
    )

    assert compute_first_segment_target_step(settings) == expected_step


def test_run_profile_attempt_stops_after_trainer_build_oom(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
) -> None:
    build_calls: list[object] = []

    def raise_build_oom(*arguments: object) -> StateOnlyTrainer:
        build_calls.append(arguments)
        raise RuntimeError("CUDA out of memory while building trainer")

    monkeypatch.setattr(smoke_pipeline, "build_sft_trainer", raise_build_oom)
    monkeypatch.setattr(smoke_pipeline, "run_trainer", sft_training.run_trainer)

    result = run_attempt(search_inputs)

    assert result.status == "oom"
    assert len(build_calls) == 1
    assert fake_training.loads == [TrainProfile(8, 2, 64, 64)]
    assert read_run_manifest(result.run_paths.run_manifest_path)["failure_stage"] == (
        "training"
    )


def test_run_profile_attempt_fails_when_first_segment_misses_stop_step(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
) -> None:
    short_trainer = StateOnlyTrainer(
        TrainerState(global_step=1, log_history=[{"loss": 1.4, "step": 1}])
    )

    def build_short_trainer(*arguments: object) -> StateOnlyTrainer:
        return short_trainer

    monkeypatch.setattr(smoke_pipeline, "build_sft_trainer", build_short_trainer)
    monkeypatch.setattr(smoke_pipeline, "run_trainer", sft_training.run_trainer)

    result = run_attempt(search_inputs)

    assert result.status == "failed"
    run_manifest = read_run_manifest(result.run_paths.run_manifest_path)
    assert (run_manifest["status"], run_manifest["failure_stage"]) == (
        "failed",
        "training",
    )
    assert "step_shortfall" in result.message


def test_resume_run_rejects_changed_field_mapping_with_same_selection(
    tmp_path: Path,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
) -> None:
    original_settings = dataclasses.replace(
        search_inputs.settings, dataset_path=str(write_alt_answer_dataset(tmp_path))
    )
    original_inputs = rebuild_search_inputs(search_inputs, original_settings)
    run_paths = run_passed_attempt_with_checkpoint(fake_training, original_inputs)
    remapped_settings = dataclasses.replace(
        original_settings,
        field_mapping={
            "alt_answer": "reference_answer",
            "reference_answer": "unused_answer",
        },
    )
    remapped_inputs = rebuild_search_inputs(search_inputs, remapped_settings)
    manifest_text_before = run_paths.run_manifest_path.read_text(encoding="utf-8")

    with pytest.raises(ResumeMismatchError) as raised:
        resume_from_run_dir(remapped_inputs, run_paths)

    assert (
        remapped_inputs.prepared.selected_row_numbers
        == original_inputs.prepared.selected_row_numbers
    )
    assert (
        remapped_inputs.prepared.ordered_rows[0].record.reference_answer
        != original_inputs.prepared.ordered_rows[0].record.reference_answer
    )
    assert "field_mapping" in str(raised.value)
    assert "training_examples_sha256" in str(raised.value)
    assert "selected_row_numbers" not in str(raised.value)
    assert fake_training.resume_checkpoints == [None]
    assert run_paths.run_manifest_path.read_text(encoding="utf-8") == (
        manifest_text_before
    )


def test_resume_run_blocks_mismatched_base_weights_before_training(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
    tiny_lora_model_factory: Callable[[], PeftModel],
) -> None:
    run_paths = run_passed_attempt_with_checkpoint(fake_training, search_inputs)
    released_models: list[TrainingSession] = []

    def load_other_revision(
        settings: SftRunSettings,
        profile: TrainProfile,
        tokenizer: PreTrainedTokenizerBase,
        training_max_length: int,
    ) -> TrainingSession:
        session = build_stub_session(tiny_lora_model_factory())
        session.weight_identity = WeightIdentity("Qwen/Qwen3-14B", "b" * 40)
        released_models.append(session)
        return session

    monkeypatch.setattr(smoke_pipeline, "load_training_session", load_other_revision)
    manifest_text_before = run_paths.run_manifest_path.read_text(encoding="utf-8")

    with pytest.raises(ResumeMismatchError, match="기반 가중치"):
        resume_from_run_dir(search_inputs, run_paths)

    assert fake_training.resume_checkpoints == [None]
    assert released_models[0].model is None
    assert run_paths.run_manifest_path.read_text(encoding="utf-8") == (
        manifest_text_before
    )


def record_as_4bit_nf4_run(run_paths: smoke_pipeline.RunPaths) -> None:
    run_values = json.loads(run_paths.run_manifest_path.read_text(encoding="utf-8"))
    for config_name in ("requested_config", "actual_config"):
        run_values[config_name]["quantization"] = "nf4"
    run_paths.run_manifest_path.write_text(json.dumps(run_values), encoding="utf-8")


def test_resume_run_blocks_4bit_nf4_run_before_loading_model(
    fake_training: FakeTrainingCalls, search_inputs: SearchInputs
) -> None:
    run_paths = run_passed_attempt_with_checkpoint(fake_training, search_inputs)
    record_as_4bit_nf4_run(run_paths)
    manifest_bytes_before = [
        run_paths.dataset_manifest_path.read_bytes(),
        run_paths.run_manifest_path.read_bytes(),
    ]

    with pytest.raises(ResumeMismatchError) as raised:
        resume_from_run_dir(search_inputs, run_paths)

    assert "'nf4'(4bit)" in str(raised.value)
    assert "'int8'(8bit)" in str(raised.value)
    assert "resume_run_dir 를 None 으로 바꿔 8번부터 새 8bit 실행" in str(raised.value)
    assert "actual_config.quantization" not in str(raised.value)
    assert fake_training.loads == [TrainProfile(8, 2, 64, 64)]
    assert fake_training.resume_checkpoints == [None]
    assert [
        run_paths.dataset_manifest_path.read_bytes(),
        run_paths.run_manifest_path.read_bytes(),
    ] == manifest_bytes_before


def test_resume_run_allows_unverified_base_weights_and_records_them(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
    tiny_lora_model_factory: Callable[[], PeftModel],
) -> None:
    run_paths = run_passed_attempt_with_checkpoint(fake_training, search_inputs)

    def load_without_revision(
        settings: SftRunSettings,
        profile: TrainProfile,
        tokenizer: PreTrainedTokenizerBase,
        training_max_length: int,
    ) -> TrainingSession:
        session = build_stub_session(tiny_lora_model_factory())
        session.weight_identity = WeightIdentity("Qwen/Qwen3-14B", None)
        return session

    monkeypatch.setattr(smoke_pipeline, "load_training_session", load_without_revision)
    fake_training.trainer_outcomes = [build_outcome("passed", 3)]

    resume_result = resume_from_run_dir(search_inputs, run_paths)

    resume_detail = read_run_manifest(run_paths.run_manifest_path)["pipeline_checks"][
        "resume_global_step"
    ]["detail"]
    assert resume_result.reached_total_steps is True
    assert isinstance(resume_detail, dict)
    assert resume_detail["base_weights_match"] == "unverified"


def test_resume_run_uses_newest_complete_checkpoint_and_records_skipped(
    fake_training: FakeTrainingCalls, search_inputs: SearchInputs
) -> None:
    run_paths = run_passed_attempt_with_checkpoint(fake_training, search_inputs)
    incomplete_checkpoint = write_checkpoint(
        run_paths, 3, REQUIRED_CHECKPOINT_FILES[:2]
    )
    fake_training.trainer_outcomes = [build_outcome("passed", 3)]

    resume_from_run_dir(search_inputs, run_paths)

    resume_detail = read_run_manifest(run_paths.run_manifest_path)["pipeline_checks"][
        "resume_global_step"
    ]["detail"]
    complete_checkpoint = str(run_paths.checkpoint_dir / "checkpoint-2")
    assert fake_training.resume_checkpoints[-1] == complete_checkpoint
    assert isinstance(resume_detail, dict)
    assert resume_detail["resumed_from"] == complete_checkpoint
    assert resume_detail["skipped_incomplete_checkpoints"] == [
        str(incomplete_checkpoint)
    ]


def test_resume_run_reports_when_no_checkpoint_is_complete(
    fake_training: FakeTrainingCalls, search_inputs: SearchInputs
) -> None:
    fake_training.trainer_outcomes = [build_outcome("passed", 2)]
    attempt_result = run_attempt(search_inputs)
    write_checkpoint(attempt_result.run_paths, 2, REQUIRED_CHECKPOINT_FILES[:1])

    with pytest.raises(FileNotFoundError, match="checkpoint-2"):
        resume_from_run_dir(search_inputs, attempt_result.run_paths)


def test_resume_run_uses_saved_profile_even_if_settings_profile_changes(
    fake_training: FakeTrainingCalls, search_inputs: SearchInputs
) -> None:
    run_paths = run_passed_attempt_with_checkpoint(fake_training, search_inputs)
    changed_inputs = dataclasses.replace(
        search_inputs,
        settings=dataclasses.replace(
            search_inputs.settings,
            micro_batch_size=1,
            gradient_accumulation_steps=16,
            lora_rank=16,
            lora_alpha=16,
        ),
    )
    fake_training.trainer_outcomes = [build_outcome("passed", 3)]

    resume_result = resume_from_run_dir(changed_inputs, run_paths)

    completed_manifest = read_run_manifest(run_paths.run_manifest_path)
    assert resume_result.reached_total_steps is True
    assert fake_training.loads == [TrainProfile(8, 2, 64, 64)] * 2
    assert completed_manifest["actual_config"]["micro_batch_size"] == 8
    assert completed_manifest["actual_config"]["lora_rank"] == 64


def test_resume_run_accepts_legacy_profile_keys_without_rewriting_them(
    fake_training: FakeTrainingCalls, search_inputs: SearchInputs
) -> None:
    run_paths = run_passed_attempt_with_checkpoint(fake_training, search_inputs)
    add_legacy_profile_keys(run_paths.run_dir)
    run_manifest_bytes = run_paths.run_manifest_path.read_bytes()

    validate_resume_inputs(
        run_paths.run_dir,
        search_inputs.prepared.dataset_manifest,
        search_inputs.prepared.selected_row_numbers,
        build_actual_config(
            search_inputs.settings,
            rebuild_train_profile(
                read_run_manifest(run_paths.run_manifest_path)["actual_config"]
            ),
            search_inputs.prepared.training_max_length,
        ),
    )
    assert run_paths.run_manifest_path.read_bytes() == run_manifest_bytes
    fake_training.trainer_outcomes = [build_outcome("passed", 3)]
    resume_result = resume_from_run_dir(search_inputs, run_paths)

    completed_manifest = read_run_manifest(run_paths.run_manifest_path)
    assert resume_result.reached_total_steps is True
    assert fake_training.loads == [TrainProfile(8, 2, 64, 64)] * 2
    assert "profile_label" in completed_manifest["actual_config"]


def read_manifest_bytes(run_paths: smoke_pipeline.RunPaths) -> list[bytes]:
    return [
        run_paths.dataset_manifest_path.read_bytes(),
        run_paths.run_manifest_path.read_bytes(),
    ]


def test_run_profile_attempt_feeds_over_limit_row_to_model_and_trainer_untruncated(
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    including_settings = dataclasses.replace(
        search_inputs.settings, include_over_limit_samples=True
    )
    including_prepared = prepare_training_data(including_settings, fake_tokenizer)
    fake_training.trainer_outcomes = [build_outcome("passed", 2)]

    result = run_attempt(
        dataclasses.replace(
            search_inputs, settings=including_settings, prepared=including_prepared
        )
    )

    longest_row = including_prepared.ordered_rows[0]
    training_max_length = including_prepared.training_max_length
    assert longest_row.row_number == TOO_LONG_ROW_NUMBER
    assert training_max_length == len(longest_row.example.input_ids)
    assert training_max_length > including_settings.max_total_tokens
    assert including_prepared.dataset_manifest.get("over_limit_rows") == [
        {
            "row_number": TOO_LONG_ROW_NUMBER,
            "record_id": "too-long",
            "token_count": training_max_length,
            "included": True,
        }
    ]
    assert fake_training.load_lengths == [training_max_length]
    trainer_parts = fake_training.trainer_parts[0]
    assert trainer_parts.training_max_length == training_max_length
    assert trainer_parts.ordered_rows[0].example == longest_row.example
    assert read_run_manifest(result.run_paths.run_manifest_path)["actual_config"][
        "training_max_length"
    ] == (training_max_length)


def test_resume_run_blocks_previous_format_run_and_explains_missing_fields(
    fake_training: FakeTrainingCalls, search_inputs: SearchInputs
) -> None:
    run_paths = run_passed_attempt_with_checkpoint(fake_training, search_inputs)
    rewrite_as_previous_format_manifests(run_paths.run_dir)
    manifest_bytes_before = read_manifest_bytes(run_paths)

    with pytest.raises(ResumeMismatchError) as raised:
        resume_from_run_dir(search_inputs, run_paths)

    for expected_reason in (
        "include_over_limit_samples: 기록 None / 현재 False",
        f"prompt_version: 기록 None / 현재 {PROMPT_VERSION!r}",
        "system_instruction_sha256: 기록 None / 현재 '",
        "actual_config.training_max_length: 기록 None / 현재 "
        f"{search_inputs.prepared.training_max_length}",
    ):
        assert expected_reason in str(raised.value)
    assert fake_training.loads == [TrainProfile(8, 2, 64, 64)]
    assert fake_training.resume_checkpoints == [None]
    assert read_manifest_bytes(run_paths) == manifest_bytes_before


def test_resume_run_blocks_when_over_limit_policy_changes(
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    run_paths = run_passed_attempt_with_checkpoint(fake_training, search_inputs)
    including_settings = dataclasses.replace(
        search_inputs.settings, include_over_limit_samples=True
    )
    including_inputs = dataclasses.replace(
        search_inputs,
        settings=including_settings,
        prepared=prepare_training_data(including_settings, fake_tokenizer),
    )
    manifest_bytes_before = read_manifest_bytes(run_paths)

    with pytest.raises(ResumeMismatchError) as raised:
        resume_from_run_dir(including_inputs, run_paths)

    assert TOO_LONG_ROW_NUMBER in including_inputs.prepared.selected_row_numbers
    for expected_reason in (
        "include_over_limit_samples: 기록 False / 현재 True",
        "training_examples_sha256",
        "selected_row_numbers",
        "actual_config.training_max_length: 기록 "
        f"{search_inputs.prepared.training_max_length} / 현재 "
        f"{including_inputs.prepared.training_max_length}",
    ):
        assert expected_reason in str(raised.value)
    assert fake_training.resume_checkpoints == [None]
    assert read_manifest_bytes(run_paths) == manifest_bytes_before


def test_resume_run_blocks_when_serving_prompt_changes(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    run_paths = run_passed_attempt_with_checkpoint(fake_training, search_inputs)
    monkeypatch.setattr(
        chat_tokenization, "SYSTEM_INSTRUCTION", CHANGED_SYSTEM_INSTRUCTION
    )
    monkeypatch.setattr(answer_prompt, "SYSTEM_INSTRUCTION", CHANGED_SYSTEM_INSTRUCTION)
    monkeypatch.setattr(manifests, "PROMPT_VERSION", CHANGED_PROMPT_VERSION)
    changed_prompt_inputs = dataclasses.replace(
        search_inputs,
        prepared=prepare_training_data(search_inputs.settings, fake_tokenizer),
    )
    manifest_bytes_before = read_manifest_bytes(run_paths)

    with pytest.raises(ResumeMismatchError) as raised:
        resume_from_run_dir(changed_prompt_inputs, run_paths)

    assert (
        changed_prompt_inputs.prepared.selected_row_numbers
        == search_inputs.prepared.selected_row_numbers
    )
    for expected_reason in (
        f"prompt_version: 기록 {PROMPT_VERSION!r} / 현재 {CHANGED_PROMPT_VERSION!r}",
        "system_instruction_sha256",
        "training_examples_sha256",
    ):
        assert expected_reason in str(raised.value)
    assert "selected_row_numbers" not in str(raised.value)
    assert fake_training.resume_checkpoints == [None]
    assert read_manifest_bytes(run_paths) == manifest_bytes_before


@dataclass(frozen=True)
class SourcePolicyPaths:
    dataset_path: Path
    index_path: Path


@pytest.fixture
def source_policy_paths(tmp_path: Path) -> SourcePolicyPaths:
    dataset_path = tmp_path / "source_policy.jsonl"
    dataset_path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False) + "\n"
            for record in SOURCE_POLICY_RECORDS
        ),
        encoding="utf-8",
    )
    return SourcePolicyPaths(
        dataset_path=dataset_path,
        index_path=write_index_chunks_file(
            tmp_path / "findart.json",
            [INDEX_BY_ID_CHUNK, INDEX_BY_TEXT_CHUNK, INDEX_OTHER_TEXT_CHUNK],
        ),
    )


def prepare_source_policy_data(
    smoke_settings: SftRunSettings,
    source_policy_paths: SourcePolicyPaths,
    fake_tokenizer: FakeQwenTokenizer,
    training_stage: TrainingStage,
) -> PreparedData:
    return prepare_training_data(
        dataclasses.replace(
            smoke_settings,
            dataset_path=str(source_policy_paths.dataset_path),
            training_stage=training_stage,
            index_chunks_path=str(source_policy_paths.index_path),
        ),
        fake_tokenizer,
    )


def list_source_statuses(
    dataset_manifest: manifests.DatasetManifest,
) -> list[tuple[JsonValue, ...]]:
    return [
        (status_row["row_number"], status_row["source"], status_row["status"])
        for status_row in dataset_manifest.get("source_status_rows", [])
    ]


def list_included_row_numbers(dataset_manifest: manifests.DatasetManifest) -> list[int]:
    return [
        status_row["row_number"]
        for status_row in dataset_manifest.get("source_status_rows", [])
        if status_row["included"]
    ]


def find_prepared_row(prepared_data: PreparedData, row_number: int) -> PreparedRow:
    return next(
        prepared_row
        for prepared_row in prepared_data.ordered_rows
        if prepared_row.row_number == row_number
    )


def render_last_user_prompt(prepared_row: PreparedRow) -> str:
    return build_chat_messages(prepared_row.record, None)[-1].content


def render_serving_user_prompt(question: str, index_chunk: Chunk) -> str:
    serving_input = AnswerPromptTemplate().build_model_input(
        question, [ContextItem(source_id="S1", chunk=index_chunk)]
    )
    return serving_input.messages[-1].content


def find_s1_header_line(user_prompt: str) -> str:
    return next(line for line in user_prompt.splitlines() if line.startswith("[S1] "))


def test_prepare_training_data_records_rule_file_names_as_unconfirmed_by_default(
    prepared: PreparedData,
) -> None:
    manifest = prepared.dataset_manifest
    valid_row_numbers = sorted(prepared.selected_row_numbers)

    assert manifest.get("training_stage") == "smoke"
    assert manifest.get("index_chunks_path") is None
    assert manifest.get("index_chunks_sha256") is None
    assert list_source_statuses(manifest) == [
        (row_number, SMOKE_SOURCE, "derived_unconfirmed")
        for row_number in sorted([*valid_row_numbers, TOO_LONG_ROW_NUMBER])
    ]
    assert list_included_row_numbers(manifest) == valid_row_numbers
    assert manifest.get("source_status_counts") == {
        "index_chunk_id": 0,
        "index_chunk_text": 0,
        "index_file_name_only": 0,
        "index_chunk_conflict": 0,
        "row_unconfirmed": 0,
        "derived_unconfirmed": 10,
    }
    assert describe_unconfirmed_source_rows(manifest) == "미확인 파일명 9행"


def test_prepare_training_data_in_smoke_compares_index_and_keeps_unconfirmed_rows(
    smoke_settings: SftRunSettings,
    source_policy_paths: SourcePolicyPaths,
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    smoke_prepared = prepare_source_policy_data(
        smoke_settings, source_policy_paths, fake_tokenizer, "smoke"
    )

    manifest = smoke_prepared.dataset_manifest
    assert sorted(smoke_prepared.selected_row_numbers) == [1, 2, 3, 4, 5, 6]
    assert [
        (excluded_row["row_number"], excluded_row["reason"])
        for excluded_row in manifest["excluded_rows"]
    ] == [(7, CROSS_ID_CONFLICT_REASON)]
    assert list_source_statuses(manifest) == SOURCE_POLICY_STATUSES
    assert list_included_row_numbers(manifest) == [1, 2, 3, 4, 5, 6]
    assert manifest.get("source_status_counts") == SOURCE_POLICY_STATUS_COUNTS
    assert describe_unconfirmed_source_rows(manifest) == "미확인 파일명 3행"


def test_prepare_training_data_in_smoke_keeps_rule_header_when_index_is_given(
    smoke_settings: SftRunSettings,
    source_policy_paths: SourcePolicyPaths,
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    smoke_prepared = prepare_source_policy_data(
        smoke_settings, source_policy_paths, fake_tokenizer, "smoke"
    )

    assert find_s1_header_line(
        render_last_user_prompt(find_prepared_row(smoke_prepared, 1))
    ) == ("[S1] 가나전자_정정사업보고서.md II. 사업의 내용")
    assert find_s1_header_line(
        render_last_user_prompt(find_prepared_row(smoke_prepared, 2))
    ) == ("[S1] 다라해운_사업보고서.md")
    header_origins = smoke_prepared.dataset_manifest.get("context_header_origins")
    assert header_origins is not None
    assert header_origins["source_from_index_chunk"] == 0
    assert header_origins["title_from_index_chunk"] == 0
    assert header_origins["pages_from_index_chunk"] == 0


def test_prepare_training_data_in_final_renders_index_header_like_serving(
    smoke_settings: SftRunSettings,
    source_policy_paths: SourcePolicyPaths,
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    final_prepared = prepare_source_policy_data(
        smoke_settings, source_policy_paths, fake_tokenizer, "final"
    )

    by_id_row = find_prepared_row(final_prepared, 1)
    by_id_prompt = render_last_user_prompt(by_id_row)
    serving_prompt = render_serving_user_prompt(
        by_id_row.record.question, INDEX_BY_ID_CHUNK
    )
    assert by_id_prompt == serving_prompt
    assert find_s1_header_line(by_id_prompt) == (
        "[S1] 가나전자_사업보고서.md II. 사업의 내용 p.12-13"
    )
    by_text_row = find_prepared_row(final_prepared, 2)
    by_text_prompt = render_last_user_prompt(by_text_row)
    assert by_text_prompt == render_serving_user_prompt(
        by_text_row.record.question, INDEX_BY_TEXT_CHUNK
    )
    assert find_s1_header_line(by_text_prompt) == (
        "[S1] 다라해운_사업보고서.md 1. 회사의 개요"
    )
    assert json.loads(
        fake_tokenizer.decode(
            by_id_row.example.labels[by_id_row.example.prompt_length :]
        ).removesuffix("<|im_end|>")
    ) == {
        "status": "answered",
        "answer": "가나전자 공시에 따르면 확인되는 값입니다.",
        "source_ids": ["S1"],
    }
    assert final_prepared.dataset_manifest.get("context_header_origins") == {
        "source_from_row": 0,
        "source_from_company_doc_type": 0,
        "source_from_index_chunk": 2,
        "title_from_row": 0,
        "title_from_heading": 0,
        "title_from_index_chunk": 2,
        "title_missing": 0,
        "pages_from_row": 0,
        "pages_from_index_chunk": 1,
        "pages_missing": 1,
    }


def test_prepare_training_data_in_final_excludes_unconfirmed_sources_with_reason(
    smoke_settings: SftRunSettings,
    source_policy_paths: SourcePolicyPaths,
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    final_prepared = prepare_source_policy_data(
        smoke_settings, source_policy_paths, fake_tokenizer, "final"
    )

    manifest = final_prepared.dataset_manifest
    excluded_reasons = [
        excluded_row["reason"] for excluded_row in manifest["excluded_rows"]
    ]
    assert sorted(final_prepared.selected_row_numbers) == [1, 2]
    assert [
        excluded_row["row_number"] for excluded_row in manifest["excluded_rows"]
    ] == [3, 4, 5, 6, 7]
    assert all(
        reason.startswith(
            "unconfirmed_source: 최종 학습은 색인에서 근거 청크를 확인한 행만"
        )
        for reason in excluded_reasons[:4]
    )
    assert excluded_reasons[0].endswith(
        "'다라해운_사업보고서.md' 는 색인 findart.json 에 있지만 "
        "행 지문과 같은 청크가 없다"
    )
    assert "'마바화학_사업보고서.md' 가 색인 findart.json" in excluded_reasons[1]
    assert "chunk_id '없는문서#0' 가 색인 findart.json 에 없고" in excluded_reasons[2]
    assert "'사바물산_감사보고서.md'" in excluded_reasons[3]
    assert excluded_reasons[4] == CROSS_ID_CONFLICT_REASON
    assert list_source_statuses(manifest) == SOURCE_POLICY_STATUSES
    assert list_included_row_numbers(manifest) == [1, 2]
    assert manifest.get("source_status_counts") == SOURCE_POLICY_STATUS_COUNTS
    assert manifest.get("training_stage") == "final"
    assert manifest.get("index_chunks_path") == str(source_policy_paths.index_path)
    assert manifest.get("index_chunks_file_name") == "findart.json"
    assert manifest.get("index_chunks_sha256") == compute_file_sha256(
        source_policy_paths.index_path
    )
    assert manifest.get("index_chunk_count") == 3
    assert describe_unconfirmed_source_rows(manifest) is None


def build_chunk_id_policy_records() -> list[dict[str, JsonValue]]:
    chunk_id_only_record = {
        key: value
        for key, value in build_plain_record(
            "id-only", "가나전자", "사업보고서", BY_ID_CONTEXT
        ).items()
        if key not in {"company", "doc_type"}
    }
    return [
        {**chunk_id_only_record, "chunk_id": INDEX_BY_ID_CHUNK.chunk_id},
        {
            **build_plain_record("slash", "가나전자", "정정/사업보고서", BY_ID_CONTEXT),
            "chunk_id": INDEX_BY_ID_CHUNK.chunk_id,
        },
        {
            **build_plain_record("slash-unknown", "가나전자", "정정/사업보고서", "x"),
            "chunk_id": "없는문서#0",
        },
    ]


def test_prepare_training_data_in_final_keeps_chunk_id_rows_without_valid_file_names(
    tmp_path: Path,
    smoke_settings: SftRunSettings,
    source_policy_paths: SourcePolicyPaths,
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    chunk_id_records = build_chunk_id_policy_records()
    dataset_path = tmp_path / "chunk_id_rows.jsonl"
    dataset_path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False) + "\n" for record in chunk_id_records
        ),
        encoding="utf-8",
    )

    final_prepared = prepare_source_policy_data(
        smoke_settings,
        dataclasses.replace(source_policy_paths, dataset_path=dataset_path),
        fake_tokenizer,
        "final",
    )

    manifest = final_prepared.dataset_manifest
    assert sorted(final_prepared.selected_row_numbers) == [1, 2]
    assert list_source_statuses(manifest) == [
        (1, "가나전자_사업보고서.md", "index_chunk_id"),
        (2, "가나전자_사업보고서.md", "index_chunk_id"),
    ]
    for row_number in (1, 2):
        assert find_s1_header_line(
            render_last_user_prompt(find_prepared_row(final_prepared, row_number))
        ) == ("[S1] 가나전자_사업보고서.md II. 사업의 내용 p.12-13")
    assert [
        (excluded_row["row_number"], excluded_row["reason"].partition(":")[0])
        for excluded_row in manifest["excluded_rows"]
    ] == [(3, "unconfirmed_source")]
    assert "경로 구분자" in manifest["excluded_rows"][0]["reason"]


def test_final_stage_without_index_stops_before_data_preparation(
    smoke_settings: SftRunSettings,
) -> None:
    with pytest.raises(ValueError, match="index_chunks_path"):
        dataclasses.replace(smoke_settings, training_stage="final")


def test_prepare_training_data_stops_on_unreadable_index_before_reading_rows(
    tmp_path: Path, smoke_settings: SftRunSettings, fake_tokenizer: FakeQwenTokenizer
) -> None:
    unreadable_settings = dataclasses.replace(
        smoke_settings,
        dataset_path=str(tmp_path / "없는데이터.jsonl"),
        training_stage="final",
        index_chunks_path=str(tmp_path / "없는색인.json"),
    )

    with pytest.raises(IndexChunksReadError, match="없는색인"):
        prepare_training_data(unreadable_settings, fake_tokenizer)


def build_indexed_smoke_settings(
    settings: SftRunSettings, index_path: Path, chunks: list[Chunk]
) -> SftRunSettings:
    return dataclasses.replace(
        settings,
        index_chunks_path=str(write_index_chunks_file(index_path, chunks)),
    )


def resume_with_changed_settings(
    fake_training: FakeTrainingCalls,
    indexed_inputs: SearchInputs,
    changed_settings: SftRunSettings,
) -> str:
    run_paths = run_passed_attempt_with_checkpoint(fake_training, indexed_inputs)
    manifest_bytes_before = read_manifest_bytes(run_paths)
    changed_inputs = rebuild_search_inputs(indexed_inputs, changed_settings)

    with pytest.raises(ResumeMismatchError) as raised:
        resume_from_run_dir(changed_inputs, run_paths)

    assert changed_inputs.prepared.selected_row_numbers == (
        indexed_inputs.prepared.selected_row_numbers
    )
    assert fake_training.resume_checkpoints == [None]
    assert read_manifest_bytes(run_paths) == manifest_bytes_before
    return str(raised.value)


SMOKE_INDEX_CHUNKS = [
    build_index_chunk(SMOKE_SOURCE, position, SMOKE_SENTENCE * repeat)
    for position, repeat in enumerate(SMOKE_CONTEXT_REPEATS)
]


@pytest.fixture
def indexed_inputs(tmp_path: Path, search_inputs: SearchInputs) -> SearchInputs:
    return rebuild_search_inputs(
        search_inputs,
        build_indexed_smoke_settings(
            search_inputs.settings, tmp_path / "index_v1.json", SMOKE_INDEX_CHUNKS
        ),
    )


def test_resume_run_blocks_when_training_stage_changes(
    fake_training: FakeTrainingCalls, indexed_inputs: SearchInputs
) -> None:
    final_settings = dataclasses.replace(
        indexed_inputs.settings, training_stage="final"
    )

    message = resume_with_changed_settings(
        fake_training, indexed_inputs, final_settings
    )

    assert message.startswith("재개를 중단한다.")
    assert "training_stage: 기록 'smoke' / 현재 'final'" in message
    assert "training_examples_sha256" not in message


def test_resume_run_blocks_when_index_file_changes(
    tmp_path: Path, fake_training: FakeTrainingCalls, indexed_inputs: SearchInputs
) -> None:
    recorded_sha256 = indexed_inputs.prepared.dataset_manifest.get(
        "index_chunks_sha256"
    )
    changed_index_path = tmp_path / "index_v2.json"
    changed_settings = build_indexed_smoke_settings(
        indexed_inputs.settings,
        changed_index_path,
        [
            *SMOKE_INDEX_CHUNKS,
            build_index_chunk("다라해운_사업보고서.md", 0, "### 새 문서"),
        ],
    )
    changed_sha256 = compute_file_sha256(changed_index_path)

    message = resume_with_changed_settings(
        fake_training, indexed_inputs, changed_settings
    )

    assert recorded_sha256 is not None
    assert recorded_sha256 != changed_sha256
    assert (
        f"index_chunks_sha256: 기록 {recorded_sha256!r} / 현재 {changed_sha256!r}"
        in message
    )
    assert "training_stage" not in message


def build_stale_final_settings(
    tmp_path: Path, settings: SftRunSettings
) -> SftRunSettings:
    return dataclasses.replace(
        settings,
        training_stage="final",
        index_chunks_path=str(tmp_path / "없는색인.json"),
    )


def count_dataset_manifests(output_root: str) -> int:
    return len(list(Path(output_root).rglob(DATASET_MANIFEST_FILENAME)))


def test_run_profile_attempt_rejects_smoke_data_after_switching_to_final(
    tmp_path: Path, fake_training: FakeTrainingCalls, search_inputs: SearchInputs
) -> None:
    final_settings = build_stale_final_settings(tmp_path, search_inputs.settings)

    with pytest.raises(PreparedDataMismatchError) as raised:
        run_attempt(search_inputs, final_settings)

    message = str(raised.value)
    assert message.startswith("준비한 학습 데이터가 지금 설정과 다르다.")
    assert "training_stage: 준비 'smoke' / 현재 'final'" in message
    assert "index_chunks_path 색인 파일을 읽지 못했다" in message
    assert "없는색인.json" in message
    assert message.endswith(PREPARE_DATA_AGAIN_GUIDANCE)
    assert fake_training.loads == []
    assert count_dataset_manifests(search_inputs.settings.output_root) == 0


def test_resume_run_rejects_smoke_data_after_switching_to_final_before_model_load(
    tmp_path: Path, fake_training: FakeTrainingCalls, search_inputs: SearchInputs
) -> None:
    run_paths = run_passed_attempt_with_checkpoint(fake_training, search_inputs)
    manifest_bytes_before = read_manifest_bytes(run_paths)
    final_settings = dataclasses.replace(
        build_stale_final_settings(tmp_path, search_inputs.settings),
        resume_run_dir=str(run_paths.run_dir),
    )

    with pytest.raises(PreparedDataMismatchError, match="training_stage"):
        resume_run(
            final_settings,
            search_inputs.tokenizer,
            search_inputs.prepared,
            search_inputs.environment,
            None,
        )

    assert len(fake_training.loads) == 1
    assert fake_training.resume_checkpoints == [None]
    assert read_manifest_bytes(run_paths) == manifest_bytes_before


def test_training_entries_reject_index_rewritten_at_same_path(
    fake_training: FakeTrainingCalls, indexed_inputs: SearchInputs
) -> None:
    run_paths = run_passed_attempt_with_checkpoint(fake_training, indexed_inputs)
    manifest_bytes_before = read_manifest_bytes(run_paths)
    index_path = Path(str(indexed_inputs.settings.index_chunks_path))
    prepared_sha256 = indexed_inputs.prepared.dataset_manifest.get(
        "index_chunks_sha256"
    )
    write_index_chunks_file(
        index_path,
        [
            *SMOKE_INDEX_CHUNKS,
            build_index_chunk("다라해운_사업보고서.md", 0, "### 새 문서"),
        ],
    )
    expected_change = (
        f"index_chunks_sha256: 준비 {prepared_sha256!r} / "
        f"현재 {compute_file_sha256(index_path)!r}"
    )

    with pytest.raises(PreparedDataMismatchError) as new_run_raised:
        run_attempt(indexed_inputs)
    with pytest.raises(PreparedDataMismatchError) as resume_raised:
        resume_from_run_dir(indexed_inputs, run_paths)

    for raised_message in (str(new_run_raised.value), str(resume_raised.value)):
        assert expected_change in raised_message
        assert "training_stage" not in raised_message
    assert len(fake_training.loads) == 1
    assert fake_training.resume_checkpoints == [None]
    assert count_dataset_manifests(indexed_inputs.settings.output_root) == 1
    assert read_manifest_bytes(run_paths) == manifest_bytes_before


def test_list_prepared_data_changes_reports_dropped_index_and_accepts_same_inputs(
    indexed_inputs: SearchInputs,
) -> None:
    prepared_manifest = indexed_inputs.prepared.dataset_manifest
    without_index_settings = dataclasses.replace(
        indexed_inputs.settings, index_chunks_path=None
    )

    assert list_prepared_data_changes(indexed_inputs.settings, prepared_manifest) == []
    assert list_prepared_data_changes(without_index_settings, prepared_manifest) == [
        "index_chunks_sha256: 준비 "
        f"{prepared_manifest.get('index_chunks_sha256')!r} / 현재 None"
    ]


def test_describe_index_change_since_preparation_compares_current_index_bytes(
    tmp_path: Path, smoke_settings: SftRunSettings
) -> None:
    index_path = write_index_chunks_file(tmp_path / "index.json", SMOKE_INDEX_CHUNKS)
    indexed_settings = dataclasses.replace(
        smoke_settings, index_chunks_path=str(index_path)
    )
    missing_index_settings = dataclasses.replace(
        smoke_settings, index_chunks_path=str(tmp_path / "없는색인.json")
    )
    current_sha256 = compute_file_sha256(index_path)

    assert describe_index_change_since_preparation(smoke_settings, None) is None
    assert (
        describe_index_change_since_preparation(indexed_settings, current_sha256)
        is None
    )
    assert describe_index_change_since_preparation(indexed_settings, None) == (
        f"index_chunks_sha256: 준비 None / 현재 {current_sha256!r}"
    )
    missing_message = describe_index_change_since_preparation(
        missing_index_settings, current_sha256
    )
    assert missing_message is not None
    assert missing_message.startswith("index_chunks_path 색인 파일을 읽지 못했다(")
    assert "없는색인.json" in missing_message


def test_ensure_prepared_data_matches_settings_rejects_only_changed_stage(
    indexed_inputs: SearchInputs,
) -> None:
    final_settings = dataclasses.replace(
        indexed_inputs.settings, training_stage="final"
    )

    ensure_prepared_data_matches_settings(
        indexed_inputs.settings, indexed_inputs.prepared
    )
    with pytest.raises(PreparedDataMismatchError) as raised:
        ensure_prepared_data_matches_settings(final_settings, indexed_inputs.prepared)

    assert str(raised.value) == (
        "준비한 학습 데이터가 지금 설정과 다르다. "
        "training_stage: 준비 'smoke' / 현재 'final'. "
        f"{PREPARE_DATA_AGAIN_GUIDANCE}"
    )
