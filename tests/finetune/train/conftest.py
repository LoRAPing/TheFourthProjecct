from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from kant4.finetune.train.jsonl_source import JsonValue
from kant4.finetune.train.manifests import (
    DATASET_MANIFEST_FILENAME,
    RUN_MANIFEST_FILENAME,
)
from kant4.finetune.train.oom_search import build_run_dir
from kant4.finetune.train.settings import SftRunSettings
from kant4.rag.indexing.json_store import StoredIndex
from kant4.rag.prompting.instructions import COMPANY_NAME_CLARIFICATION_MESSAGE
from kant4.shared_model.types import Chunk
from tests.finetune.train.fakes import FakeQwenTokenizer

if TYPE_CHECKING:
    from peft import PeftModel
    from transformers import PreTrainedTokenizerFast, Qwen3ForCausalLM

    from kant4.finetune.train.session_check import SessionReport

TRAINING_STACK_MODULES = (
    "torch",
    "transformers",
    "trl",
    "peft",
    "datasets",
    "tokenizers",
    "huggingface_hub",
)
TRAINING_STACK_TEST_FILES = [
    "test_answer_generation.py",
    "test_experiment_tracking.py",
    "test_hub_publishing.py",
    "test_hub_staging.py",
    "test_model_setup.py",
    "test_optimizer_comparison.py",
    "test_published_manifests.py",
    "test_qlora_4bit.py",
    "test_qwen3_chat_template.py",
    "test_session_check.py",
    "test_sft_training.py",
    "test_smoke_pipeline.py",
    "test_smoke_publishing.py",
    "test_training_log.py",
    "test_training_metrics.py",
]


def is_training_stack_installed() -> bool:
    return all(
        importlib.util.find_spec(module_name) is not None
        for module_name in TRAINING_STACK_MODULES
    )


collect_ignore: list[str] = (
    [] if is_training_stack_installed() else TRAINING_STACK_TEST_FILES
)

SMOKE_SENTENCE = "당기 매출액은 전기 대비 12.5% 증가했다. "
SMOKE_COMPANY = "가나전자"
SMOKE_DOC_TYPE = "사업보고서"
SMOKE_SOURCE = f"{SMOKE_COMPANY}_{SMOKE_DOC_TYPE}.md"
SMOKE_CONTEXT_REPEATS = (2, 3, 25, 4, 5, 6, 7, 8, 3)
SMOKE_TOO_LONG_REPEATS = 60
SMOKE_MAX_TOTAL_TOKENS = 2560
SMOKE_LONG_SAMPLE_MIN_TOKENS = 1500
SMOKE_RAG_ANSWER = json.dumps(
    {
        "status": "answered",
        "answer": "전기 대비 12.5% 증가했다.",
        "source_ids": ["S1"],
    },
    ensure_ascii=False,
)
SPECIAL_DOC_TYPE = "전환가액_신주인수권행사가액_교환가액의조정(안내공시)"
DIALOG_VALID_ROW_NUMBERS = [1, 2, 3, 4]
DIALOG_EXCLUDED_REASON_CODES = [
    "invalid_clarification",
    "unconfirmed_source",
    "missing_evidence",
    "invalid_answer",
    "missing_fields",
]
DATASET_KEYS_ADDED_FOR_SOFT_BLOCK = (
    "include_over_limit_samples",
    "over_limit_rows",
    "prompt_version",
    "system_instruction_sha256",
)


def build_smoke_record(record_id: str, repeat: int) -> dict[str, str]:
    return {
        "id": record_id,
        "doc_id": f"doc-{record_id}",
        "company": SMOKE_COMPANY,
        "doc_type": SMOKE_DOC_TYPE,
        "context": SMOKE_SENTENCE * repeat,
        "question": "당기 매출액 증가율은?",
        "reference_answer": SMOKE_RAG_ANSWER,
    }


def build_clarification(user_reply: str) -> dict[str, JsonValue]:
    return {"assistant": COMPANY_NAME_CLARIFICATION_MESSAGE, "user_reply": user_reply}


def build_plain_record(
    record_id: str, company: str, doc_type: str, context: str
) -> dict[str, JsonValue]:
    return {
        "id": record_id,
        "doc_id": f"doc-{record_id}",
        "company": company,
        "doc_type": doc_type,
        "question": "공시에서 확인되는 값은?",
        "context": context,
        "answer": f"{company} 공시에 따르면 확인되는 값입니다.",
        "answer_model": "합성",
        "clarification": None,
    }


def build_dialog_records() -> list[dict[str, JsonValue]]:
    return [
        build_plain_record(
            "plain", "가나전자", "주식소각결정", "### 3. 소각 예정일\n- 2025-07-31"
        ),
        {
            **build_plain_record("asked", "다라해운", "사업보고서", SMOKE_SENTENCE * 3),
            "clarification": build_clarification("다라해운입니다."),
        },
        {
            "id": "json",
            "source": "마바화학_자기주식소각.md",
            "title": "1. 소각할 주식",
            "pages": [2],
            "question": "당기 매출액 증가율은?",
            "context": SMOKE_SENTENCE * 2,
            "reference_answer": SMOKE_RAG_ANSWER,
        },
        {
            **build_plain_record(
                "special",
                "SK하이닉스",
                SPECIAL_DOC_TYPE,
                "### 1. 구분\n- 교환가액의 조정",
            ),
            "clarification": build_clarification("SK하이닉스입니다."),
        },
        {
            **build_plain_record("other-ask", "가나전자", "사업보고서", SMOKE_SENTENCE),
            "clarification": {
                "assistant": "회사 이름을 알려 주세요.",
                "user_reply": "가나전자",
            },
        },
        build_plain_record("slash", "가나전자", "정정/사업보고서", SMOKE_SENTENCE),
        {
            **build_plain_record("no-doc", "가나전자", "사업보고서", SMOKE_SENTENCE),
            "doc_id": None,
        },
        {
            **build_plain_record("broken", "가나전자", "사업보고서", SMOKE_SENTENCE),
            "answer": '{"status": "answered"',
        },
        {
            **build_plain_record("no-answer", "가나전자", "사업보고서", SMOKE_SENTENCE),
            "answer": " ",
        },
    ]


def build_index_chunk(
    source: str,
    sequence_number: int,
    text: str,
    title: str | None = None,
    pages: tuple[int, ...] | None = None,
) -> Chunk:
    doc_id = Path(source).stem
    return Chunk(
        chunk_id=f"{doc_id}#{sequence_number}",
        doc_id=doc_id,
        source=source,
        title=title,
        pages=pages,
        text=text,
    )


def write_index_chunks_file(index_path: Path, chunks: Sequence[Chunk]) -> Path:
    stored_index = StoredIndex(
        manifest=None,
        chunks=list(chunks),
        vectors=[[float(position), 1.0] for position in range(len(chunks))],
    )
    index_path.write_text(stored_index.model_dump_json(), encoding="utf-8")
    return index_path


def rewrite_as_previous_format_manifests(run_dir: Path) -> None:
    dataset_manifest_path = run_dir / DATASET_MANIFEST_FILENAME
    run_manifest_path = run_dir / RUN_MANIFEST_FILENAME
    dataset_values = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    run_values = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    for dataset_key in DATASET_KEYS_ADDED_FOR_SOFT_BLOCK:
        del dataset_values[dataset_key]
    for config_name in ("requested_config", "actual_config"):
        del run_values[config_name]["training_max_length"]
    dataset_manifest_path.write_text(json.dumps(dataset_values), encoding="utf-8")
    run_manifest_path.write_text(json.dumps(run_values), encoding="utf-8")


def build_run_dir_at_fixed_time(
    output_root: str | Path, prefix: str, dataset_type: str, label: str, now: datetime
) -> Path:
    return build_run_dir(
        output_root,
        prefix,
        dataset_type,
        label,
        datetime(2026, 12, 3, 6, 15, tzinfo=UTC),
    )


def add_legacy_profile_keys(run_dir: Path) -> None:
    run_manifest_path = run_dir / RUN_MANIFEST_FILENAME
    run_values = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    for config_name in ("requested_config", "actual_config"):
        run_values[config_name]["profile_index"] = 0
        run_values[config_name]["profile_label"] = "initial"
        run_values[config_name]["profile_choice_reason"] = None
    run_manifest_path.write_text(json.dumps(run_values), encoding="utf-8")


@pytest.fixture
def fake_tokenizer() -> FakeQwenTokenizer:
    return FakeQwenTokenizer()


@pytest.fixture
def fake_colab_secrets(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    secrets: dict[str, str] = {}
    google_module = ModuleType("google")
    colab_module = ModuleType("google.colab")
    monkeypatch.setattr(
        colab_module, "userdata", SimpleNamespace(get=secrets.get), raising=False
    )
    monkeypatch.setattr(google_module, "colab", colab_module, raising=False)
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.colab", colab_module)
    return secrets


@pytest.fixture
def sft_settings() -> SftRunSettings:
    return SftRunSettings(
        dataset_path="data/finetune/raw_test.jsonl", dataset_type="raw_test"
    )


@pytest.fixture
def smoke_dataset_path(tmp_path: Path) -> Path:
    dataset_lines = [
        json.dumps(build_smoke_record(f"q{index}", repeat), ensure_ascii=False)
        for index, repeat in enumerate(SMOKE_CONTEXT_REPEATS, start=1)
    ]
    dataset_lines[3:3] = [
        "",
        "{oops",
        json.dumps(
            {"id": "missing", "context": "지문", "question": "질문"}, ensure_ascii=False
        ),
        json.dumps(
            build_smoke_record("too-long", SMOKE_TOO_LONG_REPEATS), ensure_ascii=False
        ),
    ]
    dataset_path = tmp_path / "raw_test.jsonl"
    dataset_path.write_text("\n".join(dataset_lines) + "\n", encoding="utf-8")
    return dataset_path


@pytest.fixture
def dialog_dataset_path(tmp_path: Path) -> Path:
    dataset_path = tmp_path / "dialog.jsonl"
    dataset_path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False) + "\n"
            for record in build_dialog_records()
        ),
        encoding="utf-8",
    )
    return dataset_path


@pytest.fixture
def smoke_settings(tmp_path: Path, smoke_dataset_path: Path) -> SftRunSettings:
    return SftRunSettings(
        dataset_path=str(smoke_dataset_path),
        dataset_type="raw_test",
        output_root=str(tmp_path / "runs"),
        max_total_tokens=SMOKE_MAX_TOTAL_TOKENS,
        include_over_limit_samples=False,
        long_sample_min_tokens=SMOKE_LONG_SAMPLE_MIN_TOKENS,
        optimizer="adamw_torch",
        bf16=False,
        max_new_tokens=16,
        min_new_tokens=4,
    )


@pytest.fixture
def session_report_stub() -> SessionReport:
    from tests.finetune.train.stack_builders import build_session_report_stub

    return build_session_report_stub()


@pytest.fixture
def tiny_chat_tokenizer() -> PreTrainedTokenizerFast:
    from tests.finetune.train.stack_builders import build_tiny_chat_tokenizer

    return build_tiny_chat_tokenizer()


@pytest.fixture
def tiny_base_model_factory(
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
) -> Callable[[], Qwen3ForCausalLM]:
    from tests.finetune.train.stack_builders import build_tiny_base_model

    return partial(build_tiny_base_model, tiny_chat_tokenizer)


@pytest.fixture
def tiny_lora_model_factory(
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
) -> Callable[[], PeftModel]:
    from tests.finetune.train.stack_builders import build_tiny_lora_model

    return partial(build_tiny_lora_model, tiny_chat_tokenizer)
