import json

import pytest

from kant4.rag.answering import AnswerValidator, ValidatedAnswer
from kant4.shared_model.errors import OutputInvalidError
from kant4.shared_model.types import AnswerStatus

CONTEXT_IDS = ["S1", "S2", "S3"]


def build_output_text(**overrides: object) -> str:
    payload: dict[str, object] = {
        "status": "answered",
        "answer": "소각 예정일은 2025-07-31 입니다.",
        "source_ids": ["S1"],
    }
    payload.update(overrides)
    return json.dumps(payload, ensure_ascii=False)


def test_validate_model_output_returns_validated_answer_for_valid_json() -> None:
    validated = AnswerValidator().validate_model_output(
        build_output_text(source_ids=["S2", "S1"]), CONTEXT_IDS
    )
    assert isinstance(validated, ValidatedAnswer)
    assert validated.status is AnswerStatus.ANSWERED
    assert validated.answer == "소각 예정일은 2025-07-31 입니다."
    assert validated.source_ids == ["S2", "S1"]


def test_validate_model_output_allows_empty_source_ids_without_evidence() -> None:
    validated = AnswerValidator().validate_model_output(
        build_output_text(status="abstained", source_ids=[]), CONTEXT_IDS
    )
    assert validated.status is AnswerStatus.ABSTAINED
    assert validated.source_ids == []


@pytest.mark.parametrize("source_ids", [[], ["S1"]])
def test_validate_model_output_rejects_needs_clarification_from_the_model(
    source_ids: list[str],
) -> None:
    with pytest.raises(OutputInvalidError):
        AnswerValidator().validate_model_output(
            build_output_text(status="needs_clarification", source_ids=source_ids),
            CONTEXT_IDS,
        )


def test_validate_model_output_allows_abstained_to_cite_sources_in_context() -> None:
    validated = AnswerValidator().validate_model_output(
        build_output_text(status="abstained", source_ids=["S1", "S2"]), CONTEXT_IDS
    )
    assert validated.source_ids == ["S1", "S2"]


def test_validate_model_output_treats_missing_source_ids_as_empty_list() -> None:
    payload = json.loads(build_output_text(status="abstained"))
    del payload["source_ids"]
    validated = AnswerValidator().validate_model_output(
        json.dumps(payload, ensure_ascii=False), CONTEXT_IDS
    )
    assert validated.source_ids == []


@pytest.mark.parametrize(
    "bad_text",
    [
        "이것은 JSON 이 아니다",
        "",
        "[1, 2, 3]",
        '"문자열"',
        "```json\n" + build_output_text() + "\n```",
        build_output_text() + " 뒤에 붙은 글",
    ],
)
def test_validate_model_output_rejects_text_that_is_not_one_json_object(
    bad_text: str,
) -> None:
    with pytest.raises(OutputInvalidError):
        AnswerValidator().validate_model_output(bad_text, CONTEXT_IDS)


@pytest.mark.parametrize("missing_key", ["status", "answer"])
def test_validate_model_output_rejects_missing_required_field(
    missing_key: str,
) -> None:
    payload = json.loads(build_output_text())
    del payload[missing_key]
    with pytest.raises(OutputInvalidError, match=missing_key):
        AnswerValidator().validate_model_output(
            json.dumps(payload, ensure_ascii=False), CONTEXT_IDS
        )


@pytest.mark.parametrize("status", ["error", "unknown", "ANSWERED", "", None, 3])
def test_validate_model_output_rejects_status_outside_model_choices(
    status: object,
) -> None:
    with pytest.raises(OutputInvalidError):
        AnswerValidator().validate_model_output(
            build_output_text(status=status), CONTEXT_IDS
        )


def test_validate_model_output_rejects_answered_without_source_ids() -> None:
    with pytest.raises(OutputInvalidError):
        AnswerValidator().validate_model_output(
            build_output_text(source_ids=[]), CONTEXT_IDS
        )


def test_validate_model_output_rejects_duplicate_source_ids() -> None:
    with pytest.raises(OutputInvalidError):
        AnswerValidator().validate_model_output(
            build_output_text(source_ids=["S1", "S1"]), CONTEXT_IDS
        )


def test_validate_model_output_rejects_empty_answer() -> None:
    with pytest.raises(OutputInvalidError):
        AnswerValidator().validate_model_output(
            build_output_text(answer=""), CONTEXT_IDS
        )


def test_validate_model_output_rejects_reason_field() -> None:
    with pytest.raises(OutputInvalidError, match="reason"):
        AnswerValidator().validate_model_output(
            build_output_text(reason="이유"), CONTEXT_IDS
        )


def test_validate_model_output_accepts_json_without_reason() -> None:
    validated = AnswerValidator().validate_model_output(
        build_output_text(), CONTEXT_IDS
    )
    assert validated.source_ids == ["S1"]


def test_validate_model_output_rejects_extra_field() -> None:
    with pytest.raises(OutputInvalidError):
        AnswerValidator().validate_model_output(
            build_output_text(confidence=0.9), CONTEXT_IDS
        )


def test_validate_model_output_rejects_source_id_that_is_not_in_this_context() -> None:
    with pytest.raises(OutputInvalidError, match="S9"):
        AnswerValidator().validate_model_output(
            build_output_text(source_ids=["S1", "S9"]), CONTEXT_IDS
        )


def test_validate_model_output_rejects_unknown_source_id_even_when_abstained() -> None:
    with pytest.raises(OutputInvalidError, match="S9"):
        AnswerValidator().validate_model_output(
            build_output_text(status="abstained", source_ids=["S9"]), CONTEXT_IDS
        )


def test_validate_model_output_checks_only_the_given_context_ids() -> None:
    with pytest.raises(OutputInvalidError, match="S2"):
        AnswerValidator().validate_model_output(
            build_output_text(source_ids=["S2"]), ["S1"]
        )


def test_validate_model_output_error_does_not_echo_model_text() -> None:
    leaky_text = '{"status": "answered", "answer": "비밀값-12345", "extra": 1}'
    with pytest.raises(OutputInvalidError) as raised:
        AnswerValidator().validate_model_output(leaky_text, CONTEXT_IDS)
    assert "비밀값-12345" not in raised.value.message
    assert raised.value.__cause__ is None
