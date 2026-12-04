import hashlib

import pytest

from kant4.finetune.train.conversation_turns import (
    compute_clarification_message_sha256,
    count_conversation_turns,
    find_clarification_problem,
    read_clarification_reply,
)
from kant4.finetune.train.jsonl_source import JsonValue, QaRecord
from kant4.rag.prompting.instructions import COMPANY_NAME_CLARIFICATION_MESSAGE

VALID_CLARIFICATION: dict[str, JsonValue] = {
    "assistant": COMPANY_NAME_CLARIFICATION_MESSAGE,
    "user_reply": "LG전자입니다.",
}


def build_record(clarification: JsonValue) -> QaRecord:
    return QaRecord("지문", "질문", "답", None, None, clarification=clarification)


def test_compute_clarification_message_sha256_hashes_fixed_message() -> None:
    assert compute_clarification_message_sha256() == (
        hashlib.sha256(COMPANY_NAME_CLARIFICATION_MESSAGE.encode("utf-8")).hexdigest()
    )


@pytest.mark.parametrize("clarification", [None, VALID_CLARIFICATION])
def test_find_clarification_problem_accepts_null_and_fixed_message_dialog(
    clarification: JsonValue,
) -> None:
    assert find_clarification_problem(clarification) is None


@pytest.mark.parametrize(
    ("clarification", "expected_problem"),
    [
        ("LG전자입니다.", "두 키만"),
        ([COMPANY_NAME_CLARIFICATION_MESSAGE, "LG전자입니다."], "두 키만"),
        ({"assistant": COMPANY_NAME_CLARIFICATION_MESSAGE}, "두 키만"),
        ({**VALID_CLARIFICATION, "turn": 2}, "두 키만"),
        ({**VALID_CLARIFICATION, "user_reply": "  "}, "비어 있지 않은"),
        ({**VALID_CLARIFICATION, "user_reply": 3}, "비어 있지 않은"),
        ({**VALID_CLARIFICATION, "assistant": ""}, "비어 있지 않은"),
        (
            {**VALID_CLARIFICATION, "assistant": "회사 이름을 알려 주세요."},
            "고정 되묻기 문구",
        ),
        (
            {
                **VALID_CLARIFICATION,
                "assistant": f"{COMPANY_NAME_CLARIFICATION_MESSAGE} ",
            },
            "고정 되묻기 문구",
        ),
    ],
)
def test_find_clarification_problem_rejects_other_shapes_and_messages(
    clarification: JsonValue, expected_problem: str
) -> None:
    problem = find_clarification_problem(clarification)

    assert problem is not None
    assert expected_problem in problem


def test_read_clarification_reply_returns_reply_only_for_valid_dialog() -> None:
    assert read_clarification_reply(None) is None
    assert read_clarification_reply(VALID_CLARIFICATION) == "LG전자입니다."
    with pytest.raises(ValueError, match="되묻기 대화를 조립할 수 없다"):
        read_clarification_reply({"assistant": "다른 문구", "user_reply": "LG"})


def test_count_conversation_turns_splits_three_and_five_turn_rows() -> None:
    records = [
        build_record(None),
        build_record(VALID_CLARIFICATION),
        build_record(None),
    ]

    assert count_conversation_turns(records) == {
        "three_turn_rows": 2,
        "five_turn_rows": 1,
    }
