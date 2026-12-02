from kant4.finetune.train.prompts import (
    DISCLOSURE_QA_SYSTEM_INSTRUCTION,
    build_disclosure_qa_user_message,
)


def test_system_instruction_asks_for_korean_answer_grounded_in_disclosure() -> None:
    assert "공시 지문" in DISCLOSURE_QA_SYSTEM_INSTRUCTION
    assert "한국어" in DISCLOSURE_QA_SYSTEM_INSTRUCTION


def test_build_disclosure_qa_user_message_puts_context_before_question() -> None:
    user_message = build_disclosure_qa_user_message("매출 {단위: 억원} 10", "매출은?")

    assert "매출 {단위: 억원} 10" in user_message
    assert user_message.index("매출 {단위") < user_message.index("매출은?")
