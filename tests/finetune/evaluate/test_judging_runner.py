import asyncio
import dataclasses
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from kant4.finetune.evaluate.eval_conditions import EvalConditionsMismatchError
from kant4.finetune.evaluate.eval_storage import append_jsonl_record, read_jsonl_records
from kant4.finetune.evaluate.experiment_loader import EvalTarget
from kant4.finetune.evaluate.judging_runner import (
    JudgeSettingsRejectedError,
    build_answer_to_judge,
    judge_all_targets,
)
from kant4.finetune.train.jsonl_source import JsonObject, QaRecord
from kant4.model_client.judge import TransportBackedJudge
from kant4.model_client.transports import (
    ChatAuthenticationError,
    ChatRateLimitError,
    ChatReply,
    ChatRequest,
    ChatResponseFormatError,
    FakeChatTransport,
)
from kant4.rag.prompting.instructions import COMPANY_NAME_CLARIFICATION_MESSAGE
from kant4.shared_model.errors import ModelCallError
from kant4.shared_model.types import ModelRef, ModelRole
from tests.finetune.evaluate.builders import (
    SAMPLE_CLARIFICATION_REPLY,
    SAMPLE_METRICS_DOCUMENT,
    build_judgement_reply_text,
)
from tests.finetune.evaluate.run_dir_builders import (
    build_eval_inputs,
    build_eval_target,
    build_generation_line,
    build_judge_settings,
    build_qa_record,
    record_generation_conditions,
)

JUDGE_SETTINGS = build_judge_settings()
OTHER_METRICS_DOCUMENT = "# 지표 문서\n\nC1 수치 일치 기준을 바꾼 판"
JUDGE_TIMEOUT_SECONDS = 10.0


def build_judge(
    reply_texts: list[str], model_name: str = "judge-model"
) -> tuple[TransportBackedJudge, FakeChatTransport]:
    transport = FakeChatTransport([ChatReply(text=text) for text in reply_texts])
    judge = TransportBackedJudge(
        transport,
        ModelRef(role=ModelRole.JUDGE, model_name=model_name),
        JUDGE_TIMEOUT_SECONDS,
    )
    return judge, transport


def build_failing_judge(
    failing_record_ids: set[str], make_error: Callable[[], ModelCallError]
) -> tuple[TransportBackedJudge, FakeChatTransport]:
    def reply_or_raise(request: ChatRequest) -> ChatReply:
        user_prompt = request.messages[-1].content
        if any(f"{record_id} 답변" in user_prompt for record_id in failing_record_ids):
            raise make_error()
        return ChatReply(text=build_judgement_reply_text())

    transport = FakeChatTransport(reply_rule=reply_or_raise)
    judge = TransportBackedJudge(
        transport,
        ModelRef(role=ModelRole.JUDGE, model_name="judge-model"),
        JUDGE_TIMEOUT_SECONDS,
    )
    return judge, transport


def write_generations(target: EvalTarget, record_ids: list[str]) -> None:
    record_generation_conditions(target)
    for record_id in record_ids:
        append_jsonl_record(
            target.eval_paths.generations_path, build_generation_line(record_id)
        )


async def test_judge_all_targets_writes_one_line_per_generated_record(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    write_generations(target, ["q1", "q2"])
    judge, transport = build_judge([build_judgement_reply_text()] * 2)
    inputs = build_eval_inputs([target], [build_qa_record("q1"), build_qa_record("q2")])
    reports = await judge_all_targets(
        inputs, judge, JUDGE_SETTINGS, SAMPLE_METRICS_DOCUMENT
    )
    lines = read_jsonl_records(target.eval_paths.judgements_path)
    assert sorted(str(line["record_id"]) for line in lines) == ["q1", "q2"]
    assert reports[0].newly_judged == 2
    assert reports[0].newly_failed == 0
    sent_user_prompt = transport.received_requests[0].messages[1].content
    assert "q1 답변" in sent_user_prompt or "q2 답변" in sent_user_prompt


async def test_judge_all_targets_resumes_without_rejudging_recorded_ids(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    write_generations(target, ["q1", "q2"])
    records = [build_qa_record("q1"), build_qa_record("q2")]
    first_judge, _ = build_judge([build_judgement_reply_text()])
    await judge_all_targets(
        build_eval_inputs([target], records[:1]),
        first_judge,
        JUDGE_SETTINGS,
        SAMPLE_METRICS_DOCUMENT,
    )
    second_judge, second_transport = build_judge([build_judgement_reply_text()])
    reports = await judge_all_targets(
        build_eval_inputs([target], records),
        second_judge,
        JUDGE_SETTINGS,
        SAMPLE_METRICS_DOCUMENT,
    )
    assert reports[0].already_judged == 1
    assert reports[0].newly_judged == 1
    assert len(second_transport.received_requests) == 1
    assert len(read_jsonl_records(target.eval_paths.judgements_path)) == 2


async def test_judge_all_targets_records_parse_failure_and_counts_skips(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    write_generations(target, ["q1"])
    append_jsonl_record(
        target.eval_paths.generations_path,
        build_generation_line("q2", skip_reason="예산 부족"),
    )
    judge, _ = build_judge(["채점 불가"])
    records = [build_qa_record(record_id) for record_id in ("q1", "q2", "q3")]
    reports = await judge_all_targets(
        build_eval_inputs([target], records),
        judge,
        JUDGE_SETTINGS,
        SAMPLE_METRICS_DOCUMENT,
    )
    lines = read_jsonl_records(target.eval_paths.judgements_path)
    assert reports[0].newly_failed == 1
    assert reports[0].skipped_generations == 1
    assert reports[0].missing_generations == 1
    assert lines[0]["raw_text"] == "채점 불가"


async def test_judge_all_targets_stops_when_judge_model_changes(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    write_generations(target, ["q1", "q2"])
    records = [build_qa_record("q1"), build_qa_record("q2")]
    old_judge, _ = build_judge([build_judgement_reply_text()], "old-judge")
    await judge_all_targets(
        build_eval_inputs([target], records[:1]),
        old_judge,
        build_judge_settings("old-judge"),
        SAMPLE_METRICS_DOCUMENT,
    )
    new_judge, new_transport = build_judge([build_judgement_reply_text()], "new-judge")
    with pytest.raises(
        EvalConditionsMismatchError,
        match="judge_model_name: 기록 'old-judge' / 지금 'new-judge'",
    ):
        await judge_all_targets(
            build_eval_inputs([target], records),
            new_judge,
            build_judge_settings("new-judge"),
            SAMPLE_METRICS_DOCUMENT,
        )
    assert new_transport.received_requests == []
    assert len(read_jsonl_records(target.eval_paths.judgements_path)) == 1


async def test_judge_all_targets_stops_when_metrics_document_changes(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    write_generations(target, ["q1"])
    records = [build_qa_record("q1")]
    first_judge, _ = build_judge([build_judgement_reply_text()])
    await judge_all_targets(
        build_eval_inputs([target], records),
        first_judge,
        JUDGE_SETTINGS,
        SAMPLE_METRICS_DOCUMENT,
    )
    second_judge, _ = build_judge([build_judgement_reply_text()])
    with pytest.raises(EvalConditionsMismatchError, match="metrics_document_sha256"):
        await judge_all_targets(
            build_eval_inputs([target], records),
            second_judge,
            JUDGE_SETTINGS,
            OTHER_METRICS_DOCUMENT,
        )


async def test_judge_all_targets_rejudges_all_rows_after_archiving_judgements(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    write_generations(target, ["q1", "q2"])
    records = [build_qa_record("q1"), build_qa_record("q2")]
    first_judge, _ = build_judge([build_judgement_reply_text()] * 2)
    await judge_all_targets(
        build_eval_inputs([target], records),
        first_judge,
        JUDGE_SETTINGS,
        SAMPLE_METRICS_DOCUMENT,
    )
    generations_before = target.eval_paths.generations_path.read_text("utf-8")
    second_judge, second_transport = build_judge([build_judgement_reply_text()] * 2)
    with pytest.raises(EvalConditionsMismatchError, match=r"judgements\.archived-"):
        await judge_all_targets(
            build_eval_inputs([target], records),
            second_judge,
            build_judge_settings(max_new_tokens=512),
            SAMPLE_METRICS_DOCUMENT,
        )
    archived_path = target.eval_paths.eval_dir / "judgements.archived-old.jsonl"
    target.eval_paths.judgements_path.rename(archived_path)
    reports = await judge_all_targets(
        build_eval_inputs([target], records),
        second_judge,
        build_judge_settings(max_new_tokens=512),
        SAMPLE_METRICS_DOCUMENT,
    )
    recorded = json.loads(target.eval_paths.eval_conditions_path.read_text("utf-8"))
    assert reports[0].newly_judged == 2
    assert len(second_transport.received_requests) == 2
    assert len(read_jsonl_records(archived_path)) == 2
    assert target.eval_paths.generations_path.read_text("utf-8") == generations_before
    assert recorded["judging"]["judge_max_new_tokens"] == 512


async def test_judge_all_targets_stops_when_dev_changed_after_generation(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    write_generations(target, ["q1"])
    judge, transport = build_judge([build_judgement_reply_text()])
    with pytest.raises(EvalConditionsMismatchError, match="dev_file_sha256"):
        await judge_all_targets(
            build_eval_inputs(
                [target], [build_qa_record("q1")], dev_file_sha256="3" * 64
            ),
            judge,
            JUDGE_SETTINGS,
            SAMPLE_METRICS_DOCUMENT,
        )
    assert transport.received_requests == []


async def test_judge_all_targets_stops_for_results_without_conditions_record(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    append_jsonl_record(target.eval_paths.generations_path, build_generation_line("q1"))
    judge, _ = build_judge([build_judgement_reply_text()])
    with pytest.raises(EvalConditionsMismatchError, match="이전 버전"):
        await judge_all_targets(
            build_eval_inputs([target], [build_qa_record("q1")]),
            judge,
            JUDGE_SETTINGS,
            SAMPLE_METRICS_DOCUMENT,
        )


def test_build_answer_to_judge_uses_plain_reference_answer() -> None:
    record = build_qa_record("q1")
    json_reference = json.dumps(
        {"status": "answered", "answer": "1조원", "source_ids": ["S1"]}
    )
    json_record = dataclasses.replace(record, reference_answer=json_reference)
    answer = build_answer_to_judge(json_record, "모델 답")
    assert answer.reference_answer == "1조원"
    assert answer.passage == record.context
    assert answer.model_answer == "모델 답"


def build_clarified_qa_record(record_id: str) -> QaRecord:
    return dataclasses.replace(
        build_qa_record(record_id),
        question="2023년 매출액은?",
        clarification={
            "assistant": COMPANY_NAME_CLARIFICATION_MESSAGE,
            "user_reply": SAMPLE_CLARIFICATION_REPLY,
        },
    )


def test_build_answer_to_judge_reads_clarification_reply() -> None:
    clarified = build_answer_to_judge(build_clarified_qa_record("q1"), "모델 답")
    plain = build_answer_to_judge(build_qa_record("q2"), "모델 답")
    assert clarified.clarification_reply == SAMPLE_CLARIFICATION_REPLY
    assert plain.clarification_reply is None


async def test_judge_all_targets_sends_clarification_reply_to_judge(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    write_generations(target, ["q1"])
    judge, transport = build_judge([build_judgement_reply_text()])
    inputs = build_eval_inputs([target], [build_clarified_qa_record("q1")])
    await judge_all_targets(inputs, judge, JUDGE_SETTINGS, SAMPLE_METRICS_DOCUMENT)
    sent_user_prompt = transport.received_requests[0].messages[-1].content
    assert (
        f"<사용자_보완_답변>\n{SAMPLE_CLARIFICATION_REPLY}\n</사용자_보완_답변>"
        in sent_user_prompt
    )
    assert sent_user_prompt.index("2023년 매출액은?") < sent_user_prompt.index(
        SAMPLE_CLARIFICATION_REPLY
    )


def read_judged_lines_by_id(target: EvalTarget) -> dict[str, JsonObject]:
    return {
        str(line["record_id"]): line
        for line in read_jsonl_records(target.eval_paths.judgements_path)
    }


async def test_judge_all_targets_records_unusable_reply_and_judges_other_rows(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    write_generations(target, ["q1", "q2", "q3"])
    judge, _ = build_failing_judge(
        {"q2"}, lambda: ChatResponseFormatError("생성 응답 형식이 맞지 않는다")
    )
    records = [build_qa_record(record_id) for record_id in ("q1", "q2", "q3")]
    reports = await judge_all_targets(
        build_eval_inputs([target], records),
        judge,
        JUDGE_SETTINGS,
        SAMPLE_METRICS_DOCUMENT,
    )
    lines_by_id = read_judged_lines_by_id(target)
    assert sorted(lines_by_id) == ["q1", "q2", "q3"]
    unusable_line = lines_by_id["q2"]
    assert unusable_line["judgement"] is None
    assert unusable_line["raw_text"] == ""
    assert unusable_line["response_status"] == "unusable"
    assert unusable_line["prompt_version"] == lines_by_id["q1"]["prompt_version"]
    assert unusable_line["judge_model"] == lines_by_id["q1"]["judge_model"]
    assert unusable_line["input_hash"]
    failure = unusable_line["failure"]
    assert isinstance(failure, dict)
    assert failure["kind"] == "reply_unusable"
    assert "생성 응답 형식이 맞지 않는다" in str(failure["detail"])
    assert lines_by_id["q1"]["failure"] is None
    assert lines_by_id["q3"]["failure"] is None
    assert reports[0].newly_judged == 3
    assert reports[0].newly_failed == 1
    assert reports[0].rerun_needed_rows == 0


async def test_judge_all_targets_leaves_transient_failure_unjudged_for_rerun(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    write_generations(target, ["q1", "q2", "q3"])
    records = [build_qa_record(record_id) for record_id in ("q1", "q2", "q3")]
    busy_judge, _ = build_failing_judge(
        {"q2"}, lambda: ChatRateLimitError("요청 한도를 넘었다")
    )
    first_reports = await judge_all_targets(
        build_eval_inputs([target], records),
        busy_judge,
        JUDGE_SETTINGS,
        SAMPLE_METRICS_DOCUMENT,
    )
    assert sorted(read_judged_lines_by_id(target)) == ["q1", "q3"]
    assert first_reports[0].newly_judged == 2
    assert first_reports[0].rerun_needed_rows == 1
    assert first_reports[0].rerun_error == "ChatRateLimitError: 요청 한도를 넘었다"
    rerun_judge, rerun_transport = build_judge([build_judgement_reply_text()])
    rerun_reports = await judge_all_targets(
        build_eval_inputs([target], records),
        rerun_judge,
        JUDGE_SETTINGS,
        SAMPLE_METRICS_DOCUMENT,
    )
    assert sorted(read_judged_lines_by_id(target)) == ["q1", "q2", "q3"]
    assert len(rerun_transport.received_requests) == 1
    assert "q2 답변" in rerun_transport.received_requests[0].messages[-1].content
    assert rerun_reports[0].already_judged == 2
    assert rerun_reports[0].rerun_needed_rows == 0
    assert rerun_reports[0].rerun_error is None


async def test_judge_all_targets_stops_on_rejected_settings_and_keeps_written_lines(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    write_generations(target, ["q1", "q2"])
    judge, _ = build_failing_judge(
        {"q2"}, lambda: ChatAuthenticationError("인증에 실패했다")
    )
    records = [build_qa_record("q1"), build_qa_record("q2")]
    with pytest.raises(JudgeSettingsRejectedError, match="ChatAuthenticationError"):
        await judge_all_targets(
            build_eval_inputs([target], records),
            judge,
            JUDGE_SETTINGS,
            SAMPLE_METRICS_DOCUMENT,
        )
    assert sorted(read_judged_lines_by_id(target)) == ["q1"]


async def test_judge_all_targets_sends_no_more_requests_after_rejected_settings(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    record_ids = ["q1", "q2", "q3"]
    write_generations(target, record_ids)
    judge, transport = build_failing_judge(
        set(record_ids), lambda: ChatAuthenticationError("인증에 실패했다")
    )
    records = [build_qa_record(record_id) for record_id in record_ids]
    with pytest.raises(JudgeSettingsRejectedError):
        await judge_all_targets(
            build_eval_inputs([target], records, judge_max_concurrency=1),
            judge,
            JUDGE_SETTINGS,
            SAMPLE_METRICS_DOCUMENT,
        )
    assert len(transport.received_requests) == 1
    assert read_jsonl_records(target.eval_paths.judgements_path) == []


class RejectWhileFirstRowPendingTransport:
    def __init__(self) -> None:
        self.first_row_sent = asyncio.Event()
        self.rejection_raised = asyncio.Event()
        self.received_requests: list[ChatRequest] = []

    async def send_chat_request(self, request: ChatRequest) -> ChatReply:
        self.received_requests.append(request)
        if "q1 답변" in request.messages[-1].content:
            self.first_row_sent.set()
            await self.rejection_raised.wait()
            return ChatReply(text=build_judgement_reply_text())
        await self.first_row_sent.wait()
        asyncio.get_running_loop().call_soon(self.rejection_raised.set)
        raise ChatAuthenticationError("인증에 실패했다")


async def test_judge_all_targets_records_pending_row_after_rejected_settings(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    record_ids = ["q1", "q2", "q3"]
    write_generations(target, record_ids)
    transport = RejectWhileFirstRowPendingTransport()
    judge = TransportBackedJudge(
        transport,
        ModelRef(role=ModelRole.JUDGE, model_name="judge-model"),
        JUDGE_TIMEOUT_SECONDS,
    )
    records = [build_qa_record(record_id) for record_id in record_ids]
    with pytest.raises(JudgeSettingsRejectedError, match="이번에 채점한 1행"):
        await judge_all_targets(
            build_eval_inputs([target], records, judge_max_concurrency=2),
            judge,
            JUDGE_SETTINGS,
            SAMPLE_METRICS_DOCUMENT,
        )
    assert sorted(read_judged_lines_by_id(target)) == ["q1"]
    assert len(transport.received_requests) == 2
