import dataclasses
import json
from pathlib import Path

import pytest

from kant4.finetune.evaluate.eval_storage import append_jsonl_record, read_jsonl_records
from kant4.finetune.evaluate.experiment_loader import EvalTarget
from kant4.finetune.evaluate.judging_runner import (
    JudgementMismatchError,
    build_answer_to_judge,
    judge_all_targets,
)
from kant4.model_client.judge import TransportBackedJudge
from kant4.model_client.transports import ChatReply, FakeChatTransport
from kant4.shared_model.types import GenConfig, ModelRef, ModelRole
from tests.finetune.evaluate.builders import (
    SAMPLE_METRICS_DOCUMENT,
    build_judgement_reply_text,
)
from tests.finetune.evaluate.run_dir_builders import (
    build_eval_inputs,
    build_eval_target,
    build_generation_line,
    build_qa_record,
)

GEN_CONFIG = GenConfig(do_sample=False, max_new_tokens=256)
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


def write_generations(target: EvalTarget, record_ids: list[str]) -> None:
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
        inputs, judge, GEN_CONFIG, SAMPLE_METRICS_DOCUMENT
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
        GEN_CONFIG,
        SAMPLE_METRICS_DOCUMENT,
    )
    second_judge, second_transport = build_judge([build_judgement_reply_text()])
    reports = await judge_all_targets(
        build_eval_inputs([target], records),
        second_judge,
        GEN_CONFIG,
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
    append_jsonl_record(target.eval_paths.generations_path, build_generation_line("q1"))
    append_jsonl_record(
        target.eval_paths.generations_path,
        build_generation_line("q2", skip_reason="예산 부족"),
    )
    judge, _ = build_judge(["채점 불가"])
    records = [build_qa_record(record_id) for record_id in ("q1", "q2", "q3")]
    reports = await judge_all_targets(
        build_eval_inputs([target], records), judge, GEN_CONFIG, SAMPLE_METRICS_DOCUMENT
    )
    lines = read_jsonl_records(target.eval_paths.judgements_path)
    assert reports[0].newly_failed == 1
    assert reports[0].skipped_generations == 1
    assert reports[0].missing_generations == 1
    assert lines[0]["raw_text"] == "채점 불가"


async def test_judge_all_targets_rejects_existing_lines_of_other_judge_model(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    write_generations(target, ["q1", "q2"])
    records = [build_qa_record("q1"), build_qa_record("q2")]
    old_judge, _ = build_judge([build_judgement_reply_text()], "old-judge")
    await judge_all_targets(
        build_eval_inputs([target], records[:1]),
        old_judge,
        GEN_CONFIG,
        SAMPLE_METRICS_DOCUMENT,
    )
    new_judge, _ = build_judge([build_judgement_reply_text()], "new-judge")
    with pytest.raises(JudgementMismatchError, match="old-judge"):
        await judge_all_targets(
            build_eval_inputs([target], records),
            new_judge,
            GEN_CONFIG,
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
