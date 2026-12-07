import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from kant4.finetune.evaluate.dev_input import require_record_id
from kant4.finetune.evaluate.eval_preparation import EvalInputs
from kant4.finetune.evaluate.eval_storage import (
    append_jsonl_record,
    index_records_by_id,
    read_jsonl_records,
    truncate_partial_last_line,
)
from kant4.finetune.evaluate.experiment_loader import EvalTarget
from kant4.finetune.evaluate.judge_prompt import AnswerToJudge
from kant4.finetune.evaluate.judge_prompt_text import JUDGE_PROMPT_VERSION
from kant4.finetune.evaluate.judging import JudgingOutcome, judge_answer
from kant4.finetune.evaluate.output_checks import (
    extract_answer_field_or_raw_text,
    select_judged_model_answer,
)
from kant4.finetune.train.jsonl_source import JsonObject, QaRecord
from kant4.shared_model.interfaces import Judge
from kant4.shared_model.types import GenConfig, ModelRef


class JudgementMismatchError(ValueError):
    pass


@dataclass(frozen=True)
class JudgingRequestPlan:
    answers_to_judge: list[AnswerToJudge]
    already_judged: int
    skipped_generations: int
    missing_generations: int


@dataclass(frozen=True)
class JudgingRunReport:
    run_dir: str
    already_judged: int
    newly_judged: int
    newly_failed: int
    skipped_generations: int
    missing_generations: int
    truncated_partial_line: bool


def require_matching_judgements(
    judgement_lines: Sequence[JsonObject], judge_model: ModelRef
) -> None:
    for line in judgement_lines:
        recorded = JudgingOutcome.model_validate(line)
        if (
            recorded.judge_model.model_name != judge_model.model_name
            or recorded.prompt_version != JUDGE_PROMPT_VERSION
        ):
            raise JudgementMismatchError(
                "judgements.jsonl 에 다른 채점 모델·프롬프트 버전의 결과가 있다 "
                f"(기록 {recorded.judge_model.model_name}/{recorded.prompt_version}, "
                f"현재 {judge_model.model_name}/{JUDGE_PROMPT_VERSION}). "
                "eval_dirname 을 바꾸거나 기존 파일을 옮긴다."
            )


def build_answer_to_judge(record: QaRecord, model_answer: str) -> AnswerToJudge:
    return AnswerToJudge(
        record_id=require_record_id(record),
        question=record.question,
        passage=record.context,
        reference_answer=extract_answer_field_or_raw_text(record.reference_answer),
        model_answer=model_answer,
    )


def plan_judging_requests(
    records: Sequence[QaRecord],
    generations_by_id: Mapping[str, JsonObject],
    judged_ids: set[str],
) -> JudgingRequestPlan:
    answers_to_judge: list[AnswerToJudge] = []
    skipped_generations = 0
    missing_generations = 0
    for record in records:
        record_id = require_record_id(record)
        generation_line = generations_by_id.get(record_id)
        if record_id in judged_ids:
            continue
        if generation_line is None:
            missing_generations += 1
            continue
        model_answer = select_judged_model_answer(generation_line)
        if model_answer is None:
            skipped_generations += 1
            continue
        answers_to_judge.append(build_answer_to_judge(record, model_answer))
    return JudgingRequestPlan(
        answers_to_judge=answers_to_judge,
        already_judged=sum(
            require_record_id(record) in judged_ids for record in records
        ),
        skipped_generations=skipped_generations,
        missing_generations=missing_generations,
    )


@dataclass(frozen=True)
class JudgingCall:
    judge: Judge
    gen_config: GenConfig
    metrics_document: str
    concurrency_limit: asyncio.Semaphore


async def judge_and_record_answer(
    call: JudgingCall, answer: AnswerToJudge, target: EvalTarget
) -> JudgingOutcome:
    async with call.concurrency_limit:
        outcome = await judge_answer(
            call.judge, answer, call.metrics_document, call.gen_config
        )
    append_jsonl_record(
        target.eval_paths.judgements_path,
        outcome.model_dump(mode="json", by_alias=True),
    )
    return outcome


async def judge_target_generations(
    target: EvalTarget,
    records: Sequence[QaRecord],
    call: JudgingCall,
) -> JudgingRunReport:
    truncated = truncate_partial_last_line(target.eval_paths.judgements_path)
    judgement_lines = read_jsonl_records(target.eval_paths.judgements_path)
    require_matching_judgements(judgement_lines, call.judge.model_ref)
    plan = plan_judging_requests(
        records,
        index_records_by_id(read_jsonl_records(target.eval_paths.generations_path)),
        set(index_records_by_id(judgement_lines)),
    )
    async with asyncio.TaskGroup() as task_group:
        judging_tasks = [
            task_group.create_task(judge_and_record_answer(call, answer, target))
            for answer in plan.answers_to_judge
        ]
    outcomes = [task.result() for task in judging_tasks]
    return JudgingRunReport(
        run_dir=str(target.run_dir),
        already_judged=plan.already_judged,
        newly_judged=len(outcomes),
        newly_failed=sum(outcome.failure is not None for outcome in outcomes),
        skipped_generations=plan.skipped_generations,
        missing_generations=plan.missing_generations,
        truncated_partial_line=truncated,
    )


async def judge_all_targets(
    inputs: EvalInputs,
    judge: Judge,
    gen_config: GenConfig,
    metrics_document: str,
) -> list[JudgingRunReport]:
    call = JudgingCall(
        judge=judge,
        gen_config=gen_config,
        metrics_document=metrics_document,
        concurrency_limit=asyncio.Semaphore(inputs.settings.judge_max_concurrency),
    )
    return [
        await judge_target_generations(target, inputs.records, call)
        for target in inputs.targets
    ]
