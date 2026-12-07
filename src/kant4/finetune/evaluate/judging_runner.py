import asyncio
import logging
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
from kant4.finetune.train.conversation_turns import read_clarification_reply
from kant4.finetune.train.jsonl_source import JsonObject, QaRecord
from kant4.model_client.transports import (
    ChatAuthenticationError,
    ChatRequestRejectedError,
)
from kant4.shared_model.errors import ModelCallError
from kant4.shared_model.interfaces import Judge
from kant4.shared_model.types import GenConfig, ModelRef

JUDGE_TARGET_ACTION = "judge_target_generations"
SETTINGS_REJECTED_ERRORS = (ChatAuthenticationError, ChatRequestRejectedError)

logger = logging.getLogger(__name__)

RowJudgingResult = JudgingOutcome | ModelCallError | None


class JudgementMismatchError(ValueError):
    pass


class JudgeSettingsRejectedError(RuntimeError):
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
    rerun_needed_rows: int
    rerun_error: str | None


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
        clarification_reply=read_clarification_reply(record.clarification),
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


def describe_model_call_error(error: ModelCallError) -> str:
    return f"{type(error).__name__}: {error.message}"


async def request_row_judgement(
    call: JudgingCall, answer: AnswerToJudge, stop_requested: asyncio.Event
) -> RowJudgingResult:
    async with call.concurrency_limit:
        if stop_requested.is_set():
            return None
        try:
            return await judge_answer(
                call.judge, answer, call.metrics_document, call.gen_config
            )
        except SETTINGS_REJECTED_ERRORS as error:
            stop_requested.set()
            return error
        except ModelCallError as error:
            logger.warning(
                "%s 채점 보류(다시 실행하면 채점): record_id=%s error=%s",
                JUDGE_TARGET_ACTION,
                answer.record_id,
                type(error).__name__,
            )
            return error


async def judge_and_record_answer(
    call: JudgingCall,
    answer: AnswerToJudge,
    target: EvalTarget,
    stop_requested: asyncio.Event,
) -> RowJudgingResult:
    row_result = await request_row_judgement(call, answer, stop_requested)
    if isinstance(row_result, JudgingOutcome):
        append_jsonl_record(
            target.eval_paths.judgements_path,
            row_result.model_dump(mode="json", by_alias=True),
        )
    return row_result


async def judge_planned_answers(
    target: EvalTarget, plan: JudgingRequestPlan, call: JudgingCall
) -> list[RowJudgingResult]:
    stop_requested = asyncio.Event()
    async with asyncio.TaskGroup() as task_group:
        judging_tasks = [
            task_group.create_task(
                judge_and_record_answer(call, answer, target, stop_requested)
            )
            for answer in plan.answers_to_judge
        ]
    return [task.result() for task in judging_tasks]


def require_no_settings_rejected_error(
    target: EvalTarget, row_results: Sequence[RowJudgingResult]
) -> None:
    rejected_errors = [
        row_result
        for row_result in row_results
        if isinstance(row_result, SETTINGS_REJECTED_ERRORS)
    ]
    if not rejected_errors:
        return
    rejected_error_text = describe_model_call_error(rejected_errors[0])
    recorded_count = sum(
        isinstance(row_result, JudgingOutcome) for row_result in row_results
    )
    raise JudgeSettingsRejectedError(
        f"채점 모델이 요청을 거절했다({rejected_error_text}). "
        "모든 행이 같은 이유로 실패하므로 멈춘다. API 키(judge_api_key_secret_name) · "
        "judge_base_url · judge_model_name · judge_temperature 를 확인하고 7번을 "
        f"다시 실행한다. 이번에 채점한 {recorded_count}행을 포함해 이미 쓴 줄은 "
        f"{target.eval_paths.judgements_path} 에 남아 있다."
    ) from rejected_errors[0]


def build_judging_run_report(
    target: EvalTarget,
    plan: JudgingRequestPlan,
    row_results: Sequence[RowJudgingResult],
    truncated_partial_line: bool,
) -> JudgingRunReport:
    outcomes = [
        row_result
        for row_result in row_results
        if isinstance(row_result, JudgingOutcome)
    ]
    deferred_errors = [
        row_result
        for row_result in row_results
        if isinstance(row_result, ModelCallError)
    ]
    return JudgingRunReport(
        run_dir=str(target.run_dir),
        already_judged=plan.already_judged,
        newly_judged=len(outcomes),
        newly_failed=sum(outcome.failure is not None for outcome in outcomes),
        skipped_generations=plan.skipped_generations,
        missing_generations=plan.missing_generations,
        truncated_partial_line=truncated_partial_line,
        rerun_needed_rows=len(deferred_errors),
        rerun_error=(
            describe_model_call_error(deferred_errors[0]) if deferred_errors else None
        ),
    )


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
    row_results = await judge_planned_answers(target, plan, call)
    require_no_settings_rejected_error(target, row_results)
    return build_judging_run_report(target, plan, row_results, truncated)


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
