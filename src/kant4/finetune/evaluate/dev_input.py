from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from kant4.finetune.train.chat_tokenization import build_prompt_messages
from kant4.finetune.train.jsonl_source import (
    QaRecord,
    SourceRow,
    build_qa_record,
    compute_file_sha256,
    find_missing_required_fields,
    read_jsonl_rows,
)
from kant4.finetune.train.row_exclusions import ExcludedReason

MAX_LISTED_PROBLEMS = 20


class DevInputError(ValueError):
    pass


@dataclass(frozen=True)
class DevDataset:
    path: Path
    file_sha256: str
    records: list[QaRecord]


@dataclass(frozen=True)
class CheckedDevRow:
    record: QaRecord | None
    problem: str | None


def check_dev_row(source_row: SourceRow) -> CheckedDevRow:
    row_label = f"{source_row.row_number}행"
    if source_row.record is None:
        return CheckedDevRow(None, f"{row_label}: {source_row.error}")
    missing_fields = find_missing_required_fields(source_row.record)
    if missing_fields:
        return CheckedDevRow(None, f"{row_label}: 필수 필드 없음 {missing_fields}")
    record = build_qa_record(source_row.record)
    if record.record_id is None:
        return CheckedDevRow(None, f"{row_label}: record_id(id) 없음")
    prompt_messages = build_prompt_messages(record)
    if isinstance(prompt_messages, ExcludedReason):
        return CheckedDevRow(
            None,
            f"{row_label}: 학습과 같은 프롬프트를 조립할 수 없다 "
            f"({prompt_messages.code}: {prompt_messages.detail})",
        )
    return CheckedDevRow(record, None)


def list_duplicate_record_ids(records: Sequence[QaRecord]) -> list[str]:
    id_counts = Counter(record.record_id for record in records)
    return sorted(str(record_id) for record_id, count in id_counts.items() if count > 1)


def describe_dev_problems(problems: Sequence[str]) -> str:
    listed_problems = "\n".join(problems[:MAX_LISTED_PROBLEMS])
    hidden_count = len(problems) - MAX_LISTED_PROBLEMS
    hidden_line = f"\n외 {hidden_count}건" if hidden_count > 0 else ""
    return f"dev JSONL 검사 실패 {len(problems)}건\n{listed_problems}{hidden_line}"


def load_dev_dataset(
    dev_path: str | Path, field_mapping: Mapping[str, str]
) -> DevDataset:
    checked_rows = [
        check_dev_row(source_row)
        for source_row in read_jsonl_rows(dev_path, field_mapping)
    ]
    problems = [row.problem for row in checked_rows if row.problem is not None]
    records = [row.record for row in checked_rows if row.record is not None]
    duplicate_ids = list_duplicate_record_ids(records)
    if duplicate_ids:
        problems.append(f"record_id 중복: {duplicate_ids}")
    if not records and not problems:
        problems.append("읽은 행이 없다")
    if problems:
        raise DevInputError(describe_dev_problems(problems))
    return DevDataset(
        path=Path(dev_path),
        file_sha256=compute_file_sha256(dev_path),
        records=records,
    )


def select_eval_records(
    dataset: DevDataset, max_eval_rows: int | None
) -> list[QaRecord]:
    if max_eval_rows is None:
        return list(dataset.records)
    return dataset.records[:max_eval_rows]


def require_record_id(record: QaRecord) -> str:
    if record.record_id is None:
        raise DevInputError("record_id 가 없는 dev 행은 평가할 수 없다")
    return record.record_id
