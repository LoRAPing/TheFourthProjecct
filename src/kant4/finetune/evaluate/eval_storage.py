import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from kant4.finetune.train.jsonl_source import JsonObject, JsonValue

FINAL_ADAPTER_DIRNAME = "final_adapter"
GENERATIONS_FILENAME = "generations.jsonl"
JUDGEMENTS_FILENAME = "judgements.jsonl"
SUMMARY_JSON_FILENAME = "summary.json"
SUMMARY_MARKDOWN_FILENAME = "summary.md"
EVAL_MANIFEST_FILENAME = "eval_manifest.json"
EVAL_CONDITIONS_FILENAME = "eval_conditions.json"
RECORD_ID_KEY = "record_id"
LINE_BREAK = b"\n"


class EvalStorageError(ValueError):
    pass


@dataclass(frozen=True)
class EvalPaths:
    eval_dir: Path
    generations_path: Path
    judgements_path: Path
    summary_json_path: Path
    summary_markdown_path: Path
    eval_manifest_path: Path
    eval_conditions_path: Path


def require_eval_dir_outside_final_adapter(run_dir: Path, eval_dir: Path) -> None:
    final_adapter_dir = (run_dir / FINAL_ADAPTER_DIRNAME).resolve()
    resolved_eval_dir = eval_dir.resolve()
    if resolved_eval_dir == final_adapter_dir or resolved_eval_dir.is_relative_to(
        final_adapter_dir
    ):
        raise EvalStorageError(
            f"평가 결과를 {FINAL_ADAPTER_DIRNAME}/ 안에 쓸 수 없다: {eval_dir}. "
            "eval_dirname 을 바꾼다."
        )
    if not resolved_eval_dir.is_relative_to(run_dir.resolve()):
        raise EvalStorageError(f"평가 결과 폴더가 실행 폴더 밖이다: {eval_dir}")


def build_eval_paths(run_dir: str | Path, eval_dirname: str) -> EvalPaths:
    run_root = Path(run_dir)
    eval_dir = run_root / eval_dirname
    require_eval_dir_outside_final_adapter(run_root, eval_dir)
    return EvalPaths(
        eval_dir=eval_dir,
        generations_path=eval_dir / GENERATIONS_FILENAME,
        judgements_path=eval_dir / JUDGEMENTS_FILENAME,
        summary_json_path=eval_dir / SUMMARY_JSON_FILENAME,
        summary_markdown_path=eval_dir / SUMMARY_MARKDOWN_FILENAME,
        eval_manifest_path=eval_dir / EVAL_MANIFEST_FILENAME,
        eval_conditions_path=eval_dir / EVAL_CONDITIONS_FILENAME,
    )


def truncate_partial_last_line(path: Path) -> bool:
    if not path.is_file():
        return False
    content = path.read_bytes()
    if not content or content.endswith(LINE_BREAK):
        return False
    last_break_index = content.rfind(LINE_BREAK)
    with path.open("r+b") as jsonl_file:
        jsonl_file.truncate(last_break_index + 1)
    return True


def append_jsonl_record(path: Path, record: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized_line = json.dumps(record, ensure_ascii=False, allow_nan=False)
    with path.open("a", encoding="utf-8") as jsonl_file:
        jsonl_file.write(serialized_line + "\n")
        jsonl_file.flush()
        os.fsync(jsonl_file.fileno())


def parse_jsonl_object(path: Path, line_number: int, line_text: str) -> JsonObject:
    try:
        parsed_value: JsonValue = json.loads(line_text)
    except json.JSONDecodeError as error:
        raise EvalStorageError(
            f"{path} {line_number}번째 줄을 JSON 으로 읽지 못했다: {error.msg}"
        ) from error
    if not isinstance(parsed_value, dict):
        raise EvalStorageError(f"{path} {line_number}번째 줄이 JSON 객체가 아니다")
    return parsed_value


def read_jsonl_records(path: Path) -> list[JsonObject]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as jsonl_file:
        return [
            parse_jsonl_object(path, line_number, line_text)
            for line_number, line_text in enumerate(jsonl_file, start=1)
            if line_text.strip()
        ]


def read_record_id(record: Mapping[str, JsonValue]) -> str:
    record_id = record.get(RECORD_ID_KEY)
    if not isinstance(record_id, str):
        raise EvalStorageError(f"줄에 문자열 {RECORD_ID_KEY} 가 없다: {record_id!r}")
    return record_id


def has_file_content(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def index_records_by_id(records: list[JsonObject]) -> dict[str, JsonObject]:
    return {read_record_id(record): record for record in records}
