import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT_PATH = SCRIPT_DIRECTORY / "data.jsonl"
DEFAULT_OUTPUT_PATH = (
    REPOSITORY_ROOT / "artifacts/dataset/target_dataset/findart_target_dataset.jsonl"
)
DEFAULT_TARGET_IDS_PATH = SCRIPT_DIRECTORY / "target_ids.json"
MISSING_ID_PREVIEW_LIMIT = 20
EXPECTED_INPUT_SHA256 = (
    "107e52639e31b50cd52b4be8f386b89e19287e75dc7e9ea33bc78474a6bb9ab0"
)


def compute_file_sha256(file_path: Path) -> str:
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


def parse_command_line_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FinDartBench 원본에서 대상 질문 id 목록에 있는 행만 남긴 jsonl 을 만든다."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--ids", type=Path, default=DEFAULT_TARGET_IDS_PATH)
    return parser.parse_args()


def check_output_path_not_overlapping(
    output_path: Path, input_path: Path, target_ids_path: Path
) -> bool:
    for protected_path in (input_path, target_ids_path):
        if output_path.resolve() == protected_path.resolve():
            print(
                f"오류: 출력 파일이 입력 파일과 겹친다: {protected_path.resolve()}",
                file=sys.stderr,
            )
            return False
    return True


def check_input_matches_expected_sha256(input_path: Path) -> bool:
    if not input_path.is_file():
        print(f"오류: 입력 파일이 없다: {input_path}", file=sys.stderr)
        return False
    input_sha256 = compute_file_sha256(input_path)
    if input_sha256 != EXPECTED_INPUT_SHA256:
        print(
            f"오류: 입력 파일이 FinDart 원본과 다르다: {input_path}\n"
            f"  기대 SHA-256: {EXPECTED_INPUT_SHA256}\n"
            f"  실제 SHA-256: {input_sha256}",
            file=sys.stderr,
        )
        return False
    print(f"입력 SHA-256: {input_sha256} (FinDart 원본 일치)")
    return True


def read_non_empty_target_ids(target_ids_path: Path) -> set[object] | None:
    target_ids: set[object] = set(
        json.loads(target_ids_path.read_text(encoding="utf-8"))
    )
    if not target_ids:
        print(f"오류: 대상 id 목록이 비어 있다: {target_ids_path}", file=sys.stderr)
        return None
    return target_ids


def write_target_records(
    input_path: Path, output_path: Path, target_ids: set[object]
) -> tuple[int, Counter[str], set[object]] | None:
    input_line_count = 0
    kept_doc_type_counts: Counter[str] = Counter()
    written_ids: set[object] = set()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        input_path.open("r", encoding="utf-8", newline="") as input_file,
        output_path.open("w", encoding="utf-8", newline="\n") as output_file,
    ):
        for line_number, line_with_ending in enumerate(input_file, start=1):
            raw_line = line_with_ending.rstrip("\r\n")
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as decode_error:
                print(
                    f"오류: {input_path} {line_number}번째 줄 JSON 파싱 실패: {decode_error.msg}",
                    file=sys.stderr,
                )
                return None
            input_line_count += 1
            if record["id"] in target_ids:
                output_file.write(raw_line + "\n")
                kept_doc_type_counts[record["doc_type"]] += 1
                written_ids.add(record["id"])
    return input_line_count, kept_doc_type_counts, written_ids


def check_all_target_ids_written(
    target_ids: set[object], written_ids: set[object], output_path: Path
) -> bool:
    if written_ids == target_ids:
        return True
    missing_ids = sorted(target_ids - written_ids, key=str)
    print(
        f"오류: 원본에 없는 대상 id {len(missing_ids)}개: {missing_ids[:MISSING_ID_PREVIEW_LIMIT]}",
        file=sys.stderr,
    )
    output_path.unlink()
    return False


def print_dataset_summary(
    input_line_count: int, kept_doc_type_counts: Counter[str], output_path: Path
) -> None:
    kept_line_count = sum(kept_doc_type_counts.values())
    print(f"입력 행 수: {input_line_count}")
    print(f"남긴 행 수: {kept_line_count}")
    print(f"뺀 행 수: {input_line_count - kept_line_count}")
    print(f"남긴 유형 수: {len(kept_doc_type_counts)}")
    print("유형별 남긴 행 수:")
    for doc_type, line_count in sorted(kept_doc_type_counts.items()):
        print(f"  {doc_type}: {line_count}")
    print(f"출력 SHA-256: {compute_file_sha256(output_path)}")


def build_target_dataset() -> int:
    arguments = parse_command_line_arguments()
    if not check_output_path_not_overlapping(
        arguments.output, arguments.input, arguments.ids
    ):
        return 1
    if not check_input_matches_expected_sha256(arguments.input):
        return 1
    target_ids = read_non_empty_target_ids(arguments.ids)
    if target_ids is None:
        return 1
    write_result = write_target_records(arguments.input, arguments.output, target_ids)
    if write_result is None:
        return 1
    input_line_count, kept_doc_type_counts, written_ids = write_result
    if not check_all_target_ids_written(target_ids, written_ids, arguments.output):
        return 1
    print_dataset_summary(input_line_count, kept_doc_type_counts, arguments.output)
    return 0


if __name__ == "__main__":
    sys.exit(build_target_dataset())
