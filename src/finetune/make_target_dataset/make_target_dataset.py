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


def build_target_dataset() -> int:
    parser = argparse.ArgumentParser(
        description="FinDartBench 원본에서 대상 질문 id 목록에 있는 행만 남긴 jsonl 을 만든다."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--ids", type=Path, default=DEFAULT_TARGET_IDS_PATH)
    arguments = parser.parse_args()

    for protected_path in (arguments.input, arguments.ids):
        if arguments.output.resolve() == protected_path.resolve():
            print(
                f"오류: 출력 파일이 입력 파일과 겹친다: {protected_path.resolve()}",
                file=sys.stderr,
            )
            return 1

    if not arguments.input.is_file():
        print(f"오류: 입력 파일이 없다: {arguments.input}", file=sys.stderr)
        return 1
    input_sha256 = compute_file_sha256(arguments.input)

    if input_sha256 != EXPECTED_INPUT_SHA256:
        print(
            f"오류: 입력 파일이 FinDart 원본과 다르다: {arguments.input}\n"
            f"  기대 SHA-256: {EXPECTED_INPUT_SHA256}\n"
            f"  실제 SHA-256: {input_sha256}",
            file=sys.stderr,
        )
        return 1

    print(f"입력 SHA-256: {input_sha256} (FinDart 원본 일치)")
    target_ids = set(json.loads(arguments.ids.read_text(encoding="utf-8")))
    if not target_ids:
        print(f"오류: 대상 id 목록이 비어 있다: {arguments.ids}", file=sys.stderr)
        return 1

    input_line_count = 0
    kept_doc_type_counts: Counter[str] = Counter()
    written_ids: set[object] = set()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        arguments.input.open("r", encoding="utf-8", newline="") as input_file,
        arguments.output.open("w", encoding="utf-8", newline="\n") as output_file,
    ):
        for line_number, line_with_ending in enumerate(input_file, start=1):
            raw_line = line_with_ending.rstrip("\r\n")
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as decode_error:
                print(
                    f"오류: {arguments.input} {line_number}번째 줄 JSON 파싱 실패: {decode_error.msg}",
                    file=sys.stderr,
                )
                return 1
            input_line_count += 1
            if record["id"] in target_ids:
                output_file.write(raw_line + "\n")
                kept_doc_type_counts[record["doc_type"]] += 1
                written_ids.add(record["id"])

    if written_ids != target_ids:
        missing_ids = sorted(target_ids - written_ids, key=str)
        print(
            f"오류: 원본에 없는 대상 id {len(missing_ids)}개: {missing_ids[:MISSING_ID_PREVIEW_LIMIT]}",
            file=sys.stderr,
        )
        arguments.output.unlink()
        return 1

    kept_line_count = sum(kept_doc_type_counts.values())
    print(f"입력 행 수: {input_line_count}")
    print(f"남긴 행 수: {kept_line_count}")
    print(f"뺀 행 수: {input_line_count - kept_line_count}")
    print(f"남긴 유형 수: {len(kept_doc_type_counts)}")
    print("유형별 남긴 행 수:")
    for doc_type, line_count in sorted(kept_doc_type_counts.items()):
        print(f"  {doc_type}: {line_count}")
    print(f"출력 SHA-256: {compute_file_sha256(arguments.output)}")
    return 0


if __name__ == "__main__":
    sys.exit(build_target_dataset())
