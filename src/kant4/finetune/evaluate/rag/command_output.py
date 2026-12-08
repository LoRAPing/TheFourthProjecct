import sys

EXIT_SUCCESS = 0
EXIT_FAILED = 1


def write_output_line(text: str) -> None:
    sys.stdout.write(f"{text}\n")


def write_error_line(text: str) -> None:
    sys.stderr.write(f"{text}\n")
