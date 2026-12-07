import importlib.util

EVALUATION_STACK_MODULES = ("openai", "ragas")
EVALUATION_STACK_TEST_FILES = ["test_openai_integration.py"]


def is_evaluation_stack_installed() -> bool:
    return all(
        importlib.util.find_spec(module_name) is not None
        for module_name in EVALUATION_STACK_MODULES
    )


collect_ignore: list[str] = (
    [] if is_evaluation_stack_installed() else EVALUATION_STACK_TEST_FILES
)
