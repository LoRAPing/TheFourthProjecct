import importlib.util

TRAINING_STACK_MODULES = ("torch", "transformers", "peft")
TRAINING_STACK_TEST_FILES = ["test_generation_runner.py"]


def is_training_stack_installed() -> bool:
    return all(
        importlib.util.find_spec(module_name) is not None
        for module_name in TRAINING_STACK_MODULES
    )


collect_ignore: list[str] = (
    [] if is_training_stack_installed() else TRAINING_STACK_TEST_FILES
)
