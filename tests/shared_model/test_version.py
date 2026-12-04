import re

from kant4.shared_model.version import CONTRACT_VERSION

SEMANTIC_VERSION_PATTERN = re.compile(r"^\d+\.\d+\.\d+$")


def test_contract_version_equals_expected_value() -> None:
    assert CONTRACT_VERSION == "0.4.0"


def test_contract_version_is_semantic_version() -> None:
    assert SEMANTIC_VERSION_PATTERN.match(CONTRACT_VERSION) is not None
