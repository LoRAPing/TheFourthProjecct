import pytest

pytest.register_assert_rewrite("tests.model_client.conformance")
pytest.register_assert_rewrite("tests.observability.conformance")
pytest.register_assert_rewrite("tests.rag.conformance")
