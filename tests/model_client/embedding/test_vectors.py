import pytest

from kant4.model_client.embedding.vectors import check_vector_shapes, normalize_vector
from kant4.shared_model.errors import ModelCallError
from tests.model_client.conformance import calculate_vector_length

DIMENSION = 3
LENGTH_TOLERANCE = 1e-9


def test_check_vector_shapes_accepts_matching_vectors() -> None:
    check_vector_shapes([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], 2, DIMENSION)


def test_check_vector_shapes_rejects_wrong_vector_count() -> None:
    with pytest.raises(ModelCallError, match="개수"):
        check_vector_shapes([[1.0, 0.0, 0.0]], 2, DIMENSION)


def test_check_vector_shapes_rejects_wrong_dimension_with_index() -> None:
    with pytest.raises(ModelCallError, match="1번"):
        check_vector_shapes([[1.0, 0.0, 0.0], [1.0, 0.0]], 2, DIMENSION)


def test_normalize_vector_returns_unit_length_vector() -> None:
    normalized = normalize_vector([3.0, 0.0, 4.0])
    assert normalized == pytest.approx([0.6, 0.0, 0.8])
    assert abs(calculate_vector_length(normalized) - 1.0) < LENGTH_TOLERANCE


def test_normalize_vector_rejects_zero_vector() -> None:
    with pytest.raises(ModelCallError, match="길이가 0"):
        normalize_vector([0.0, 0.0, 0.0])
