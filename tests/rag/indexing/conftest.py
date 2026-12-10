from collections.abc import Iterator

import pytest

from kant4.rag.indexing.qdrant_factory import CREATED_STORES


@pytest.fixture(autouse=True)
def forget_created_qdrant_stores() -> Iterator[None]:
    CREATED_STORES.take_resources()
    yield
    CREATED_STORES.take_resources()
