import logging

from qdrant_client import QdrantClient
from qdrant_client.models import (
    CreateAlias,
    CreateAliasOperation,
    DeleteAlias,
    DeleteAliasOperation,
    Distance,
    VectorParams,
)

from kant4.rag.indexing.errors import (
    QdrantCollectionCleanupError,
    QdrantIndexAliasSwitchError,
    QdrantIndexDeleteError,
    wrap_qdrant_errors,
)
from kant4.rag.indexing.qdrant_payload import (
    build_manifest_collection_name,
    is_build_collection_of,
)

logger = logging.getLogger(__name__)

SWITCH_ALIAS_ACTION = "switch_qdrant_index_alias"
DELETE_LEGACY_ACTION = "delete_legacy_qdrant_collection"
DISCARD_BUILD_ACTION = "discard_qdrant_build_collection"
DISCARD_REPLACED_ACTION = "discard_qdrant_replaced_collection"


class QdrantCollectionCatalog:
    def __init__(self, client: QdrantClient, request_timeout_seconds: int) -> None:
        self._client = client
        self._request_timeout_seconds = request_timeout_seconds

    def resolve_physical_name(self, index_name: str) -> str | None:
        alias_target = self._find_alias_target(index_name)
        if alias_target is not None:
            return alias_target
        if index_name in self._list_collection_names():
            return index_name
        return None

    def create_cosine_collection(self, collection_name: str, vector_size: int) -> None:
        self._client.create_collection(
            collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            timeout=self._request_timeout_seconds,
        )

    def discard_unpublished_collection(
        self, index_name: str, collection_name: str
    ) -> None:
        self._discard_collection_with_manifest(
            DISCARD_BUILD_ACTION, index_name, collection_name
        )

    def publish_collection(self, index_name: str, build_collection_name: str) -> None:
        try:
            with wrap_qdrant_errors(
                QdrantIndexAliasSwitchError, SWITCH_ALIAS_ACTION, index_name
            ):
                previous_alias_target = self._find_alias_target(index_name)
                is_legacy_collection = (
                    previous_alias_target is None
                    and index_name in self._list_collection_names()
                )
        except BaseException:
            self.discard_unpublished_collection(index_name, build_collection_name)
            raise
        if is_legacy_collection:
            self._replace_legacy_collection(index_name, build_collection_name)
            return
        try:
            self._switch_alias(index_name, build_collection_name, previous_alias_target)
        except BaseException:
            self.discard_unpublished_collection(index_name, build_collection_name)
            raise
        self.discard_replaced_collections(index_name, build_collection_name)

    def discard_replaced_collections(self, index_name: str, kept_name: str) -> None:
        try:
            with wrap_qdrant_errors(
                QdrantCollectionCleanupError, DISCARD_REPLACED_ACTION, index_name
            ):
                collection_names = self._list_collection_names()
        except QdrantCollectionCleanupError:
            return
        for collection_name in collection_names:
            if collection_name != kept_name and is_build_collection_of(
                index_name, collection_name
            ):
                self._discard_collection_with_manifest(
                    DISCARD_REPLACED_ACTION, index_name, collection_name
                )

    def _replace_legacy_collection(
        self, index_name: str, build_collection_name: str
    ) -> None:
        try:
            with wrap_qdrant_errors(
                QdrantIndexDeleteError, DELETE_LEGACY_ACTION, index_name
            ):
                self._client.delete_collection(
                    index_name, timeout=self._request_timeout_seconds
                )
        except BaseException:
            self.discard_unpublished_collection(index_name, build_collection_name)
            raise
        self._discard_manifest_collection(index_name, index_name)
        try:
            self._switch_alias(index_name, build_collection_name, None)
        except BaseException:
            logger.warning(
                "기존 컬렉션을 지운 뒤 별칭 전환에 실패했다. "
                "새 색인 데이터는 컬렉션 %s 에 남겨 둔다 index=%s",
                build_collection_name,
                index_name,
            )
            raise
        self.discard_replaced_collections(index_name, build_collection_name)

    def _switch_alias(
        self, index_name: str, build_collection_name: str, previous_target: str | None
    ) -> None:
        operations: list[DeleteAliasOperation | CreateAliasOperation] = []
        if previous_target is not None:
            operations.append(
                DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=index_name))
            )
        operations.append(
            CreateAliasOperation(
                create_alias=CreateAlias(
                    collection_name=build_collection_name, alias_name=index_name
                )
            )
        )
        with wrap_qdrant_errors(
            QdrantIndexAliasSwitchError,
            SWITCH_ALIAS_ACTION,
            index_name,
        ):
            self._client.update_collection_aliases(
                change_aliases_operations=list(operations),
                timeout=self._request_timeout_seconds,
            )

    def _discard_collection_with_manifest(
        self, action: str, index_name: str, collection_name: str
    ) -> None:
        for name in (collection_name, build_manifest_collection_name(collection_name)):
            self._discard_collection(action, index_name, name)

    def _discard_manifest_collection(
        self, index_name: str, collection_name: str
    ) -> None:
        self._discard_collection(
            DELETE_LEGACY_ACTION,
            index_name,
            build_manifest_collection_name(collection_name),
        )

    def _discard_collection(
        self, action: str, index_name: str, collection_name: str
    ) -> None:
        try:
            with wrap_qdrant_errors(QdrantCollectionCleanupError, action, index_name):
                self._delete_collection_if_exists(collection_name)
        except QdrantCollectionCleanupError:
            return

    def _delete_collection_if_exists(self, collection_name: str) -> None:
        if self._client.collection_exists(collection_name):
            self._client.delete_collection(
                collection_name, timeout=self._request_timeout_seconds
            )

    def _find_alias_target(self, alias_name: str) -> str | None:
        for alias in self._client.get_aliases().aliases:
            if alias.alias_name == alias_name:
                return alias.collection_name
        return None

    def _list_collection_names(self) -> list[str]:
        return [
            collection.name for collection in self._client.get_collections().collections
        ]
