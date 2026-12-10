import re
from collections.abc import Sequence
from pathlib import Path

import pytest

from kant4.rag.indexing import (
    DocumentChunker,
    DocumentFileReader,
    InMemoryIndexStore,
    RagIndexer,
    calculate_chunk_fingerprint,
)
from kant4.rag.indexing.indexer import MERGED_CHUNK_COUNT_PARAM
from kant4.shared_model.errors import IngestError, ModelCallError
from kant4.shared_model.types import (
    Chunk,
    IndexBuildRequest,
    IndexManifest,
    IndexProgress,
    SourceDocument,
)
from tests.model_client.builders import (
    TEST_DIMENSION,
    TEST_MAX_INPUT_TOKENS,
    build_embedder,
)
from tests.model_client.failing_transports import ConnectionFailureEmbeddingTransport
from tests.rag.builders import FIXTURE_DOCUMENTS_DIR, FIXTURE_INDEX_NAME
from tests.rag.conformance import (
    assert_indexer_conforms,
    assert_indexer_merges_duplicate_chunks,
    assert_indexer_records_failed_document,
)

SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
SECTION_TEXT = "### 항목\n- 값 하나 둘 셋"


DISTINCT_FINGERPRINT_COUNT = 4
TWO_DOCUMENT_CHUNK_COUNT = 2


def build_request(
    documents_dir: Path = FIXTURE_DOCUMENTS_DIR,
    index_name: str = FIXTURE_INDEX_NAME,
    rebuild: bool = False,
) -> IndexBuildRequest:
    return IndexBuildRequest(
        documents_dir=documents_dir, index_name=index_name, rebuild=rebuild
    )


def build_indexer(store: InMemoryIndexStore | None = None) -> RagIndexer:
    return RagIndexer(
        build_embedder(), InMemoryIndexStore() if store is None else store
    )


def write_document(directory: Path, name: str, text: str) -> None:
    (directory / f"{name}.md").write_text(text, encoding="utf-8")


def build_expected_unique_chunks() -> list[Chunk]:
    embedder = build_embedder()
    chunker = DocumentChunker(embedder.count_tokens, embedder.max_input_tokens)
    documents = DocumentFileReader().read_documents(FIXTURE_DOCUMENTS_DIR).documents
    unique_chunks: list[Chunk] = []
    seen_texts: set[str] = set()
    for document in documents:
        for chunk in chunker.split_document(document):
            if chunk.text not in seen_texts:
                seen_texts.add(chunk.text)
                unique_chunks.append(chunk)
    return unique_chunks


def test_indexer_conforms_to_indexer_contract() -> None:
    assert_indexer_conforms(build_indexer(), FIXTURE_DOCUMENTS_DIR, "contract-index")


def test_indexer_merges_documents_with_same_body_by_contract(tmp_path: Path) -> None:
    single_dir = tmp_path / "single"
    duplicated_dir = tmp_path / "duplicated"
    single_dir.mkdir()
    duplicated_dir.mkdir()
    write_document(single_dir, "doc-a", SECTION_TEXT)
    write_document(duplicated_dir, "doc-a", SECTION_TEXT)
    write_document(duplicated_dir, "doc-b", SECTION_TEXT)
    assert_indexer_merges_duplicate_chunks(build_indexer(), single_dir, duplicated_dir)


def test_indexer_records_unreadable_document_by_contract(tmp_path: Path) -> None:
    write_document(tmp_path, "good", SECTION_TEXT)
    (tmp_path / "broken.md").write_bytes(b"\xff\xfe\x80 not utf-8")
    assert_indexer_records_failed_document(
        build_indexer(), tmp_path, FIXTURE_INDEX_NAME, "broken"
    )


def test_build_index_records_embedder_and_chunk_limits_in_manifest() -> None:
    embedder = build_embedder()
    manifest = build_indexer().build_index(build_request())
    assert manifest.index_name == FIXTURE_INDEX_NAME
    assert manifest.embedder_id == embedder.embedder_id
    assert manifest.embedding_dim == TEST_DIMENSION
    assert manifest.max_chunk_tokens == TEST_MAX_INPUT_TOKENS


def test_build_index_counts_chunks_and_documents_that_remain_in_the_index() -> None:
    expected_chunks = build_expected_unique_chunks()
    manifest = build_indexer().build_index(build_request())
    assert manifest.chunk_count == len(expected_chunks)
    assert manifest.document_count == len({chunk.doc_id for chunk in expected_chunks})
    assert manifest.failures == []


def test_build_index_fingerprints_ordered_chunk_ids_and_texts() -> None:
    manifest = build_indexer().build_index(build_request())
    assert SHA256_PATTERN.match(manifest.fingerprint)
    assert manifest.fingerprint == calculate_chunk_fingerprint(
        build_expected_unique_chunks()
    )


def test_calculate_chunk_fingerprint_depends_on_order_text_and_ids() -> None:
    first = Chunk(chunk_id="a#0", doc_id="a", source="a.md", text="하나")
    second = Chunk(chunk_id="b#0", doc_id="b", source="b.md", text="둘")
    changed_text = first.model_copy(update={"text": "바뀐 본문"})
    fingerprints = {
        calculate_chunk_fingerprint([first, second]),
        calculate_chunk_fingerprint([second, first]),
        calculate_chunk_fingerprint([changed_text, second]),
        calculate_chunk_fingerprint([first]),
    }
    assert len(fingerprints) == DISTINCT_FINGERPRINT_COUNT
    assert calculate_chunk_fingerprint([first, second]) == (
        calculate_chunk_fingerprint([first, second])
    )


def test_build_index_gives_same_fingerprint_for_same_documents() -> None:
    first_manifest = build_indexer().build_index(build_request())
    second_manifest = build_indexer().build_index(build_request())
    assert first_manifest.fingerprint == second_manifest.fingerprint


def test_build_index_changes_fingerprint_when_a_document_changes(
    tmp_path: Path,
) -> None:
    write_document(tmp_path, "doc", SECTION_TEXT)
    original_manifest = build_indexer().build_index(build_request(tmp_path))
    write_document(tmp_path, "doc", SECTION_TEXT + " 넷")
    changed_manifest = build_indexer().build_index(build_request(tmp_path))
    assert original_manifest.fingerprint != changed_manifest.fingerprint


def test_build_index_merges_chunks_with_same_text_and_records_the_count() -> None:
    manifest = build_indexer().build_index(build_request())
    merged_count = manifest.params[MERGED_CHUNK_COUNT_PARAM]
    assert isinstance(merged_count, int)
    assert merged_count >= 1
    first_document_chunks = [
        chunk
        for chunk in build_expected_unique_chunks()
        if chunk.doc_id == "가나전자_주식소각결정"
    ]
    assert merged_count == len(first_document_chunks)


def test_build_index_keeps_the_first_document_when_texts_are_merged() -> None:
    store = InMemoryIndexStore()
    build_indexer(store).build_index(build_request())
    hits = store.search_by_keywords(FIXTURE_INDEX_NAME, "소각 예정일", 50)
    assert hits
    assert {hit.chunk.doc_id for hit in hits} == {"가나전자_주식소각결정"}


def test_build_index_records_zero_merged_chunks_without_duplicates(
    tmp_path: Path,
) -> None:
    write_document(tmp_path, "doc-a", SECTION_TEXT)
    write_document(tmp_path, "doc-b", SECTION_TEXT + " 다른 값")
    manifest = build_indexer().build_index(build_request(tmp_path))
    assert manifest.params[MERGED_CHUNK_COUNT_PARAM] == 0
    assert manifest.chunk_count == TWO_DOCUMENT_CHUNK_COUNT


def test_build_index_keeps_request_params_in_manifest(tmp_path: Path) -> None:
    write_document(tmp_path, "doc", SECTION_TEXT)
    request = build_request(tmp_path).model_copy(update={"params": {"label": "시험"}})
    manifest = build_indexer().build_index(request)
    assert manifest.params["label"] == "시험"
    assert MERGED_CHUNK_COUNT_PARAM in manifest.params


def test_build_index_reports_progress_for_every_stage_in_order() -> None:
    events: list[IndexProgress] = []
    manifest = build_indexer().build_index(build_request(), events.append)
    stages = [event.stage for event in events]
    assert set(stages) == {"parse", "chunk", "embed", "upsert"}
    assert stages == sorted(stages, key=["parse", "chunk", "embed", "upsert"].index)
    assert events[-1] == IndexProgress(
        stage="upsert", done=manifest.chunk_count, total=manifest.chunk_count
    )


def test_build_index_reports_embedding_progress_per_batch(tmp_path: Path) -> None:
    for number in range(150):
        write_document(tmp_path, f"doc-{number:03d}", f"{SECTION_TEXT} 번호{number}")
    events: list[IndexProgress] = []
    build_indexer().build_index(build_request(tmp_path), events.append)
    embed_events = [event for event in events if event.stage == "embed"]
    assert [event.done for event in embed_events] == [64, 128, 150]
    assert {event.total for event in embed_events} == {150}


def test_build_index_works_without_progress_callback() -> None:
    assert build_indexer().build_index(build_request()).chunk_count >= 1


def test_build_index_refuses_existing_name_without_rebuild() -> None:
    store = InMemoryIndexStore()
    indexer = build_indexer(store)
    manifest = indexer.build_index(build_request())
    with pytest.raises(IngestError, match="이미 있는 색인"):
        indexer.build_index(build_request())
    assert indexer.get_manifest(FIXTURE_INDEX_NAME) == manifest


def test_build_index_overwrites_existing_name_with_rebuild(tmp_path: Path) -> None:
    write_document(tmp_path, "doc", SECTION_TEXT)
    store = InMemoryIndexStore()
    indexer = build_indexer(store)
    first_manifest = indexer.build_index(build_request(tmp_path))
    write_document(tmp_path, "other", "### 다른 항목\n- 새 값")
    second_manifest = indexer.build_index(build_request(tmp_path, rebuild=True))
    assert second_manifest.chunk_count == first_manifest.chunk_count + 1
    assert indexer.get_manifest(FIXTURE_INDEX_NAME) == second_manifest


def test_build_index_allows_rebuild_flag_for_new_name() -> None:
    manifest = build_indexer().build_index(build_request(rebuild=True))
    assert manifest.chunk_count >= 1


def test_build_index_keeps_old_index_when_new_build_finds_nothing(
    tmp_path: Path,
) -> None:
    store = InMemoryIndexStore()
    indexer = build_indexer(store)
    manifest = indexer.build_index(build_request())
    write_document(tmp_path, "empty", "   \n")
    with pytest.raises(IngestError, match="색인할 청크가 없다"):
        indexer.build_index(build_request(tmp_path, rebuild=True))
    assert indexer.get_manifest(FIXTURE_INDEX_NAME) == manifest
    assert store.search_by_keywords(FIXTURE_INDEX_NAME, "소각", 5)


def test_build_index_keeps_old_index_when_embedding_fails() -> None:
    store = InMemoryIndexStore()
    manifest = build_indexer(store).build_index(build_request())
    failing_indexer = RagIndexer(
        build_embedder(ConnectionFailureEmbeddingTransport()), store
    )
    with pytest.raises(ModelCallError):
        failing_indexer.build_index(build_request(rebuild=True))
    assert store.read_manifest(FIXTURE_INDEX_NAME) == manifest


def test_build_index_raises_ingest_error_for_missing_documents_folder(
    tmp_path: Path,
) -> None:
    with pytest.raises(IngestError, match="문서 폴더가 없다"):
        build_indexer().build_index(build_request(tmp_path / "missing"))


def test_build_index_records_unreadable_document_in_failures(tmp_path: Path) -> None:
    write_document(tmp_path, "good", SECTION_TEXT)
    (tmp_path / "broken.md").write_bytes(b"\xff\xfe\x80 not utf-8")
    manifest = build_indexer().build_index(build_request(tmp_path))
    assert manifest.chunk_count == 1
    assert [(failure.doc_id, failure.stage) for failure in manifest.failures] == [
        ("broken", "parse")
    ]


def test_build_index_records_empty_document_in_failures(tmp_path: Path) -> None:
    write_document(tmp_path, "good", SECTION_TEXT)
    write_document(tmp_path, "empty", "# 제목\n\n(doc_id 1 ~ 1, 조각 1개)\n")
    manifest = build_indexer().build_index(build_request(tmp_path))
    assert manifest.chunk_count == 1
    assert [(failure.doc_id, failure.stage) for failure in manifest.failures] == [
        ("empty", "chunk")
    ]
    assert "본문이 비어" in manifest.failures[0].reason


def test_build_index_records_document_with_oversize_line_in_failures(
    tmp_path: Path,
) -> None:
    oversize_line = " ".join(f"단어{number}" for number in range(TEST_MAX_INPUT_TOKENS))
    write_document(tmp_path, "good", SECTION_TEXT)
    write_document(tmp_path, "oversize", f"### 제목\n{oversize_line}")
    manifest = build_indexer().build_index(build_request(tmp_path))
    assert manifest.chunk_count == 1
    assert [(failure.doc_id, failure.stage) for failure in manifest.failures] == [
        ("oversize", "chunk")
    ]


class SameIdChunker(DocumentChunker):
    def split_document(self, document: SourceDocument) -> list[Chunk]:
        return [
            Chunk(
                chunk_id="same#0",
                doc_id=document.doc_id,
                source=document.source,
                text=document.text,
            )
        ]


def test_build_index_records_duplicate_chunk_id_in_failures(tmp_path: Path) -> None:
    write_document(tmp_path, "doc-a", "본문 하나")
    write_document(tmp_path, "doc-b", "본문 둘")
    embedder = build_embedder()
    indexer = RagIndexer(
        embedder,
        InMemoryIndexStore(),
        chunker=SameIdChunker(embedder.count_tokens, embedder.max_input_tokens),
    )
    manifest = indexer.build_index(build_request(tmp_path))
    assert manifest.chunk_count == 1
    assert [(failure.doc_id, failure.reason) for failure in manifest.failures] == [
        ("doc-b", "중복 chunk_id: same#0")
    ]


def test_get_manifest_returns_none_for_unknown_index() -> None:
    assert build_indexer().get_manifest("unknown") is None


def test_build_index_writes_chunks_and_manifest_with_one_store_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryIndexStore()
    write_calls: list[str] = []
    original_write_index = store.write_index

    def record_write_index(
        index_name: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        manifest: IndexManifest,
    ) -> None:
        write_calls.append(index_name)
        original_write_index(index_name, chunks, vectors, manifest)

    monkeypatch.setattr(store, "write_index", record_write_index)
    manifest = build_indexer(store).build_index(build_request())
    assert write_calls == [FIXTURE_INDEX_NAME]
    assert store.read_manifest(FIXTURE_INDEX_NAME) == manifest


def test_build_index_keeps_previous_index_when_the_store_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = InMemoryIndexStore()
    write_document(tmp_path, "doc", "첫 번째 본문")
    first_manifest = build_indexer(store).build_index(build_request(tmp_path))

    def fail_to_write_index(
        index_name: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        manifest: IndexManifest,
    ) -> None:
        raise IngestError("injected")

    monkeypatch.setattr(store, "write_index", fail_to_write_index)
    write_document(tmp_path, "doc", "두 번째 본문")
    with pytest.raises(IngestError):
        build_indexer(store).build_index(build_request(tmp_path, rebuild=True))
    assert store.read_manifest(FIXTURE_INDEX_NAME) == first_manifest
