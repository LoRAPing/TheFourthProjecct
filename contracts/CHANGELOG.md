# 계약 변경 기록

계약(`src/kant4/shared_model` 의 타입·인터페이스·오류, `src/kant4/app/api` 의 경로·HTTP 상태표)이 바뀌면 `CONTRACT_VERSION` 을 올리고 같은 버전의 항목을 여기에 쓴다.
항목 제목은 `## [x.y.z]` 형식이다. `contracts/openapi.json` 은 `uv run python scripts/export_openapi.py` 로 다시 만든다.

## [0.2.0]

shipping_rag 0.1.1 에서 옮겨 오며 바뀐 점.

- 경로: `POST /query` → `POST /userquery`. `/health`, `/session/{session_id}` 와 `ERROR_HTTP_STATUS` 표는 그대로다.
- `Citation.page` 가 `null` 을 허용한다(`int | null`, 1 이상).
- `QueryMeta` 에 선택 필드 4개를 더했다: `model_name`, `model_role`(`base` · `tuned` · `judge`), `adapter_commit_sha`, `prompt_version`. 모두 `null` 이 가능하다.
- 용어: 문서(md 파일) 하나의 식별자는 `doc_id`(파일 이름에서 `.md` 를 뺀 값), 검색 단위는 `Chunk`(`chunk_id` = `doc_id#순번`)다. `Chunk.book_id` → `doc_id`, `Chunk.file_name` → `source`, `Chunk.page_start`·`page_end` → `pages`(`null` 가능), `IngestFailure.book_id` → `doc_id`. `Citation.book_id`·`file_name` 필드 이름은 그대로이고 값이 `Chunk.doc_id`·`Chunk.source` 다.
- `GET /session/{session_id}` 는 stub 이다. 항상 404 + `ApiError(session_not_found)` 를 돌려주고, OpenAPI 에는 200 응답 스키마로 `SessionInfo` 를 남긴다. 세션 저장·멀티턴·캐시는 없다.
- 평가 타입을 뺐다: `GoldenItem`, `RetrievalReport`, `AnswerEvaluation` 등(`finetune` 소관).
- 인터페이스는 `Embedder`, `Reranker`, `Generator`, `Judge`, `Indexer`, `Retriever`, `AnswerService`, `TraceRecorder` 여덟 개이고, 메서드 이름은 동사 + 목적어다(`build_index`, `get_manifest`, `retrieve_chunks`, `answer_question`).
- OpenAPI 문서: `info.title` 은 `KANT 4 RAG API`, `info.version` 은 계약 버전이다. operationId 는 `report_health_health_get`, `answer_user_query_userquery_post`, `get_session_info_session__session_id__get` 다.
