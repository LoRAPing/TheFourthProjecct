# 계약 변경 기록

계약(`src/kant4/shared_model` 의 타입·인터페이스·오류, `src/kant4/app/api` 의 경로·HTTP 상태표)이 바뀌면 `CONTRACT_VERSION` 을 올리고 같은 버전의 항목을 여기에 쓴다.
항목 제목은 `## [x.y.z]` 형식이다. `contracts/openapi.json` 은 `uv run python scripts/export_openapi.py` 로 다시 만든다.

## [0.4.0]

모델 출력과 API 응답에서 `reason` 을 없애며 바뀐 점.

- `QueryResponse.reason` 을 뺐다(필수 문자열 필드 삭제). 응답은 `request_id`, `status`, `answer`, `citations`, `error_code`, `meta` 만 가진다. 응답 모델은 `extra="forbid"` 라서 `reason` 이 든 옛 응답 JSON 은 읽히지 않는다.
- 모델 출력 JSON 은 `status`, `answer`, `source_ids` 세 키다. `reason` 키가 있으면 형식 위반(`output_invalid`)이다.
- 서버가 만들던 사유는 `answer` 문구로 합쳤다. 검색 결과가 없거나 문맥 예산에 맞는 자료가 없으면 `abstained` + 고정 문구(`NO_EVIDENCE_ANSWER`) 하나로 답한다. 오류 응답은 `error_code` 별 고정 `answer` 문구만 가진다.
- `QueryMeta.prompt_version` 이 `v1` → `v2` 로 바뀐다. 답변 캐시 키에 프롬프트 버전이 들어가므로 옛 캐시 항목은 새 요청에서 읽히지 않는다.
- OpenAPI 문서: `info.version` 은 `0.4.0`, `QueryResponse` 스키마에서 `reason` 이 빠진다.

## [0.3.0]

PostgreSQL 세션 이력과 `/session/{session_id}` 조회를 구현하며 바뀐 점.

- 인터페이스: `SessionService` 를 더했다. `async get_session(session_id, limit) -> SessionInfo | None` 이고, 한 번도 기록되지 않은 세션은 `None`, 조회 실패는 예외다(둘을 섞지 않는다). 인터페이스는 아홉 개가 됐다.
- `GET /session/{session_id}` 를 구현했다: 기록이 있으면 200 `SessionInfo`(턴은 오래된 것에서 최신 순, `limit` 개까지, `turn_count` 는 전체 개수, `expires_at` 은 항상 `null`), 없으면 404 + `ApiError(session_not_found)`.
- 조회 실패 시 HTTP 503 + `ApiError(internal)` 를 돌려준다. `ErrorCode` 에 새 값은 없다. `limit`(1~100, 기본 20)과 `session_id` 형식 검증(422)은 그대로다.
- 질문에 `session_id` 가 있고 응답 `status` 가 `error` 가 아니면 그 질의응답이 세션에 기록된다. 기록하는 `question` 은 질문 원문이다(키 · 토큰 · 이메일 가리기는 Langfuse 로 올라갈 때만 한다). 기록이 실패해도 `POST /userquery` 응답은 그대로 나간다.
- `SessionTurn` · `SessionInfo` · `QueryRequest` 의 필드는 바뀌지 않았다. 이력을 프롬프트에 넣는 멀티턴은 없다.
- OpenAPI 문서: `info.version` 은 `0.3.0`, `/session/{session_id}` 의 요약 문구에서 stub 설명을 뺐고 503 응답을 더했다.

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
