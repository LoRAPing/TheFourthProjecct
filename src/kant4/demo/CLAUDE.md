# demo — React 클라이언트

## 범위

질문 입력, 검색 방식 선택, 응답 상태별 화면, 세션 이력 복원. 파이썬 패키지가 아니라 Node 프로젝트이고 `src/kant4/demo/` 가 Docker 빌드 컨텍스트다. 이 폴더에 파이썬 파일을 두지 않는다.

`server/`는 화면 로그만 받아 `src/kant4/demo/logs/`의 날짜별 파일에 저장하는 Node.js(winston) 서버다. 질문·답변 요청은 거치지 않는다. `/client-logs`는 프론트엔드 안의 약속이라 `contracts/openapi.json`에 넣지 않는다. 질문·답변·세션 id는 로그로 보내지 않는다(`src/lib/logger.ts`).

## 소비하는 계약

- `contracts/openapi.json`(`/health`, `/userquery`, `/session/{session_id}`)이 유일한 약속이다. **TS 타입은 이 파일에서 생성**하고 손으로 따로 쓰지 않는다. 생성 파일(`src/api/generated/*`)은 커밋하고, Docker 빌드에서는 생성하지 않는다(`contracts/`가 빌드 컨텍스트 밖이다).
- `Citation.book_id` 는 문서 식별자(`Chunk.doc_id`), `file_name` 은 출처(`Chunk.source`)이고, `page` 는 `null` 일 수 있다.
- 백엔드는 `docker compose up -d --build --wait`(저장소 루트)로 띄우고 `http://localhost:8000/docs`에서 본다. 개발 서버(`npm run dev`)는 `/health` · `/userquery` · `/session` 을 `127.0.0.1:8000` 으로 넘긴다.
- 브라우저에서 api 를 직접 부르려면 api 환경의 `CORS_ALLOW_ORIGINS`에 개발 서버 주소를 적는다. 개발 서버 프록시를 쓰면 설정이 필요 없다.

## 화면 책임

| status | 화면 |
|---|---|
| `answered` | 답변 + 출처(문서명, 쪽수가 있으면 쪽수) |
| `needs_clarification` | 되묻는 문장 + 보완 질문 입력 (대화 메모리가 없어도 완성된 질문을 새로 보내면 된다) |
| `abstained` | 보류 이유 + 필요한 자료 설명. 오류처럼 보이지 않게 구분 |
| `error` | 사용자용 오류 문구. `error_code`는 로그용 |

- 상태 판단, 출처 매핑, 점수 계산은 하지 않는다. 서버가 준 값을 보여준다.
- `source_id`(S1…)는 요청 안에서만 유효하다. 화면에는 `citations`의 문서명(과 쪽수)을 보여주고 `source_id`는 노출하지 않는다.
- `/health`의 `supported_modes`로 검색 방식 선택지를 만든다. 기본 검색 방식은 서버와 같은 `hybrid` 다.
- 세션: 첫 질문 전에 UUID를 만들어 `session_id`로 보낸다. 새로고침 후 `GET /session/{id}`로 이력을 복원하고, 404면 새 세션을 시작한다. 503 은 이력을 읽지 못한 것으로 본다.
- 오류 처리: 422(스키마 검증), 400(`invalid_input`, 예: 질문이 너무 김), 5xx(`status=error` 본문). 질문은 최대 500자라 입력 단계에서 막는다.
- 개발자용으로 `meta`(지연·토큰·비용·`cache_hit`·모델 이름·프롬프트 버전)를 보여줄 수 있다. 모르는 값은 `null`이니 0으로 표시하지 않는다.

## 확인

OpenAPI가 바뀌면 타입을 다시 생성하고 빌드·타입 검사를 통과시킨다.

`src/kant4/demo/`에서 `npm run check:api` · `lint` · `format:check` · `typecheck` · `build` · `test`를 돌린다.
