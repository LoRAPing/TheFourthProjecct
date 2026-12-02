# TheFourthProjecct

KANT 4번째 팀프로젝트입니다. Qwen3-14B를 SFT(LoRA/QLoRA)로 학습하고, 학습한 모델을 FastAPI + RAG 서비스로 시연합니다. 데이터는 FinDart 공시 문서입니다.

이 README는 **테스트와 실험을 해 보는 방법**을 적습니다. 구조와 계약은 `.claude/skills/project-structure/SKILL.md`, 코딩 규칙은 `.claude/skills/coding-guide/SKILL.md`, 계약 변경 이력은 `contracts/CHANGELOG.md`에 있습니다.

## 한눈에 보기

```
질문 → app/api(POST /userquery) → rag(검색 → 문맥 → 프롬프트 → 모델 호출 → 검증) → 답변 + 출처
                                    │            │
                                    │            └ model_client (embedding · rerank · generation · judge)
                                    └ 저장소: 색인(JSON 파일 또는 Qdrant) · 세션 이력(PostgreSQL) · (선택) 캐시(Redis)
```

- **기본값은 모두 목업**입니다. 키도 서버도 없이 `fake` 전달 방식과 JSON 파일 색인으로 질문 한 건이 끝까지 돕니다.
- 실제 서비스(Qdrant · PostgreSQL · Redis · Langfuse)는 **환경변수로 켭니다**. 코드의 기본값을 바꾸지 않습니다.
- 모델 서버를 부르는 `http` · `local` 전달 방식은 아직 구현하지 않았습니다. 설정하면 "미구현 전달 방식" 오류가 납니다.

## 준비

필요한 것: Python 3.12, [uv](https://docs.astral.sh/uv/), (선택) Docker Desktop.

```powershell
uv sync
```

환경변수 이름은 `.env.example`에 있습니다(값은 비어 있습니다). `.env`는 커밋하지 않습니다. 기본 실험에는 `.env`가 필요 없습니다.

## 1. 테스트

```powershell
uv run pytest -q                 # 전체 (서버 · 키 없이 약 15초)
uv run pytest -q tests/rag       # 폴더별
```

실제 모델 · Qdrant · PostgreSQL · Redis · Langfuse를 부르는 테스트는 없습니다. 가짜 객체, `QdrantClient(":memory:")`, `fakeredis`만 씁니다. 각 폴더가 무엇을 검증하는지는 계약안 아티팩트의 「테스트」 절에 정리했습니다.

코드를 바꿨다면 아래 다섯 개를 모두 통과시킵니다.

```powershell
uv run ruff check src tests
uv run ruff format --check src tests
uv run pyright
uv run mypy src tests
uv run pytest -q tests/<바뀐 폴더>
```

`tests/test_layer_rules.py`가 폴더 사이 import 방향과 외부 패키지 위치(`langfuse` · `fastapi` · `qdrant_client` · `psycopg` · `redis`)를 검사합니다.

## 2. 목업으로 질문 해 보기 (서버 없이)

테스트용 합성 문서(`tests/fixtures/documents`)를 색인하고 질문합니다. 색인은 `.index/`에 JSON 파일로 저장됩니다(git 제외).

```powershell
$env:DOCUMENTS_DIR = "tests/fixtures/documents"
uv run python -m kant4.app.cli index --rebuild
uv run python -m kant4.app.cli ask "가나전자는 주식소각을 결정했나요?"
uv run python -m kant4.app.cli ask --mode naive "가나전자는 주식소각을 결정했나요?"
```

- 검색 방식은 `--mode naive | hybrid | hybrid_rerank`입니다.
- 답변은 가짜 모델이 만든 `[가짜 답변] …` 문장이고, 출처(`citations`)와 `meta`(모델 이름 `fake-base`, 지연 시간 등)가 함께 나옵니다.
- 실제 문서는 `data/raw/`에 `.md` 파일로 두면 됩니다(커밋하지 않습니다). `DOCUMENTS_DIR`을 바꾸지 않으면 이 폴더를 읽습니다.

API 서버를 띄워 볼 때:

```powershell
uv run uvicorn kant4.app.api:create_api_app --factory --port 8000
```

`http://127.0.0.1:8000/docs`에서 `POST /userquery`를 눌러 볼 수 있습니다. 색인을 만든 뒤에 서버를 (재)시작해야 `GET /health`의 `index_ready`가 `true`가 됩니다. 계약은 `contracts/openapi.json`에 있습니다(`uv run python scripts/export_openapi.py`로 다시 만듭니다).

## 3. docker compose로 전체 구동

Qdrant · PostgreSQL · api를 함께 띄웁니다(Redis는 기본으로 뜨지 않습니다). 처음에는 이미지를 받고 빌드해서 몇 분 걸립니다.

```powershell
Copy-Item .env.example .env       # .env 에 POSTGRES_PASSWORD 를 채운다 (영문 · 숫자 · - _ . ~ 만)
docker compose up -d --build --wait
docker compose --profile tools run --rm cli index --rebuild
docker compose restart api
```

- 색인할 문서는 `./data/raw/*.md`입니다. 합성 문서로 먼저 해 보려면 마지막 줄 대신 아래처럼 마운트합니다.

  ```powershell
  docker compose --profile tools run --rm -v "${PWD}/tests/fixtures/documents:/data/raw:ro" cli index --rebuild
  ```
- 끝내려면 `docker compose down`(볼륨 유지) 또는 `docker compose down -v`(색인 · 세션 이력까지 삭제)입니다.
- 호스트 포트는 `127.0.0.1`에만 열립니다. 이미 쓰는 포트가 있으면 `.env`의 `API_PORT`, `QDRANT_HTTP_PORT`, `POSTGRES_PORT`(Redis를 쓸 때는 `REDIS_PORT`)로 바꿉니다.

compose에서는 색인이 Qdrant에, 세션 이력이 PostgreSQL에 저장됩니다(`INDEX_STORE=qdrant`, `SESSION_STORE=postgres`). 모델은 아직 가짜입니다.

Redis 캐시(답변 캐시 · 세션 조회 캐시) 코드는 남아 있지만 **기본 꺼짐**이고 현재 사용하지 않습니다. 쓰려면 `docker compose --profile cache up -d redis`로 Redis를 띄우고, `.env`에 `CACHE_ENABLED=true` · `SESSION_CACHE_ENABLED=true`와 `REDIS_URL`(예: `redis://redis:6379/0`)을 적고 api를 다시 만듭니다(`docker compose up -d api`).

**보안 주의.** `GET /session/{session_id}`에는 인증이 없어서 `session_id`를 아는 사람은 누구나 그 세션의 질문 · 답변을 볼 수 있고, 질문 · 답변은 PostgreSQL에 원문 그대로 저장됩니다(멀티턴에서 이력을 프롬프트에 다시 넣으려면 원문이 필요합니다). 키 · 토큰 · 이메일 가리기는 로그와 Langfuse로 올라가는 텍스트에서만 합니다(세션에 저장되는 질문 · 답변은 원문 그대로). 로컬 시연 전용이며, 외부에 공개하려면 접근 제어와 저장 범위 정책이 필요합니다.

## 4. 실험 방법

아래는 모두 compose를 띄운 상태에서 하는 확인입니다. 요청은 PowerShell이 아니라 **컨테이너 안에서** 보내면 한글 인코딩 문제가 없습니다.

```powershell
docker compose exec -T api python -c "import json,urllib.request as u; r=u.Request('http://localhost:8000/userquery', data=json.dumps({'question':'가나전자는 주식소각을 결정했나요?','retrieval_mode':'hybrid','session_id':'session-demo0001'}).encode(), headers={'Content-Type':'application/json'}); print(json.loads(u.urlopen(r).read()))"
```

| 보고 싶은 것 | 방법 | 기대 결과 |
|---|---|---|
| 답변 캐시 (선택, 기본 꺼짐) | Redis 프로필과 `CACHE_ENABLED=true` · `REDIS_URL`을 켠 뒤 같은 질문을 두 번 보낸다 | 두 번째 `meta.cache_hit=true`, 토큰 `null`, `request_id`는 새 값. 꺼져 있으면 항상 `false` |
| 검색 방식 비교 | `retrieval_mode`를 `naive` / `hybrid` / `hybrid_rerank`로 바꿔 보낸다 | 캐시를 켰다면 방식마다 따로 캐시된다(서로 적중하지 않음). `hybrid_rerank`의 재순위는 지금 가짜(단어 겹침 점수) |
| 세션 이력 | 같은 `session_id`로 두 번 질문한 뒤 `GET /session/{session_id}` | `turn_count=2`, 턴이 오래된 순. `?limit=1`은 최신 1개 |
| 오류 응답은 기록 안 됨 | `docker compose stop qdrant` 후 질문 | 502 `retrieval_failed`, `turn_count` 그대로 |
| Redis 장애 (캐시를 켰을 때만) | `docker compose stop redis` 후 질문 · 조회 | 정상 응답(첫 요청 약 1초, 이후 빠름), api 로그에 경고. 켜면 api 재시작 없이 복구 |
| PostgreSQL 장애 | `docker compose stop postgres` 후 질문 · 조회 | 질문은 `answered`, `/session`은 503. 켜면 api 재시작 없이 복구 |
| 영속성 | `docker compose down` 후 `up -d --wait` | 색인 · 이력이 그대로 |
| 종료 정리 | `docker compose stop api` 후 `docker compose logs api` | 연결 정리 후 종료 코드 0. 정리가 실패하면 `종료 정리 실패 action=… error=…` 경고 |

실패 로그는 `docker compose logs api`에서 `action=<동작> error=<오류 클래스>` 형태로 찾습니다. 질문 · 답변 본문과 비밀번호는 로그에 남지 않습니다.

**캐시는 기본 꺼짐입니다.** 켰다면 모델 평가는 `CACHE_ENABLED=false`로 실행합니다. 답변 캐시가 적중하면 모델을 부르지 않아 시간 · 토큰 지표가 왜곡됩니다.

## 5. 주요 환경변수

전체 목록은 `.env.example`입니다. 실험에 자주 쓰는 것만 적습니다. 모두 비워 두면 기본값(목업)입니다.

| 변수 | 기본 | 설명 |
|---|---|---|
| `DOCUMENTS_DIR` / `INDEX_DIR` / `INDEX_NAME` | `data/raw` / `.index` / `default` | 색인할 문서 폴더, JSON 색인 위치, 색인 이름 |
| `INDEX_STORE` | `json` | `qdrant`로 바꾸면 `QDRANT_URL` 필요 |
| `INDEX_WAIT_SECONDS` | `0` | api 시작 때 색인이 준비되길 기다리는 시간 |
| `SESSION_STORE` | `none` | `postgres`로 바꾸면 `DATABASE_URL` 필요. `none`이면 `/session`은 항상 404 |
| `CACHE_ENABLED` / `SESSION_CACHE_ENABLED` | `false` | 답변 캐시 / 세션 조회 캐시. 기본 꺼짐 · 현재 사용하지 않음. 켜면 `REDIS_URL` 필요 |
| `RETRIEVAL_MODE` / `RETRIEVAL_K` | `hybrid` / `5` | 기본 검색 방식과 가져올 청크 수 |
| `RETRIEVAL_SCORE_THRESHOLD` | 없음 | 현재 미반영: 값을 읽기만 하고 검색에는 쓰이지 않습니다 |
| `*_TRANSPORT` (`EMBEDDING` · `RERANK` · `GENERATION_BASE` · `GENERATION_TUNED` · `JUDGE`) | `fake` | 모델 호출 방식. `http` · `local`은 아직 미구현 |
| `LANGFUSE_ENABLED` 외 3개 | 꺼짐 | 켜면 요청마다 trace를 기록하고, 실패해도 응답은 그대로 나감 |

## 알려진 한계

- **재색인 후 api 재시작.** 재색인은 새 컬렉션에 청크와 manifest를 모두 쓴 뒤 마지막에 별칭을 한 번만 바꾸는 방식이라(JSON 저장소는 파일 교체, 메모리 저장소는 대입) 어느 단계에서 실패해도 기존 색인(청크와 manifest)이 그대로 남습니다. 하지만 떠 있는 api는 다른 프로세스의 재색인을 알지 못합니다(벡터 검색은 바로 새 색인을 보지만, 키워드 검색 캐시와 매니페스트는 api 시작 때 읽은 값이라 둘이 어긋날 수 있습니다). 재색인이 끝나면 `docker compose restart api`를 합니다.
- **`RETRIEVAL_SCORE_THRESHOLD` 미반영.** 검색 방식마다 점수 척도가 달라 방식별로 정해야 합니다. 실제 임베딩 · 골든 데이터셋이 생긴 뒤에 정합니다.
- **문맥 토큰 예산은 근사입니다.** 청크 본문의 공백 기준 토큰만 세고, 시스템 프롬프트 · 질문 · 헤더는 세지 않으며 생성 · 임베딩 모델의 토크나이저와 다를 수 있습니다. 실제 모델을 붙일 때 `ModelInput.token_count`로 최종 프롬프트를 검증하고 `Generator`에도 토큰 세기가 필요합니다.
- **인증 없음.** `/userquery` · `/session/{session_id}`에 인증이 없고 세션 질문 · 답변은 원문으로 저장됩니다(3장 보안 주의).

## 폴더 구조

```
src/kant4/
  app/            api(FastAPI) · cli(index · ask)
  rag/            indexing · retrieval · context · prompting · answering · session · cache · assembly.py
  model_client/   embedding · rerank · generation · judge · transports(fake)
  observability/  Langfuse 기록기 · no-op
  shared_model/   폴더끼리 주고받는 타입 · Protocol · 예외 (계약)
  util/           설정 · 로깅 · 비밀값 가리기 · 공용 도구
tests/            src 와 같은 구조 + test_layer_rules.py
contracts/        openapi.json · CHANGELOG.md
docker-compose.yml  Dockerfile
```

데이터 라이선스: FinDart 문서와 질문셋은 CC BY-NC 4.0입니다.
