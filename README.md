# TheFourthProjecct

KANT 4번째 팀프로젝트입니다. Qwen3-14B를 SFT(LoRA/QLoRA)로 학습하고, 학습한 모델을 FastAPI + RAG 서비스로 시연합니다. 데이터는 FinDart 공시 문서입니다.

이 README는 **테스트와 실험을 해 보는 방법**을 적습니다. 구조와 계약은 `.claude/skills/project-structure/SKILL.md`, 코딩 규칙은 `.claude/skills/coding-guide/SKILL.md`, 계약 변경 이력은 `contracts/CHANGELOG.md`에 있습니다.

## 한눈에 보기

```
질문 → app/api(POST /userquery) → rag(회사 판정 → 검색 → 문맥 → 프롬프트 → 모델 호출 → 검증) → 답변 + 출처
                                    │            │
                                    │            └ model_client (embedding · rerank · generation · judge)
                                    └ 저장소: 색인(JSON 파일 또는 Qdrant) · 세션 이력(PostgreSQL) · (선택) 캐시(Redis)
```

**질문 처리 흐름과 응답 상태**

1. 질문마다 먼저 결정 모델(`DECISION_*`, 기본 `typesafe/jev-1.14`)에 "지원 회사 10곳 중 하나가 이름이나 약칭으로 들어 있는가"를 묻습니다(`noul` 확률이 `COMPANY_DETECTION_THRESHOLD` 이상이면 회사 있음). 목업(`DECISION_TRANSPORT=fake`)은 항상 "회사 있음"이라 기존 동작 그대로입니다.
2. 회사가 없으면 검색도 모델 호출도 하지 않고 고정 문구로 `needs_clarification` 을 돌려줍니다(출처 없음, 답변 캐시에 저장하지 않음, `session_id` 가 있으면 세션에는 기록). 되묻는 대상은 회사 하나뿐이고 기간 · 공시 종류는 묻지 않습니다.
3. 같은 `session_id` 로 이어 회사를 말하면(마지막 턴이 이 고정 문구의 `needs_clarification` 일 때) 서버가 `[원래 질문 → 고정 문구 → 답 + 검색 자료]` 멀티턴으로 모델을 부릅니다. 검색 질의는 원래 질문과 이번 답을 이은 문장이고, 답변 캐시 키에도 둘이 모두 들어갑니다. 이번에도 회사가 없으면 다시 되묻고 원래 질문은 유지됩니다. `session_id` 가 없거나 세션을 읽지 못하면 보류 중인 질문이 없는 것으로 봅니다. 이 멀티턴에는 `SESSION_STORE=postgres` 가 필요하고, `SESSION_STORE=none` 이거나 `session_id` 가 없으면 되묻기 문구가 "회사 이름과 원래 질문을 함께 다시 보내 달라"는 안내로 바뀝니다(이 문구는 이어 받기 판정에 쓰이지 않습니다). 연속 되묻기가 길어도 첫 질문이 유지됩니다.
4. 모델은 되묻지 않습니다. 모델이 고르는 상태는 `answered` · `abstained` 둘이고, 모델이 `needs_clarification` 을 내면 형식 오류(`output_invalid`)로 처리합니다.
5. 결정 모델 호출이 실패하면(타임아웃 `model_timeout` 504, 호출 실패 `model_failed` 502, 형식 오류 `output_invalid` 502) 대체 판정 없이 오류로 응답하고 세션에는 기록하지 않습니다. 질문마다 결정 모델 호출이 한 번씩 늘어납니다(답변 캐시가 적중해도 호출합니다).

- **기본값은 모두 목업**입니다. 키도 서버도 없이 `fake` 전달 방식과 JSON 파일 색인으로 질문 한 건이 끝까지 돕니다.
- 실제 서비스(Qdrant · PostgreSQL · Redis · Langfuse)는 **환경변수로 켭니다**. 코드의 기본값을 바꾸지 않습니다.
- 임베딩 · 생성 · `JUDGE` 는 `http`, 재순위는 `local` 전달 방식을 구현했습니다. 구현하지 않은 조합을 설정하면 "미구현 전달 방식" 오류가 납니다.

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

재순위 모델은 api 컨테이너 안에서 CPU로 직접 실행합니다(`RERANK_TRANSPORT=local`, `RERANK_MODEL_NAME=BAAI/bge-reranker-v2-m3`가 compose 기본값이고 `.env`로 바꿀 수 있습니다). GPU 실행은 지원하지 않습니다.

로컬 재순위가 지원하는 모델은 `BAAI/bge-reranker-v2-m3` 하나입니다(후보당 관련도 점수 하나를 내며 첫 logit 을 씁니다). 후보당 점수를 둘 이상 내는 모델(무관/관련 두 점수)은 지원하지 않으며, 쓰면 순서가 틀어질 수 있습니다.

- 이미지는 `rerank-local` 의존성 그룹(`torch` · `transformers`)을 설치합니다. 모델 파일은 이미지에 넣지 않습니다.
- 호스트 HF 캐시를 `/hf-cache`에 읽기 전용으로 마운트하고 컨테이너는 `HF_HOME=/hf-cache`, `HF_HUB_OFFLINE=1`로 뜹니다. 그래서 컨테이너를 띄우기 전에 호스트에서 모델을 미리 내려받아 둬야 합니다(`uv run hf download BAAI/bge-reranker-v2-m3` 등). 캐시가 비어 있으면 재순위를 쓰는 검색 방식에서 `RerankLocalModelLoadError`가 납니다.
- 캐시 위치가 기본(`~/.cache/huggingface`)과 다르면 `.env`의 `HF_CACHE_DIR`로 지정합니다(Windows는 `C:/Users/<이름>/.cache/huggingface`처럼 슬래시 경로). 컨테이너의 `appuser`가 읽을 수 있도록 캐시 파일이 다른 사용자에게도 읽기 가능해야 합니다(보통 기본 권한이면 됩니다).
- 이미지는 PyPI의 CUDA용 `torch`를 그대로 받아 CPU로 실행하므로 크기가 수 GB 늘어납니다.

Redis 캐시(답변 캐시 · 세션 조회 캐시) 코드는 남아 있지만 **기본 꺼짐**이고 현재 사용하지 않습니다. 쓰려면 `docker compose --profile cache up -d redis`로 Redis를 띄우고, `.env`에 `CACHE_ENABLED=true` · `SESSION_CACHE_ENABLED=true`와 `REDIS_URL`(예: `redis://redis:6379/0`)을 적고 api를 다시 만듭니다(`docker compose up -d api`).

**보안 주의.** `GET /session/{session_id}`에는 인증이 없어서 `session_id`를 아는 사람은 누구나 그 세션의 질문 · 답변을 볼 수 있고, 질문 · 답변은 PostgreSQL에 원문 그대로 저장됩니다(멀티턴에서 이력을 프롬프트에 다시 넣으려면 원문이 필요합니다). 키 · 토큰 · 이메일 가리기는 로그와 Langfuse로 올라가는 텍스트에서만 합니다(세션에 저장되는 질문 · 답변은 원문 그대로). 로컬 시연 전용이며, 외부에 공개하려면 접근 제어와 저장 범위 정책이 필요합니다.

## 프론트 실행

화면(`src/kant4/demo`, React + nginx)은 백엔드와 별도 compose로 띄웁니다. 방법은 두 가지입니다.

### 방법 A. docker compose로 백엔드와 프론트 함께 (권장)

3장의 compose를 먼저 띄워 `kant4_default` 네트워크와 `api`가 있어야 합니다. 합성 문서 색인과 api 재시작까지 하는 전체 순서는 아래와 같습니다.

```powershell
docker compose up -d --build --wait
docker compose --profile tools run --rm -v "${PWD}/tests/fixtures/documents:/data/raw:ro" cli index --rebuild
docker compose restart api
docker compose -f src/kant4/demo/docker-compose.yml up -d --build
```

- 화면은 `http://localhost:3000`입니다. 왼쪽 아래에 "서버 정상"이 보이면 연결된 것입니다. 3000 포트를 쓰고 있으면 `WEB_PORT`로 바꿉니다(예: `$env:WEB_PORT = "3001"`).
- 화면 로그는 `src/kant4/demo/logs/`에 날짜별 파일로 쌓입니다(git 제외).
- **끝낼 때는 프론트를 먼저 내립니다.** 프론트가 백엔드의 `kant4_default` 네트워크에 붙어 있어서, 순서를 바꾸면 네트워크를 지우지 못합니다.

```powershell
docker compose -f src/kant4/demo/docker-compose.yml down
docker compose down
```

### 방법 B. Docker 없이: 서버를 직접 실행하고 프론트는 개발 서버로

코드를 고치면서 화면을 볼 때 편합니다. 서버는 JSON 파일 색인으로 돌고, 개발 서버(`vite`)가 `/health` · `/userquery` · `/session/`을 `127.0.0.1:8000`으로 넘깁니다. Node.js 24가 필요합니다.

```powershell
$env:DOCUMENTS_DIR = "tests/fixtures/documents"
uv run python -m kant4.app.cli index --rebuild
uv run uvicorn kant4.app.api:create_api_app --factory --port 8000
```

다른 터미널에서:

```powershell
cd src/kant4/demo
npm ci
npm run dev
```

`npm run dev`가 알려 주는 주소(보통 `http://localhost:5173`)로 접속합니다.

- 이 방식에서는 `SESSION_STORE=none`이 기본이라 `/session`이 항상 404이고, 대화 이력은 브라우저에만 남습니다.
- 답을 기다리는 화면을 보고 싶으면 `/userquery`를 늦춥니다: `$env:QUERY_DELAY_MS = 3000; npm run dev`. 목업 서버는 바로 답해서 기다리는 모습을 볼 수 없기 때문입니다.
- 서버를 (재)시작하기 전에 색인을 만들어야 `index_ready`가 `true`가 됩니다.

### 목업에서 정상적인 모습

- 답변은 항상 `[가짜 답변] 첫 번째 자료를 근거로 답합니다.`입니다. 모델이 가짜라서 그렇습니다.
- 출처는 쪽수 없이 문서명(`…md`)만 표시됩니다. FinDart 문서에는 쪽수가 없습니다.
- fake 임베딩이라 질문과 다른 회사의 문서가 출처로 나올 수 있습니다. 검색 품질은 실제 임베딩을 붙인 뒤에 의미가 있습니다.
- 합성 문서 3개를 색인하면 `documents=2 chunks=2`로 나옵니다. 두 문서의 본문이 같고 제목 줄만 달라서 같은 본문의 청크를 병합하기 때문입니다.

### 문제가 생기면

| 증상 | 원인과 해결 |
|---|---|
| 화면 왼쪽 아래에 "연결 안 됨", `/health`가 502 | 백엔드를 먼저 띄웠는지 확인합니다. 프론트는 `kant4_default` 네트워크로 `api`를 찾습니다. 방법 B에서는 `uvicorn`이 8000 포트에서 떠 있어야 합니다 |
| "서버 준비 중", `/health`의 `index_ready=false` | 색인 후 api를 재시작하지 않았을 때입니다(방법 A는 `docker compose restart api`, 방법 B는 `uvicorn` 재시작) |
| 포트가 이미 사용 중 | 프론트는 `WEB_PORT`, 백엔드는 `API_PORT`로 바꿉니다. 방법 B의 개발 서버 프록시는 8000 고정입니다 |
| 프론트를 내렸는데 `docker compose down`이 네트워크를 못 지움 | 프론트(`-f src/kant4/demo/docker-compose.yml down`)를 먼저 내립니다 |
| 질문에 `502 retrieval_failed` | Qdrant가 꺼져 있을 때입니다. `docker compose ps`로 확인합니다 |

- 자세한 내용(화면 로그 형식, API 타입 다시 만들기)은 `src/kant4/demo/README.md`에 있습니다.

## 4. 실험 방법

아래는 모두 compose를 띄운 상태에서 하는 확인입니다. 요청은 PowerShell이 아니라 **컨테이너 안에서** 보내면 한글 인코딩 문제가 없습니다.

```powershell
docker compose exec -T api python -c "import json,urllib.request as u; r=u.Request('http://localhost:8000/userquery', data=json.dumps({'question':'가나전자는 주식소각을 결정했나요?','retrieval_mode':'hybrid','session_id':'session-demo0001'}).encode(), headers={'Content-Type':'application/json'}); print(json.loads(u.urlopen(r).read()))"
```

| 보고 싶은 것 | 방법 | 기대 결과 |
|---|---|---|
| 답변 캐시 (선택, 기본 꺼짐) | Redis 프로필과 `CACHE_ENABLED=true` · `REDIS_URL`을 켠 뒤 같은 질문을 두 번 보낸다 | 두 번째 `meta.cache_hit=true`, 토큰 `null`, `request_id`는 새 값. 꺼져 있으면 항상 `false` |
| 검색 방식 비교 | `retrieval_mode`를 `naive` / `hybrid` / `hybrid_rerank`로 바꿔 보낸다 | 캐시를 켰다면 방식마다 따로 캐시된다(서로 적중하지 않음). `hybrid_rerank` 의 캐시 키에는 재순위 전달 방식(`RERANK_TRANSPORT`)과 모델 이름이 들어가므로 `fake` 와 `local` 의 답변은 서로 적중하지 않는다. 재순위 전달 방식이 키에 추가되어 기존 캐시는 적중하지 않는다. `hybrid_rerank`의 재순위는 `RERANK_TRANSPORT=fake`면 가짜(단어 겹침 점수), `local`이면 `BAAI/bge-reranker-v2-m3` 점수 |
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
| `CHUNK_TARGET_TOKENS` / `CHUNK_MAX_TOKENS` | `400` / `512` | 청크를 합칠 때 노리는 크기와 넘으면 안 되는 한도(토큰). 목표는 한도 이하이며, 실제 한도는 임베더 `EMBEDDING_MAX_INPUT_TOKENS` 를 넘지 않도록 `min` 으로 줄어든다 |
| `TOKENIZER_FILE` | 없음 | Qwen3 `tokenizer.json` 경로. 청크 한도(`CHUNK_MAX_TOKENS`) 기준 토큰 세기이고 특수 토큰은 세지 않는다. 없으면 임베더의 토큰 세기(목업은 단어 수)로 청크 크기를 잰다. 재순위 입력 길이 검사도 이 파일이 있으면 이것으로 센다. 답변 프롬프트 토큰(문맥 예산)도 이 파일로 센다. 생성 전달기가 `fake` 일 때만 없어도 되고(공백 단어 수로 근사), `http` 인데 없으면 시작할 때 오류 |
| `EMBEDDING_TOKENIZER_FILE` | 없음 | 임베딩 모델의 `tokenizer.json` 경로. 임베더 입력 한도(`EMBEDDING_MAX_INPUT_TOKENS`) 검사에는 접두 · 특수 토큰을 포함해 센다. `TOKENIZER_FILE` 이 없을 때 재순위 입력 길이 검사는 이 파일을 접두 · 특수 토큰 없이 센다. `EMBEDDING_TRANSPORT=http` 면 필수이고, 목업(`fake`)은 없으면 단어 수로 센다 |
| `EMBEDDING_QUERY_PREFIX` / `EMBEDDING_DOCUMENT_PREFIX` | `query: ` / `passage: ` | 임베딩 입력 앞에 붙는 접두(e5용 기본값). 변수 자체를 안 적으면(줄이 없으면) 기본값이 붙고, 빈 값으로 적으면 접두가 없다(OpenAI 등. `.env.example` 의 빈 줄을 그대로 쓰면 접두 없음). 임베더 한도 검사에만 포함되고 재순위 입력 길이 검사에는 들어가지 않는다 |
| `RERANK_MAX_INPUT_TOKENS` | `512` | 재순위 모델 입력(질문 + 청크 원문) 한도. 실행할 때마다 접두 · 특수 토큰 없이 센 값으로 검사한다 |
| `CONTEXT_MAX_INPUT_TOKENS` / `CONTEXT_RESERVED_OUTPUT_TOKENS` | `4096` / `512` | 입력 + 출력 합계 한도(이름은 INPUT 이지만 합계 한도)와 출력 예약. 검색 문맥에 쓸 수 있는 토큰은 `합계 − 출력 예약 − (시스템 프롬프트 + 이전 턴 + 질문 + 문맥 헤더 + 채팅 템플릿 토큰)` 이다 |
| `RETRIEVAL_MODE` / `RETRIEVAL_K` | `hybrid` / `5` | 기본 검색 방식과 가져올 청크 수 |
| `RETRIEVAL_SCORE_THRESHOLD` | 없음 | 현재 미반영: 값을 읽기만 하고 검색에는 쓰이지 않습니다 |
| `*_TRANSPORT` (`EMBEDDING` · `RERANK` · `GENERATION_BASE` · `GENERATION_TUNED` · `JUDGE`) | `fake` | 모델 호출 방식. 임베딩 · 생성(`GENERATION_BASE` · `GENERATION_TUNED`) · `JUDGE` 는 `http` 가 구현됨. 재순위는 `local` 이 구현됨(`http` 미구현). 생성 · 임베딩 · `JUDGE` 의 `local` 은 미구현 |
| `DECISION_*` · `COMPANY_DETECTION_THRESHOLD` (회사 판정, AIML API 사용 예) | `fake` | `DECISION_TRANSPORT=http`, `DECISION_BASE_URL=https://api.aimlapi.com/v1/decisions`(엔드포인트 전체 주소, https), `DECISION_MODEL_NAME`(기본 `typesafe/jev-1.14`, 버전이 고정되는 이름), `DECISION_TIMEOUT_SECONDS`, `DECISION_API_TOKEN` 은 `.env`에만 적는다. `POST` 로 `state`(질문)와 `questions`(판정 지시)를 보내 예/아니오 확률(`noul`)을 받는다. OpenRouter(`https://openrouter.ai/api/alpha/decisions`) 응답도 읽는다. TypeSafe 직접 API 는 `DECISION_BASE_URL=https://api.typesafe.ai/v1/systemone`, `DECISION_MODEL_NAME=jev-1.14.0` 을 쓴다(모델 이름이 `typesafe/` 없이 다르다). 429 · 5xx · 타임아웃 · 연결 오류는 최대 3회 시도하고 그 밖의 4xx 는 재시도하지 않는다. `COMPANY_DETECTION_THRESHOLD`(기본 `0.5`, 0~1)는 `noul` 이 이 값 이상이면 회사 있음으로 보는 기준 |
| `RERANK_*` (로컬 모델 사용 예) | `fake` | `RERANK_TRANSPORT=local`, `RERANK_MODEL_NAME=BAAI/bge-reranker-v2-m3`(HF repo id 또는 경로, 로컬 HF 캐시에 있으면 그대로 쓰고 없으면 내려받는다), `RERANK_MAX_INPUT_TOKENS`(질문 + 본문 쌍 잘림 길이, 기본 512). 첫 재순위 호출 때 모델을 한 번 불러온다. `uv sync --group rerank-local` 로 torch · transformers 를 설치해야 하며, 없으면 설치 명령이 담긴 오류가 난다. 장치는 cuda 가 있으면 cuda, 없으면 cpu |
| `GENERATION_*` · `JUDGE_*` (HF Inference Endpoint 사용 예) | `fake` | `GENERATION_BASE_TRANSPORT=http`, `GENERATION_BASE_BASE_URL=https://<이름>.endpoints.huggingface.cloud`(https, 경로 · 쿼리 없이 기본 주소만), `GENERATION_BASE_MODEL_NAME`=Endpoint 가 서빙하는 모델 이름, `GENERATION_BASE_API_TOKEN` 은 `.env`에만 적는다. `/v1/chat/completions`(vLLM, OpenAI 호환)를 부른다. `/userquery` 기본 경로는 `GENERATION_BASE_*` 를 읽고, `GENERATION_TUNED_*` 는 비교용 별도 역할이라 기본 경로에서는 읽히지 않는다. 팀 Endpoint 는 입력 + 출력 합계 한도가 4,096 토큰이다(기본 2,048, 요청하면 4,096) |
| `EMBEDDING_*` (OpenAI 사용 예) | `fake` | `EMBEDDING_TRANSPORT=http`, `EMBEDDING_BASE_URL=https://api.openai.com/v1`, `EMBEDDING_MODEL_NAME=text-embedding-3-small`, `EMBEDDING_DIMENSION=1536`, `EMBEDDING_MAX_INPUT_TOKENS=8191`, `EMBEDDING_QUERY_PREFIX` · `EMBEDDING_DOCUMENT_PREFIX`는 빈 값(접두 없음. 변수를 아예 안 적으면 e5용 기본값 `query: ` · `passage: ` 가 붙는다), `EMBEDDING_API_TOKEN`은 `.env`에만 적고 커밋하지 않는다, `EMBEDDING_TOKENIZER_FILE` 은 아래 안내를 따른다 |
| `LANGFUSE_ENABLED` 외 3개 | 꺼짐 | 켜면 요청마다 trace를 기록하고, 실패해도 응답은 그대로 나감 |

## 알려진 한계

- **재색인 후 api 재시작.** 재색인은 새 컬렉션에 청크와 manifest를 모두 쓴 뒤 마지막에 별칭을 한 번만 바꾸는 방식이라(JSON 저장소는 파일 교체, 메모리 저장소는 대입) 어느 단계에서 실패해도 기존 색인(청크와 manifest)이 그대로 남습니다. 하지만 떠 있는 api는 다른 프로세스의 재색인을 알지 못합니다(벡터 검색은 바로 새 색인을 보지만, 키워드 검색 캐시와 매니페스트는 api 시작 때 읽은 값이라 둘이 어긋날 수 있습니다). 재색인이 끝나면 `docker compose restart api`를 합니다.
- **임베딩 모델 · 차원을 바꾸면 재색인.** `EMBEDDING_MODEL_NAME` · `EMBEDDING_DIMENSION` · 접두를 바꾸면 기존 색인과 벡터 공간이 달라지므로 다시 색인합니다.
- **`EMBEDDING_TOKENIZER_FILE` 준비.** 임베딩 모델에 맞는 HF 형식 `tokenizer.json` 이 필요합니다. 후보로 Hugging Face 의 `Xenova/text-embedding-ada-002`(OpenAI ada-002 토크나이저의 `tokenizer.json`)가 있지만, 이 저장소 설명에 `text-embedding-3-small` 과 같은 토크나이저라는 언급은 없으므로 OpenAI 문서에서 사용하는 인코딩이 같은지 확인한 뒤 씁니다. 파일은 `data/raw/` 처럼 git 에서 제외되는 경로에 둡니다.
- **Docker 경로.** `api` 와 `cli` 는 `./data` 를 `/data` 로 읽기 전용 마운트하므로, 컨테이너에서는 `.env` 의 `EMBEDDING_TOKENIZER_FILE` · `TOKENIZER_FILE` 에 컨테이너 안 경로(`/data/...`)를 적습니다.
- **임베더 토큰 세기.** 임베더 입력 한도(`EMBEDDING_MAX_INPUT_TOKENS`)는 `EMBEDDING_TOKENIZER_FILE` 의 토크나이저로 셉니다. 파일이 있으면 임베더 id 에 파일 이름과 내용 해시(`|tok=<이름>@<해시 12자리>`)가 붙으므로 토크나이저 내용을 바꾸면 재색인합니다. 토크나이저의 truncation · padding 설정은 끄고, 토크나이저가 문장 앞뒤에 붙이는 특수 토큰(예: 시작 · 끝 토큰)은 포함해서 셉니다(접두와 본문은 한 문자열로 인코딩). 그래서 이 방식으로 바꾸기 전에 만든 색인은 한도 경계의 청크 길이가 달라질 수 있으니 재색인을 권합니다(임베더 id 는 그대로라 자동으로 구분되지 않습니다). 청크 분할용 `TOKENIZER_FILE` 은 특수 토큰을 세지 않습니다. 파일이 없는 목업은 단어 수 근사입니다.
- **청크 크기 기준.** `TOKENIZER_FILE` 이 있으면 청크는 두 기준을 모두 만족하도록 잘립니다. Qwen3 토큰이 `CHUNK_MAX_TOKENS` 이하이고, 임베더 토큰(문서 접두 · 특수 토큰 포함)이 `EMBEDDING_MAX_INPUT_TOKENS` 이하입니다. 하나라도 넘으면 더 잘게 나누고, 더 나눌 수 없는 문서는 그 문서만 실패 목록(`manifest.failures`, 단계 `chunk`)에 어느 기준을 넘었는지와 함께 남기고 색인에서 뺀 채 나머지 문서로 색인을 계속 만듭니다. 색인할 청크가 하나도 없을 때만 색인을 멈추고 기존 색인은 그대로 둡니다. 색인 CLI 는 끝에 `failures=<개수>` 와 문서별 `! 실패 <doc_id> [<단계>] <사유>` 줄을 출력하므로 재색인 뒤 이 줄을 읽어 빠진 문서를 확인합니다. `TOKENIZER_FILE` 이 없으면 임베더 토큰 하나로 재며 한도는 `min(CHUNK_MAX_TOKENS, EMBEDDING_MAX_INPUT_TOKENS)` 입니다. manifest 에는 실제로 쓴 청크 한도와 토크나이저 이름(`<이름>@<해시>`)이 남습니다. 크기 설정을 바꾸면 재색인합니다.
- **재순위 입력 길이.** 재순위는 실행할 때마다 (질문 토큰 + 후보 청크 토큰)이 `RERANK_MAX_INPUT_TOKENS` 이하인지 검사하고, 넘는 후보가 있으면 모델을 부르지 않고 몇 번째 후보가 얼마나 넘었는지 알리며 `hybrid_rerank` 질문만 실패합니다(후보를 빼거나 자르지 않습니다). `naive` · `hybrid` 검색은 이 한도와 무관합니다. 재순위 모델에는 접두와 특수 토큰 없이 질문과 청크 원문만 들어가므로, 토큰도 그렇게 셉니다. `TOKENIZER_FILE` 이 있으면 그 토크나이저로, 없으면 `EMBEDDING_TOKENIZER_FILE` 토크나이저를 접두 · 특수 토큰 없이 쓰고, 둘 다 없는 목업은 단어 수로 셉니다. 질문은 `EMBEDDING_QUERY_PREFIX` 없이 원문만 셉니다.
- **생성 Endpoint 콜드 스타트.** 유휴 Inference Endpoint 는 첫 요청에서 최대 약 5분 동안 503 을 냅니다. 전달기는 총 3회(1초 · 2초 대기, `Retry-After` 존중)만 시도하고 그래도 503 이면 오류로 끝냅니다. 시연 전에 한 번 호출해 Endpoint 를 깨워 둡니다.
- **생성 토큰 한도.** 팀 Endpoint 는 입력 + 출력 합계 한도가 4,096 토큰(기본 2,048, 요청하면 4,096)이고, 넘으면 400 · 413 · 422 로 거부됩니다. 문맥 토큰 예산의 기본값(`CONTEXT_MAX_INPUT_TOKENS=4096`, `CONTEXT_RESERVED_OUTPUT_TOKENS=512`)이 이 한도에 맞춰져 있습니다.
- **`RETRIEVAL_SCORE_THRESHOLD` 미반영.** 검색 방식마다 점수 척도가 달라 방식별로 정해야 합니다. 실제 임베딩 · 골든 데이터셋이 생긴 뒤에 정합니다.
- **문맥 토큰 예산은 `TOKENIZER_FILE` 이 있을 때만 정확합니다.** 청크를 하나 더할 때마다 모델에 보낼 메시지 전체(시스템 · 되묻기 뒤의 이전 턴 · 질문 · 문맥)를 Qwen3 채팅 템플릿(`enable_thinking=false` 형태)으로 렌더링한 토큰 수를 `CONTEXT_MAX_INPUT_TOKENS − CONTEXT_RESERVED_OUTPUT_TOKENS` 와 견주어 담습니다. `fake` 전달기에서 `TOKENIZER_FILE` 이 없으면 공백 단어 수로 근사합니다. 질문과 프롬프트만으로 한도를 넘으면 `invalid_input` 오류로 답합니다.
- **인증 없음.** `/userquery` · `/session/{session_id}`에 인증이 없고 세션 질문 · 답변은 원문으로 저장됩니다(3장 보안 주의).

## 폴더 구조

```
src/kant4/
  app/            api(FastAPI) · cli(index · ask)
  demo/           React 프론트엔드(Node 프로젝트, 자체 compose)
  rag/            indexing · retrieval · context · prompting · answering · session · cache · assembly.py
  model_client/   embedding · rerank · generation · judge · transports(fake · http · local 재순위)
  observability/  Langfuse 기록기 · no-op
  shared_model/   폴더끼리 주고받는 타입 · Protocol · 예외 (계약)
  util/           설정 · 로깅 · 비밀값 가리기 · 공용 도구
tests/            src 와 같은 구조 + test_layer_rules.py
contracts/        openapi.json · CHANGELOG.md
docker-compose.yml  Dockerfile
```

데이터 라이선스: FinDart 문서와 질문셋은 CC BY-NC 4.0입니다.
