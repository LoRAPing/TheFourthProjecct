---
name: project-structure
description: 이 저장소의 폴더 구조, 폴더별 규칙, import 의존 방향, 데이터 분할 규칙. 코드나 파일을 어디에 놓을지 정할 때, 새 폴더·모듈을 만들 때, 데이터를 학습·개발·최종평가로 나눌 때 사용한다.
---

# 프로젝트 구조

코드를 쓰기 전에 이 문서로 **어디에 무엇을 놓는지**를 확인한다. 아래 구조는 폴더 단위까지만 정한다. 각 폴더 안의 파일 이름과 실행 방법은 담당 실무자가 정하고, 정해지면 이 문서를 먼저 고치고 코드를 옮긴다.

파이썬 코드는 모두 루트 패키지 하나(`src/<pkg>/`) 아래에 둔다. 이 저장소의 `<pkg>` 는 `kant4` 다. 이 문서에서 `<pkg>/rag` 처럼 적은 경로는 `src/kant4/rag` 이고, import 로는 `kant4.rag` 다.

## 1. 폴더 구조

```
TheFourthProjecct/
├── CLAUDE.md               세션마다 읽는 지침
├── README.md               저장소 소개 (최종 산출물의 중심)
├── pyproject.toml          의존성 · ruff · pyright · mypy · pytest 설정
├── .env.example            환경변수 이름 목록 (값은 비운다)
├── docker-compose.yml      백엔드(api · cli)와 인프라(qdrant · redis · postgres) 구동
├── Dockerfile  .dockerignore
├── contracts/              openapi.json · 응답 예시 JSON · CHANGELOG.md
├── scripts/                openapi 내보내기 같은 도구 스크립트
├── data/                   원문 · 학습 데이터 · 평가 데이터
│   ├── raw/                받은 원문 그대로 (git 제외)
│   └── finetune/           학습 · 개발 · 최종평가로 나눈 데이터
├── artifacts/finetune/     코드가 만든 리포트 · 학습 결과물 · 제출 기록
├── src/
│   └── <pkg>/              루트 패키지 하나. 아래 폴더가 모두 그 하위 패키지
│       ├── app/            서비스 입구
│       │   ├── api/        FastAPI 라우터 · 요청/응답 스키마 · 오류 상태표
│       │   └── cli/        터미널 명령. api 와 같은 층에서 rag 를 부른다
│       ├── demo/           React 프론트엔드 프로젝트(Node). Docker 이미지로 구동
│       ├── rag/            색인 · 검색 · 문맥 · 프롬프트 · 답변 · 세션 · 캐시
│       │   ├── assembly.py     model_client 구현을 고르고 서비스를 조립하는 유일한 곳
│       │   ├── indexing/       문서 → 청크 → 색인 (저장소: 메모리 · JSON 파일 · Qdrant)
│       │   ├── retrieval/      검색 세 방식과 재순위 단계
│       │   ├── context/        청크 순서 · 토큰 예산 · 잘림 기록
│       │   ├── prompting/      프롬프트 문자열
│       │   ├── answering/      질문에서 응답까지의 흐름 · 검증 · 출처 매핑
│       │   ├── session/        세션 이력(PostgreSQL 원본) · 세션 조회 캐시(Redis)
│       │   └── cache/          답변 캐시(Redis)
│       ├── model_client/   모델 서버 호출
│       │   ├── embedding/  rerank/  generation/  judge/    역할별 클라이언트
│       │   ├── token_counting/  모델 토크나이저로 토큰 세기(tokenizers)
│       │   └── transports/ 전달 방식(http · local · fake, httpx)
│       ├── observability/  Langfuse 연결 · trace 기록
│       ├── shared_model/   폴더끼리 주고받는 공용 타입 · Protocol · 예외
│       │   ├── types/      base · index · retrieval · model · query · session · context
│       │   └── interfaces.py  errors.py  version.py
│       ├── util/           설정 로딩 · 로깅 · 비밀값 가리기
│       └── finetune/       데이터 만들기 · 학습 · 평가 · 제출 코드와 Colab 노트북
│           └── data/  train/  evaluate/  submit/  configs/
├── tests/                  pytest. src/<pkg> 와 같은 폴더 구조 + test_layer_rules.py (4장)
│   └── fixtures/           작은 합성 문서 같은 테스트 입력 (실데이터를 복사하지 않는다)
├── .index/                 로컬 색인 파일 (git 제외)
└── _workspace/             작업별 계획 · 리포트 (git 제외)
```

## 2. 폴더별 규칙

아래 경로의 `<pkg>/` 는 `src/kant4/` 를 줄여 쓴 것이다.

- **`<pkg>/app/`** — 서비스 입구(`api` · `cli`). 검색이나 모델 호출 로직을 직접 쓰지 않고 `rag` 를 부른다. `api` 와 `cli` 가 함께 쓰는 모듈(요청 컨텍스트 만들기, 서비스 조립 읽기)은 `app/` 바로 아래에 둔다. `fastapi` 는 `app/api` 안에서만 import 하므로, 공용 모듈은 `app/api` 를 import 하지 않는다. 질문 한 건에 루트 trace 하나를 `observability` 로 연다. `HTTPException` 은 `app/api` 에서만 만든다. 질문 경로는 `POST /userquery` 다.
- **`<pkg>/demo/`** — 프론트엔드 프로젝트(React + nginx + 화면 로그 서버). 파이썬 패키지가 아니라 Node 프로젝트이고 이 폴더가 Docker 빌드 컨텍스트다. `app/api` 를 HTTP 로만 부르고, 계약은 `contracts/openapi.json` 에서 생성한 타입으로만 읽는다.
- **`<pkg>/rag/`** — 색인 · 검색 · 문맥 · 프롬프트 · 답변. 모델 호출은 `model_client` 를 거친다. `model_client` 구현을 고르는 일은 `assembly.py` 한 곳에서만 한다. 프롬프트 문자열은 `prompting/` 안에만 둔다. 칸 사이 방향은 `answering → retrieval · context · prompting · session · cache`(`session` · `cache` 는 저장소 Protocol 만), `retrieval → indexing`(저장소 Protocol 만) 이고 반대 방향은 하지 않는다. `indexing` · `session` · `cache` 는 다른 칸을 import 하지 않는다. `assembly.py` 는 모두를 import 할 수 있다. 외부 서비스 클라이언트는 한 칸에서만 import 한다(`qdrant_client` 는 `indexing`, `psycopg` 는 `session`, `redis` 는 `session` · `cache`). `session` 은 PostgreSQL 에 세션 이력 원본을 쓰고 Redis 를 조회 캐시로 쓰며, `cache` 는 Redis 에 답변을 TTL 과 함께 저장한다. 세션 · 캐시 저장소 Protocol 은 `rag` 안에 두고, `app` 이 읽는 세션 조회 계약처럼 둘 이상의 폴더가 주고받는 것만 `shared_model` 에 올린다.
- **`<pkg>/model_client/`** — 모델 서버 호출은 여기서만 한다. 역할(`embedding` · `rerank` · `generation` · `judge`)은 무엇을 부르는지, `transports/` 는 어떻게 닿는지(`http` · `local` · `fake`)를 맡는다. 모델은 코드가 아니라 설정으로 고른다(`base` · `tuned` 등). 프롬프트 문자열과 채점 기준은 갖지 않는다.
- **`<pkg>/observability/`** — Langfuse 를 다루는 유일한 곳. 다른 폴더는 이 모듈의 함수만 부르고 Langfuse SDK 를 직접 import 하지 않는다. 키가 없거나 `fake` 모드면 아무것도 기록하지 않는 구현을 쓴다.
- **`<pkg>/shared_model/`** — `rag` · 데이터 전처리 · `finetune` 이 함께 쓰는 공용 타입 · Protocol · 예외만 둔다. 로직 · 파일 I/O · 외부 호출은 넣지 않는다. 한 폴더 안에서만 쓰는 타입은 그 폴더에 둔다. 새 타입을 만들기 전에 `types/` 와 해당 폴더의 기존 타입을 먼저 확인해 같은 뜻의 타입이 있으면 재사용하고, 이름이나 필드가 기존 타입과 헷갈리는 타입을 따로 만들지 않는다. 타입 파일은 길이가 아니라 도메인으로 나눈다(`types/`). 계약이 바뀌면 `version.py` 의 `CONTRACT_VERSION` 을 올리고, 영향받는 담당자(`finetune` 포함)의 승인을 받는다.
- **`<pkg>/util/`** — 도메인과 무관한 도구(설정 로딩 · 로깅 · 비밀값 가리기). 환경변수를 읽는 곳은 여기뿐이다. 설정 타입(`Settings` 와 하위 설정)은 `util` 에 둘 수 있고, 그 밖의 데이터 타입은 `shared_model` 에 둔다.
- **`<pkg>/finetune/`** — 데이터 만들기 · 학습 · 평가 · 제출 코드. 노트북은 Colab 진입점으로만 쓰고 로직은 이 폴더의 모듈에 둔다. 담당자가 따로 관리한다.
- **`contracts/`** — `app/api` 가 내보낸 `openapi.json`(프론트가 읽는 HTTP 계약), 응답 예시 JSON, 계약 변경 기록(`CHANGELOG.md`). 계약을 바꾸면 `CONTRACT_VERSION` 과 `CHANGELOG.md` 를 같은 커밋에서 고친다.
- **`docker-compose.yml` · `Dockerfile`** — 백엔드(`api` · `cli`)와 인프라(`qdrant` · `redis` · `postgres`)를 구동한다. `cli` 는 `tools` 프로필로만 실행한다. 컨테이너 안에서는 compose 가 서비스 이름 주소(`QDRANT_URL` · `REDIS_URL` · `DATABASE_URL`)를 환경변수로 덮어쓰고, 이미지 태그는 고정한다. 코드의 기본값은 목업(메모리 · JSON 색인, 세션 없음, 캐시 꺼짐)이고 compose 의 환경변수가 실제 서비스로 바꾼다. 계정 · 비밀번호는 `.env` 에만 두고 `.env.example` 에는 이름만 적는다.
- **`data/`** — `data/raw/` 의 원문과 `data/finetune/` 의 큰 데이터 파일(jsonl · zip)은 커밋하지 않는다. 예외로 평가 노트북이 읽는 dev 셋 `data/finetune/evaluate/dataset/dev.jsonl` 은 커밋한다. 어떤 문서가 어느 분할(학습 · 개발 · 최종평가)인지 적은 분할 목록은 커밋한다.
- **데이터 분할** — 분할은 문서 단위로 한다. 같은 문서에서 나온 문항은 한 분할에만 둔다. 최종평가 문항은 학습 전에 확정하고, 학습 코드는 최종평가 데이터를 읽지 않는다.
- **`artifacts/finetune/`** — 작은 리포트(`*.json`, `*.md`, `*.txt`)는 커밋한다. 어댑터 · 체크포인트 · `*.zip` 은 커밋하지 않고 HF Hub 나 Google Drive 에 둔다.

## 3. 의존 방향

```
demo  ──HTTP──▶  app/api
app/api · app/cli  →  rag · observability
rag  →  model_client · observability
model_client  →  observability
finetune  →  rag · model_client · observability
모든 폴더  →  shared_model · util        (demo 제외)
```

- 모든 경로는 `src/<pkg>/` 기준이다. 화살표 반대 방향 import 는 하지 않는다.
- `shared_model` 과 `util` 은 다른 `<pkg>` 폴더를 import 하지 않는다(서로도 import 하지 않는다).
- `observability` 는 `shared_model` · `util` 만 import 한다.
- `app` · `rag` · `model_client` 는 `finetune` 을 import 하지 않는다.
- `app` 은 `model_client` 를 import 하지 않는다. 그래서 평가 러너는 `app/cli` 가 아니라 `finetune` 에 둔다.
- `model_client` 는 `rag` · `app` 을 import 하지 않는다.

## 4. 규칙 검사 (`tests/test_layer_rules.py`)

3장의 의존 방향은 문서가 아니라 테스트로 지킨다. 코드 첫 줄을 쓰기 전에 이 테스트를 먼저 넣는다. 규칙을 바꾸면 이 문서와 테스트의 허용 표를 같은 커밋에서 고친다.

- `src/<pkg>/` 아래 모든 `.py` 의 import 대상을 모아 3장의 허용 방향과 비교하고, 어긴 곳을 `파일:줄  출발 → 대상` 으로 모두 보여 준 뒤 실패한다.
- `rag` 안쪽 칸 사이 방향(2장)도 같은 방식으로 검사한다.
- 외부 패키지: `langfuse` 는 `observability` 에서만, `fastapi` 는 `app/api` 에서만, `qdrant_client` 는 `rag/indexing` 에서만, `psycopg` · `psycopg_pool` 은 `rag/session` 에서만, `redis` 는 `rag/session` · `rag/cache` 에서만, `tokenizers` 는 `model_client/token_counting` 에서만, `httpx` 는 `model_client/transports` 에서만, `ragas` · `openai` 는 `finetune/evaluate` 에서만 import 한다.
