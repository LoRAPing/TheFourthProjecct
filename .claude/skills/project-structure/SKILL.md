---
name: project-structure
description: 이 저장소의 폴더 구조, 폴더별 규칙, import 의존 방향, 데이터 분할 규칙. 코드나 파일을 어디에 놓을지 정할 때, 새 폴더·모듈을 만들 때, 데이터를 학습·개발·최종평가로 나눌 때 사용한다.
---

# 프로젝트 구조

코드를 쓰기 전에 이 문서로 **어디에 무엇을 놓는지**를 확인한다. 아래 구조는 **초안**이며 폴더 단위까지만 정한다. 각 폴더 안의 모듈 구조, 파일 이름, 실행 방법은 담당 실무자가 정하고, 정해지면 이 문서를 먼저 고치고 코드를 옮긴다.

파이썬 코드는 모두 루트 패키지 하나(`src/<pkg>/`) 아래에 둔다. `<pkg>` 는 팀이 정하는 패키지 이름이다. 이 문서에서 `src/<pkg>/rag` 처럼 적은 경로는 import 로 `<pkg>.rag` 다.

## 1. 폴더 구조 (초안)

```
TheFourthProjecct/
├── CLAUDE.md               세션마다 읽는 지침
├── README.md               저장소 소개 (최종 산출물의 중심)
├── data/                   원문 · 학습 데이터 · 평가 데이터
│   ├── raw/                받은 원문 그대로 (git 제외)
│   └── finetune/           학습 · 개발 · 최종평가로 나눈 데이터
├── artifacts/finetune/     코드가 만든 리포트 · 학습 결과물 · 제출 기록
├── src/
│   └── <pkg>/              루트 패키지 하나. 아래 폴더가 모두 그 하위 패키지
│       ├── app/            서비스 입구
│       │   ├── api/        FastAPI 라우터 · 요청/응답 스키마
│       │   └── cli/        터미널 명령. api 와 같은 층에서 rag 를 부른다
│       ├── demo/           시연 화면 (선택). app/api 를 HTTP 로만 부른다
│       ├── rag/            검색 · 프롬프트 조립
│       ├── model_client/   모델 서버 호출
│       ├── observability/  Langfuse 연결 · trace 기록
│       ├── shared_model/   폴더끼리 주고받는 데이터 타입
│       ├── util/           설정 로딩 · 로깅 등 도메인과 무관한 도구
│       └── finetune/       데이터 만들기 · 학습 · 평가 · 제출 코드와 Colab 노트북
├── tests/                  pytest. src/<pkg> 와 같은 폴더 구조 + test_layer_rules.py (4장)
└── _workspace/             작업별 계획 · 리포트 (git 제외)
```

## 2. 폴더별 규칙

아래 경로의 `<pkg>/` 는 `src/<pkg>/` 를 줄여 쓴 것이다.

- **`<pkg>/app/`** — 서비스 입구(`api` · `cli`). 검색이나 모델 호출 로직을 직접 쓰지 않고 `rag` 를 부른다. 질문 한 건에 루트 trace 하나를 `observability` 로 연다.
- **`<pkg>/demo/`** — 시연 화면. `app/api` 를 HTTP 로만 부르고 import 하지 않는다. import 하는 것은 `util` 설정(API 주소 등)뿐이다.
- **`<pkg>/rag/`** — 검색 · 프롬프트 조립. 모델 호출은 `model_client` 를 거친다.
- **`<pkg>/model_client/`** — 모델 서버 호출은 여기서만 한다. 모델은 코드가 아니라 설정으로 고른다(`base` · `tuned` 등).
- **`<pkg>/observability/`** — Langfuse 를 다루는 유일한 곳. 다른 폴더는 이 모듈의 함수만 부르고 Langfuse SDK 를 직접 import 하지 않는다.
- **`<pkg>/shared_model/`** — 여러 폴더가 주고받는 데이터 타입만 둔다. 로직 · 파일 I/O · 외부 호출은 넣지 않는다. 한 폴더 안에서만 쓰는 타입은 그 폴더에 둔다.
- **`<pkg>/util/`** — 도메인과 무관한 도구(설정 로딩 · 로깅). 데이터 타입은 넣지 않는다(`shared_model` 로).
- **`<pkg>/finetune/`** — 데이터 만들기 · 학습 · 평가 · 제출 코드. 노트북은 Colab 진입점으로만 쓰고 로직은 이 폴더의 모듈에 둔다.
- **`data/`** — `data/raw/` 의 원문과 `data/finetune/` 의 큰 데이터 파일(jsonl · zip)은 커밋하지 않는다. 어떤 문서가 어느 분할(학습 · 개발 · 최종평가)인지 적은 분할 목록은 커밋한다.
- **데이터 분할** — 분할은 문서 단위로 한다. 같은 문서에서 나온 문항은 한 분할에만 둔다. 최종평가 문항은 학습 전에 확정하고, 학습 코드는 최종평가 데이터를 읽지 않는다.
- **`artifacts/finetune/`** — 작은 리포트(`*.json`, `*.md`, `*.txt`)는 커밋한다. 어댑터 · 체크포인트 · `*.zip` 은 커밋하지 않고 HF Hub 나 Google Drive 에 둔다.

## 3. 의존 방향

```
demo  ──HTTP──▶  app/api
app/api · app/cli  →  rag  →  model_client
app · rag · model_client · finetune  →  observability
finetune  →  rag · model_client
모든 폴더  →  shared_model · util        (demo 는 util 만)
```

- 모든 경로는 `src/<pkg>/` 기준이다. 화살표 반대 방향 import 는 하지 않는다.
- `shared_model` 과 `util` 은 다른 `<pkg>` 폴더를 import 하지 않는다(서로도 import 하지 않는다).
- `observability` 는 `shared_model` · `util` 만 import 한다.
- `app` · `rag` · `model_client` 는 `finetune` 을 import 하지 않는다.
- `app` 은 `model_client` 를 import 하지 않는다.
- `model_client` 는 `rag` · `app` 을 import 하지 않는다.

## 4. 규칙 검사 (`tests/test_layer_rules.py`)

3장의 의존 방향은 문서가 아니라 테스트로 지킨다. 코드 첫 줄을 쓰기 전에 이 테스트를 먼저 넣는다. 규칙을 바꾸면 이 문서와 테스트의 허용 표를 같은 커밋에서 고친다.

- `src/<pkg>/` 아래 모든 `.py` 의 import 대상을 모아 3장의 허용 방향과 비교하고, 어긴 곳을 `파일:줄  출발 → 대상` 으로 모두 보여 준 뒤 실패한다.
- 외부 패키지: `langfuse` 는 `observability` 에서만, `fastapi` 는 `app/api` 에서만 import 한다.
