# TheFourthProjecct

KANT 4번째 팀프로젝트. Qwen3-14B를 SFT(LoRA/QLoRA)로 학습하고, 학습한 모델을 FastAPI + LangChain RAG 서비스로 시연한다. 4인 팀, 시연·발표는 12/11.

## 스킬

- `project-structure`: 폴더 구조 · 폴더별 규칙 · 의존 방향 · 데이터 분할 규칙
- `coding-guide`: 코드 작성 규칙([필수]/[권장])과 리뷰 체크리스트

## 에이전트

- `code-writer`: 요청받은 코드를 가이드대로 작성한다.
- `code-reviewer`: 작성된 코드를 가이드 기준으로 평가하고, 어긴 곳을 직접 고친다.
- 두 에이전트는 시작할 때 위 두 스킬 전문을 받는다(frontmatter `skills`). 다른 세션 · 에이전트는 필요할 때만 스킬을 쓴다.
- 코드 작업은 code-writer → code-reviewer 로 맡긴다.

## 일하는 법

- 코드 작업물에 주석을 요청하지 않는 한 달지 않는다.
- 요청받은 것만 한다. 다음 단계 제안이나 선택지를 붙이지 않는다.
- 질문에는 짧게 답한다.
- 커밋은 바꾼 파일만 경로를 지정해서 한다. 푸시는 요청받을 때만.
- 작업 기록(계획 · 리포트)은 `_workspace/YYYYMMDD-작업명/` 에 남긴다. git 에 올라가지 않는다.
- 비밀 값(`.env`, API 키, HF 토큰)은 읽거나 출력하지 않는다.

## 검사 명령

파이썬 코드는 ruff · pyright · mypy · pytest 로 검사하고, 설정은 루트 `pyproject.toml` 한 곳에 둔다. 줄 길이는 ruff 설정을 따른다.

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pyright
uv run mypy src tests
uv run pytest -q tests/<바뀐 폴더>
```

`demo/` 는 Node 프로젝트라 이 검사 대상이 아니고 `npm run lint` · `typecheck` · `build` 를 쓴다.

`finetune` 테스트 중 torch · transformers · trl 이 필요한 것은 `uv sync --group dev --group finetune-cpu` 뒤에 돈다. 이 그룹이 없으면 해당 테스트 파일은 수집에서 빠진다.
