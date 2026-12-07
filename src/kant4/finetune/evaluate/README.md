# 파인튜닝 모델 dev 평가

`lora_sft.ipynb` 로 학습을 마친 실행 폴더를 받아 dev 셋 답변을 만들고, 채점 모델(LLM)로 평가해 그 실행 폴더 안에 보고서를 남긴다.

- 노트북: `finetuning_model_evaluation.ipynb` (Colab 진입점. 로직은 이 폴더의 `*.py`)
- 채점 기준: `data/finetune/evaluate/evaluation_metrics.md` (C1~C4 = pass/fail/na, Q = 1~5점)
- 결과 위치: `<실행 폴더>/evaluation/dev/`

## 1. 평가 나누기

실행 폴더가 많으므로 사람마다 맡은 폴더만 평가한다.

- 각자 노트북 설정 셀의 `run_dirs` 에 **자기가 맡은 실행 폴더만** 적는다. 적지 않은 폴더는 건드리지 않는다.
- 같은 실행 폴더를 두 사람이 동시에 평가하지 않는다. 두 사람이 같은 `generations.jsonl` · `judgements.jsonl` 에 이어 쓰게 된다.
- 누가 어느 폴더를 맡았는지는 팀 실험표에 적는다.

## 2. 실행 전 준비

### 2.1 Colab 런타임

- GPU: A100 (Qwen3-14B 를 8bit 로 올린다. L4 는 메모리가 모자랄 수 있다)
- 채점만 다시 할 때도 GPU 런타임을 쓴다. 4번 셀의 `import unsloth` 가 GPU 없이는 실패한다.

### 2.2 Colab Secrets (왼쪽 열쇠 아이콘)

| 이름 | 필요할 때 | 용도 |
|---|---|---|
| `OPENAI_API_KEY` | 항상 | 채점 모델 호출. 이름을 바꾸면 설정의 `judge_api_key_secret_name` 도 같이 바꾼다 |
| `HF_TOKEN` | 기반 모델이 비공개일 때만 | 모델 내려받기 |

키 값은 노트북에 적지 않는다.

### 2.3 Google Drive 접근

노트북은 `/content/drive/MyDrive/...` 경로로 파일을 읽고 쓴다.

- **내 실행 폴더**: 학습 때 쓴 경로 그대로 쓴다. 예: `/content/drive/MyDrive/TheFourthProjecct/finetune_runs/<이름>/<날짜>/<시각-데이터-프로필>`
- **다른 사람의 실행 폴더**: 주인이 그 폴더를 **편집 권한**으로 공유해야 한다(보고서를 그 폴더에 쓰기 때문). 공유받은 폴더를 Drive 에서 `바로가기 추가` → 내 드라이브에 둔 뒤, 그 바로가기 경로를 적는다.
- **dev 셋**: 팀이 공유한 dev JSONL 도 같은 방법으로 내 드라이브에서 보이게 한다.
- 경로 확인: Colab 왼쪽 파일 탐색기에서 폴더를 우클릭 → `경로 복사`.

### 2.4 평가할 실행 폴더 조건

아래를 모두 만족해야 평가한다. 아니면 5번 셀 결과의 `rejected_run_dirs` 에 이유가 나오고 그 폴더는 건너뛴다. `lora_sft.ipynb` 를 끝까지 돌린 폴더는 모두 만족한다.

- `run_manifest.json` 의 `status` 가 `completed` 이고 `training_steps` 가 `total_steps` 이상
- `dataset_manifest.json` 이 있음
- `final_adapter/` 에 어댑터 · 토크나이저 파일이 있음

### 2.5 dev 셋 형식

JSONL 한 줄이 한 문항이다.

| 필드 | 필수 | 내용 |
|---|---|---|
| `id` | 필수 | 문항 ID. 파일 안에서 겹치면 안 된다 |
| `context` | 필수 | 모델에 넣는 공시 지문 |
| `question` | 필수 | 질문 |
| `answer` 또는 `reference_answer` | 필수 | 기준 정답 |
| `doc_id` · `source` · `company` · `doc_type` · `title` · `pages` · `chunk_id` · `clarification` | 선택 | 학습 데이터와 같은 뜻. 프롬프트 머리줄과 되묻기 대화에 쓴다 |

필드 이름이 다르면 설정의 `field_mapping` 에 `{"원본 이름": "위 이름"}` 으로 적는다. 형식이 틀린 행이 하나라도 있으면 5번 셀이 행 번호를 보여 주고 멈춘다(평가 셋이 조용히 줄지 않게).

## 3. 설정 셀 (1번)

| 키 | 기본값 | 설명 |
|---|---|---|
| `REPO_BRANCH` | `""` | clone 할 브랜치. 이 평가 코드가 들어 있는 브랜치를 적는다 |
| `dev_path` | `.../data/dev.jsonl` | dev JSONL 경로 |
| `field_mapping` | `{}` | 필드 이름 바꾸기. 같으면 비운다 |
| `run_dirs` | 예시 경로 | 내가 평가할 실행 폴더 목록 |
| `judge_transport` | `"openai"` | 채점 모델 호출 방식. `openai` 또는 `http`(OpenAI 호환 자체 서버) |
| `judge_base_url` | `"https://api.openai.com"` | 채점 서버 주소. `/v1/chat/completions` 앞까지 |
| `judge_model_name` | `""` | 채점 모델 id. **반드시 채운다**. 비어 있으면 7번 셀이 멈춘다 |
| `judge_timeout_seconds` | `120.0` | 채점 요청 하나의 제한 시간 |
| `judge_max_new_tokens` | `8192` | 채점 응답 토큰 상한. 추론형 모델은 추론 토큰도 여기에 든다 |
| `judge_temperature` | `None` | `None` 이면 보내지 않는다. 온도 지정을 거절하는 추론형 모델은 `None` 으로 둔다 |
| `judge_api_key_secret_name` | `"OPENAI_API_KEY"` | 2.2 의 Secrets 이름 |
| `judge_max_concurrency` | `4` | 동시에 보내는 채점 요청 수. 속도 제한(429)이 나면 줄인다 |
| `eval_dirname` | `"evaluation/dev"` | 실행 폴더 안 결과 폴더 이름 |
| `max_eval_rows` | `None` | 앞에서부터 이 행 수만 평가. 처음 시험할 때 `5` 처럼 작게 둔다 |

생성 설정(모델 id · `max_total_tokens` 등)은 적지 않는다. 각 실행 폴더의 `run_manifest.json` 에서 읽는다.

### 채점 모델 바꾸기

- 같은 공급자의 다른 모델: `judge_model_name` 만 바꾼다.
- 다른 공급자: `judge_transport` · `judge_base_url` · `judge_api_key_secret_name` 도 바꾼다.
- 채점 프롬프트 문구: `judge_prompt_text.py` 한 파일에 있다. 고치면 같은 파일의 `JUDGE_PROMPT_VERSION` 을 올린다.
- 채점 기준: `data/finetune/evaluate/evaluation_metrics.md` 를 고친다. 실행할 때 파일에서 읽는다.

## 4. 실행 순서

| 셀 | 하는 일 | GPU |
|---|---|---|
| 1. 설정 | 3장의 값을 채운다 | - |
| 2. 설치 | `lora_sft.ipynb` 와 같은 고정 버전 + `httpx` | - |
| 3. 저장소 준비 | clone, `src` 경로 추가, Drive 연결 | - |
| 4. import | `unsloth` 먼저, 그다음 평가 모듈 | - |
| 5. 평가 준비 | dev 검사, 실행 폴더 확인, 평가 대상 표 | 안 씀 |
| 6. dev 답변 생성 | 폴더마다 `final_adapter/` 를 불러와 greedy 생성 → `generations.jsonl` | 씀 |
| 7. 출력 검사 · 채점 | 기계 검사, 채점 모델 호출 → `judgements.jsonl` | 안 씀 |
| 8. 집계 · 저장 | `summary.json` · `summary.md` · `eval_manifest.json` | 안 씀 |

- 처음: `max_eval_rows=5` 로 1~8 을 돌려 결과 폴더가 생기는지 본 뒤 `None` 으로 바꿔 다시 돌린다.
- 중간에 끊겼을 때: 같은 설정으로 다시 돌린다. 6 · 7 번은 이미 기록된 `id` 를 건너뛰고 이어 한다.
- 채점만 다시: 1~5 → 7 → 8. 7 번은 `generations.jsonl` 을 파일에서 읽는다. 채점 모델이나 프롬프트를 바꿨다면 `eval_dirname` 을 새 이름(예: `evaluation/dev-judge2`)으로 바꾼다. 같은 파일에 다른 채점 결과가 섞이면 7 번이 멈춘다.

## 5. 결과 파일 (`<실행 폴더>/evaluation/dev/`)

| 파일 | 한 줄 설명 |
|---|---|
| `summary.md` | 사람이 읽는 보고서. 지표별 합격률 · Q 평균 · 기계 검사 |
| `summary.json` | `summary.md` 와 같은 내용의 JSON. 실험끼리 비교할 때 읽는다 |
| `eval_manifest.json` | 이 평가를 어떤 입력 · 설정으로 했는지 |
| `generations.jsonl` | 문항별 모델 답변 |
| `judgements.jsonl` | 문항별 채점 결과 |

### `summary.md` · `summary.json`

- 지표 C1~C4: pass · fail · na 수와 합격률. 합격률 = pass / (pass + fail), na 는 분모에서 뺀다. 모두 na 면 `-`
- Q: 채점에 성공한 문항의 평균과 점수(1~5)별 개수
- 채점 성공 · 실패(종류별) · 미채점 문항 수
- 기계 검사: 생성 · 건너뜀 수, 출력 JSON 형식 통과 · 실패, 답변 `status` 분포, 끝 토큰에서 멈춘 수, 생성 토큰 평균 · 최대

### `eval_manifest.json`

| 필드 | 내용 |
|---|---|
| `run_dir` · `experiment_id` | 평가한 실행 폴더와 학습 실행 ID |
| `dev` | dev 경로 · sha256 · 전체 행 수 · 평가 행 수 · `max_eval_rows` · `field_mapping` |
| `generation_config` | 생성에 쓴 설정. `defaulted_keys` 는 `run_manifest.json` 에 없어 기본값을 쓴 키 |
| `judge` | 채점 모델(`model_ref`) · 호출 방식 · `prompt_version` · 토큰 상한 · 온도 |
| `metrics_document_sha256` | 채점에 쓴 지표 문서의 해시 |
| `code_git_commit` | 평가 코드 커밋 |
| `created_at` | 저장 시각(UTC) |

### `generations.jsonl` (한 줄 = 한 문항)

`record_id`, 답변 원문 `answer_text`, 프롬프트 · 생성 토큰 수, `stopped_by_end_token`, 출력 JSON 검사 결과(`rag_json_valid` · `rag_json_error`), 생성하지 않았으면 `skip_reason`(입력이 길어 출력 예산이 모자람), `generated_at`.

### `judgements.jsonl` (한 줄 = 한 문항)

- `record_id`, 채점 모델 `judge_model`, `prompt_version`, 채점 입력 해시 `input_hash`, 채점 응답 원문 `raw_text`
- `judgement`: C1~C4 는 각각 `evidence`(근거) · `verdict`(pass/fail/na) · `reason`, Q 는 `evidence` · `score`
- `failure`: 채점 응답을 해석하지 못했을 때 `kind`(`empty_reply` · `json_invalid` · `schema_invalid`)와 `detail`. 이때 `judgement` 는 `null`

## 6. 멈추는 경우

| 셀 | 원인 | 할 일 |
|---|---|---|
| 5 | dev 형식 오류 · `id` 누락이나 중복 | 메시지의 행 번호를 dev 담당자에게 알린다 |
| 5 | 평가할 수 있는 실행 폴더가 하나도 없음 | `rejected_run_dirs` 의 이유를 보고 경로 · 권한을 확인한다 |
| 7 | `judge_model_name` 이 비어 있음 | 설정 셀을 채운다 |
| 7 | 채점 서버 호출이 재시도 뒤에도 실패(키 · 주소 · 속도 제한 · 빈 응답) | 원인을 고치고 7 번을 다시 실행한다. 이미 쓴 줄은 남는다 |
| 7 | 같은 결과 폴더에 다른 채점 모델 · 프롬프트 결과가 있음 | `eval_dirname` 을 바꾼다 |

## 7. 코드 지도

| 파일 | 역할 |
|---|---|
| `eval_settings.py` | 설정 셀 값 검사, 채점 설정 만들기 |
| `dev_input.py` | dev 읽기 · 검사 · sha256 |
| `experiment_loader.py` | 실행 폴더 확인, `run_manifest.json` 으로 생성 설정 만들기 |
| `eval_preparation.py` | 5 번 셀: dev 와 평가 대상 묶기 |
| `generation_runner.py` | 6 번 셀: 어댑터 로드 · 생성 · 이어 쓰기 |
| `output_checks.py` | 기계 검사, 채점에 넘길 답변 고르기 |
| `judge_settings.py` | 채점 모델 연결 |
| `judge_prompt_text.py` | 채점 프롬프트 문구 전부 |
| `judge_prompt.py` | 채점 입력 조립 |
| `judging.py` | 채점 한 건 호출 · 응답 해석 |
| `judging_runner.py` | 7 번 셀: 동시 채점 · 이어 쓰기 |
| `summary.py` | 집계와 `summary.md` 문장 |
| `eval_manifest.py` · `code_version.py` | `eval_manifest.json` 필드, 코드 커밋 읽기 |
| `eval_storage.py` · `result_saving.py` | 결과 폴더 경로 · JSONL 이어 쓰기 · 파일 저장 |
