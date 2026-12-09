# 파인튜닝 모델 dev 평가

각자 학습 노트북(`lora_sft.ipynb` 4bit NF4 QLoRA 기본 · `lora_sft_8bit.ipynb` 8bit)으로 학습해 **자기 Google Drive** 에 저장한 실행 폴더를, 같은 Drive 에서 평가한다. 그 폴더의 `run_manifest.json` 기록을 보고 학습 때와 같은 양자화(4bit · 8bit)로 기반 모델을 올려 `final_adapter/` 로 dev 셋 답변을 만들고 채점 모델(LLM)로 평가해 그 실행 폴더 안에 보고서를 남긴다.

- 노트북: `finetuning_model_evaluation.ipynb` (Colab 진입점. 로직은 이 폴더의 `*.py`)
- 채점 기준: `data/finetune/evaluate/evaluation_metrics.md` (C1~C4 = pass/fail/na, Q = 1~5점)
- 결과 위치: `<실행 폴더>/evaluation/dev/`
- 어댑터 없이 기반 모델(Qwen3-14B)만 평가할 때: `base_model_evaluation.ipynb` (8장)

## 빠른 시작

### 처음 한 번만

1. Colab Secrets(왼쪽 열쇠 아이콘)에 `OPENAI_API_KEY` 를 등록한다.

### 평가할 때마다

1. 평가할 내 실행 폴더 경로를 확인한다. 학습 노트북(`lora_sft.ipynb` · `lora_sft_8bit.ipynb` 둘 다) 14번 결과 요약 셀의 `run_dir` 값이다. 예: `/content/drive/MyDrive/TheFourthProjecct/finetune_runs/<이름>/<날짜>/<시각>-<데이터>-nf4-b2x8-r64`(4bit) · `.../<시각>-<데이터>-b8x2-r64`(8bit)
2. Colab 에서 `파일` → `노트북 업로드` 로 `src/kant4/finetune/evaluate/finetuning_model_evaluation.ipynb` 를 연다. `런타임` → `런타임 유형 변경` 에서 GPU 를 L4 로 고른다.
3. 1번 설정 셀에서 두 가지를 채운다. 나머지는 기본값 그대로 둔다(`dev_path` 는 저장소의 dev 셋, `judge_model_name` 은 `gpt-6-luna`).
   - `REPO_BRANCH`: `"feat/finetuning-model-devaluation"` (develop 에 머지된 뒤에는 `"develop"`)
   - `run_dirs`: 1번에서 확인한 내 실행 폴더 경로들(여러 개 가능). Colab 왼쪽 파일 탐색기에서 폴더 우클릭 → `경로 복사` 로도 얻는다
4. `max_eval_rows` 를 `5` 로 두고 `런타임` → `모두 실행`. Drive 연결 창이 뜨면 학습 때와 같은 계정으로 허용한다. 5번 셀 출력의 `rejected_run_dirs` 가 비어 있는지 본다(아니면 2.4 · 6장).
5. 실행 폴더 안에 `evaluation/dev/` 가 생겼으면 `max_eval_rows` 를 `None` 으로 바꿔 다시 `모두 실행` 한다. 앞의 5행은 건너뛰고 이어서 한다(`max_eval_rows` 는 조건 기록 `eval_conditions.json` 에 들어가지 않아 바꿔도 멈추지 않는다).
6. 7번 결과의 `rerun_needed_rows` 가 0 보다 크면 7번 셀만 다시 실행한 뒤 8번을 실행한다.
   - 6 · 7 · 8번이 「다른 생성 조건」 · 「다른 채점 조건」 으로 멈추면 6장을 본다.
7. 실행 폴더의 `evaluation/dev/summary.md` 를 열어 결과를 팀 실험표에 적는다.

아래 1~7장은 각 단계의 자세한 설명이다.

## 1. 누가 무엇을 평가하나

각자 자기 실험을 자기 Drive 에서 평가한다.

- 학습한 사람이 자기 Drive 의 실행 폴더 경로를 `run_dirs` 에 적는다. 적지 않은 폴더는 건드리지 않는다.
- 결과(`evaluation/dev/`)도 그 실행 폴더 안, 즉 자기 Drive 에 생긴다.
- 같은 실행 폴더를 두 노트북에서 동시에 평가하지 않는다. 같은 `generations.jsonl` · `judgements.jsonl` 에 이어 쓰게 된다.

## 2. 실행 전 준비

### 2.1 Colab 런타임

- GPU: L4. 4bit(`nf4`) · 8bit(`int8`) 실행 폴더 모두 L4 로 평가한다. 6번 셀이 실행 폴더마다 `run_manifest.json` 의 `actual_config.quantization` 을 보고 학습 때와 같은 양자화로 Qwen3-14B 를 올린다
- 메모리: 지금 dev 의 최장 입력은 6,025 토큰이라 한 행이 최대 약 6,537 토큰(6,025 + `max_new_tokens` 512)이다. 학습 때도 4,096 을 넘는 행을 자르지 않고 통째로 올렸으므로 같은 L4 에서 생성할 수 있을 것으로 보지만, 실측한 값은 아니다
- 채점만 다시 할 때도 GPU 런타임을 쓴다. 4번 셀의 `import unsloth` 가 GPU 없이는 실패한다.

### 2.2 Colab Secrets (왼쪽 열쇠 아이콘)

| 이름 | 필요할 때 | 용도 |
|---|---|---|
| `OPENAI_API_KEY` | 항상 | 채점 모델 호출. 이름을 바꾸면 설정의 `judge_api_key_secret_name` 도 같이 바꾼다 |
| `HF_TOKEN` | 기반 모델이 비공개일 때만 | 모델 내려받기 |

키 값은 노트북에 적지 않는다.

### 2.3 Google Drive 접근

3번 셀이 노트북을 실행한 사람의 Drive 를 `/content/drive` 에 연결하고, `/content/drive/MyDrive/...` 경로로 읽고 쓴다.

- **실행 폴더**: 학습 때 쓴 경로 그대로 쓴다. 학습과 같은 Google 계정으로 Drive 를 연결해야 보인다. 예: `/content/drive/MyDrive/TheFourthProjecct/finetune_runs/<이름>/<날짜>/<시각>-<데이터>-nf4-b2x8-r64`(4bit, 8bit 는 `nf4-` 없이 `<시각>-<데이터>-b8x2-r64`)
- **dev 셋**: 저장소에 커밋된 `data/finetune/evaluate/dataset/dev.jsonl`(1,040행)을 clone 한 저장소에서 바로 읽는다. Drive 에 둘 필요가 없다.
- 경로 확인: Colab 왼쪽 파일 탐색기에서 폴더를 우클릭 → `경로 복사`.

### 2.4 평가할 실행 폴더 조건

아래를 모두 만족해야 평가한다. 아니면 5번 셀 결과의 `rejected_run_dirs` 에 이유가 나오고 그 폴더는 건너뛴다. 지금 브랜치와 같은 모델 프롬프트로 `lora_sft.ipynb` 나 `lora_sft_8bit.ipynb` 를 끝까지 돌린 폴더는 모두 만족한다.

- `run_manifest.json` 의 `status` 가 `completed` 이고 `training_steps` 가 `total_steps` 이상
- `dataset_manifest.json` 이 있음
- `dataset_manifest.json` 의 학습 프롬프트 기록 `prompt_version` · `system_instruction_sha256` · `clarification_message_sha256` 이 셋 다 있고, 지금 코드 값(학습 코드가 쓰는 `PROMPT_VERSION` · 모델 지시문 해시 · 되묻기 고정 문구 해시)과 같음. 다르거나 없으면 이유에 키마다 `학습 <값> / 지금 코드 <값>` 이 나온다. 학습과 다른 프롬프트로 생성하지 않게 하려는 조건이다. 학습 때 프롬프트가 든 브랜치를 `REPO_BRANCH` 로 쓰거나 다시 학습한다
- `final_adapter/` 에 어댑터 · 토크나이저 파일이 있음
- `run_manifest.json` 의 `actual_config.quantization` 이 `nf4`(`lora_sft.ipynb`, 4bit) 또는 `int8`(`lora_sft_8bit.ipynb`, 8bit). 다른 값이거나 없으면 학습 때와 같은 양자화로 올릴 수 없어, 모델을 올리기 전에 이유에 `기록 <값>` 과 지원하는 값을 보여 주고 뺀다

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

5번 셀은 행마다 학습과 같은 함수(`build_prompt_messages`)로 프롬프트를 조립해 본다. 학습 데이터 준비가 빼던 행도 같은 이유로 멈추고, 메시지에 행 번호 · 사유 코드 · 상세가 나온다.

- `unconfirmed_source`: `source` 가 `.md` 가 아니거나 파일 이름에 쓸 수 없는 문자가 있음. `source` 가 없으면 `company` · `doc_type` 이 비었거나 같은 문제가 있음
- `invalid_clarification`: `clarification` 이 `null` 도 `assistant` · `user_reply` 두 키 객체도 아니거나, 두 값 중 빈 값이 있거나, `assistant` 가 고정 되묻기 문구와 다름

## 3. 설정 셀 (1번)

| 키 | 기본값 | 설명 |
|---|---|---|
| `REPO_BRANCH` | `""` | clone 할 브랜치. 이 평가 코드가 들어 있는 브랜치를 적는다. 저장소가 이미 있으면 3번 셀이 그 폴더의 브랜치가 이 값과 같은지 확인한다 |
| `dev_path` | `f"{REPO_DIR}/data/finetune/evaluate/dataset/dev.jsonl"` | dev JSONL 경로. 기본값은 저장소의 팀 공용 dev 셋이라 바꾸지 않는다 |
| `field_mapping` | `{}` | 필드 이름 바꾸기. 같으면 비운다 |
| `run_dirs` | 예시 경로 | 내가 평가할 실행 폴더 목록 |
| `judge_transport` | `"openai"` | 채점 모델 호출 방식. `openai` 또는 `http`(OpenAI 호환 자체 서버) |
| `judge_base_url` | `"https://api.openai.com"` | 채점 서버 주소. `/v1/chat/completions` 앞까지 |
| `judge_model_name` | `"gpt-6-luna"` | 채점 모델 id(OpenAI Luna, 추론형). 비어 있으면 7번 셀이 멈춘다 |
| `judge_timeout_seconds` | `120.0` | 채점 요청 하나의 제한 시간 |
| `judge_max_new_tokens` | `8192` | 채점 응답 토큰 상한. 추론형 모델은 추론 토큰도 여기에 든다 |
| `judge_temperature` | `None` | `None` 이면 보내지 않는다. `gpt-6-luna` 처럼 추론을 켠 추론형 모델은 온도 지정을 거절하므로 `None` 으로 둔다 |
| `judge_api_key_secret_name` | `"OPENAI_API_KEY"` | 2.2 의 Secrets 이름 |
| `judge_max_concurrency` | `4` | 동시에 보내는 채점 요청 수. 속도 제한(429)이 나면 줄인다 |
| `eval_dirname` | `"evaluation/dev"` | 실행 폴더 안 결과 폴더 이름. dev · 어댑터 · 생성 설정을 바꿔 새로 평가할 때만 새 이름으로 바꾼다 |
| `max_eval_rows` | `None` | 앞에서부터 이 행 수만 평가. 처음 시험할 때 `5` 처럼 작게 둔다. 조건 기록에 들어가지 않아 바꿔도 이어서 한다 |

생성 설정(모델 id · `max_total_tokens` 등)은 적지 않는다. 각 실행 폴더의 `run_manifest.json` 에서 읽는다. 길이 설정도 없다. 평가는 실행 폴더의 학습 길이 정책(`dataset_manifest.json` 의 `include_over_limit_samples`)을 그대로 따른다.

- `true`(기본, 기록이 없을 때도): 학습처럼 `max_total_tokens`(4,096)는 소프트 기준이다. 긴 dev 행도 자르거나 건너뛰지 않고 모든 행이 답변 최대 길이(`max_new_tokens` 512)를 온전히 쓴다
- `false`: 학습이 4,096 을 넘는 행을 뺐으므로 평가도 4,096 을 하드 한도로 쓴다. 출력 예산이 `min_new_tokens`(64)보다 작은 행은 생성하지 않고 `skip_reason` 을 남긴다

### 채점 모델 바꾸기

- 같은 공급자의 다른 모델: `judge_model_name` 만 바꾼다.
- 다른 공급자: `judge_transport` · `judge_base_url` · `judge_api_key_secret_name` 도 바꾼다.
- 채점 프롬프트 문구: `judge_prompt_text.py` 한 파일에 있다. 고치면 같은 파일의 `JUDGE_PROMPT_VERSION` 을 올린다.
- 채점 기준: `data/finetune/evaluate/evaluation_metrics.md` 를 고친다. 실행할 때 파일에서 읽는다.
- 위 어느 것이든(채점 모델 · transport · `JUDGE_PROMPT_VERSION` · 지표 문서 · `judge_max_new_tokens` · `judge_temperature`) 바꾼 뒤 같은 결과 폴더에서 7번을 실행하면 채점 조건이 기록과 달라 멈춘다. `eval_dirname` 은 그대로 두고 `judgements.jsonl` 이름만 바꿔 다시 채점한다(4장 「채점만 다시」).

## 4. 실행 순서

| 셀 | 하는 일 | GPU |
|---|---|---|
| 1. 설정 | 3장의 값을 채운다 | - |
| 2. 설치 | 학습 노트북(`lora_sft.ipynb` · `lora_sft_8bit.ipynb`)과 같은 고정 버전 + `httpx` | - |
| 3. 저장소 준비 | clone(이미 있으면 브랜치 확인 뒤 `git pull --ff-only`), `src` 경로 추가, Drive 연결 | - |
| 4. import | `unsloth` 먼저, 그다음 평가 모듈 | - |
| 5. 평가 준비 | dev 검사, 실행 폴더 확인(양자화 기록 포함), `final_adapter/` 파일별 sha256 계산(실행 폴더마다 한 번), 평가 대상 표 | 안 씀 |
| 6. dev 답변 생성 | 폴더마다 `final_adapter/` 토크나이저만 올려 dev 전체의 최장 입력을 재고 평가 생성 길이를 정함 → 모든 폴더의 생성 조건 확인 · 기록 → 폴더마다 그 길이와 학습 때 양자화(`nf4` → 4bit, `int8` → 8bit)로 기반 모델을 올려 `final_adapter/` 를 불러와 greedy 생성 → `generations.jsonl` | 씀 |
| 7. 출력 검사 · 채점 | 기계 검사, 생성 · 채점 조건 확인 · 기록, 채점 모델 호출 → `judgements.jsonl` | 안 씀 |
| 8. 집계 · 저장 | 생성 · 채점 조건 확인, `summary.json` · `summary.md` · `eval_manifest.json` | 안 씀 |

- 처음: `max_eval_rows=5` 로 1~8 을 돌려 결과 폴더가 생기는지 본 뒤 `None` 으로 바꿔 다시 돌린다.
- 중간에 끊겼을 때: 같은 설정으로 다시 돌린다. 6 · 7 번은 이미 기록된 `id` 를 건너뛰고 이어 한다.
- 조건 확인: 6 번은 이어 쓰기 전에 생성 조건을, 7 · 8 번은 생성 · 채점 조건을 결과 폴더의 `eval_conditions.json` 과 비교한다. 같으면 이어 하고, 다르면 키마다 `기록 <값> / 지금 <값>` 을 보여 주고 멈춘다(6장). 결과 파일(`generations.jsonl` · `judgements.jsonl`)이 없거나 비어 있으면 기록이 있든 없든 지금 조건으로 새로 기록한다. `max_eval_rows` 는 조건이 아니다.
- 7 번 결과의 `rerun_needed_rows` 가 0 보다 크면: 일시적 오류로 채점하지 못한 행이 남았다. 7 번을 다시 실행한다(6장).
- 채점만 다시: 1~5 → 7 → 8. 7 번은 같은 결과 폴더의 `generations.jsonl` 을 파일에서 읽으므로 `eval_dirname` 은 바꾸지 않는다. 채점 조건을 바꿨다면 7 번이 멈추며 보관 이름(예: `judgements.archived-20261208T010203Z.jsonl`)을 알려 준다. Colab 파일 탐색기에서 `judgements.jsonl` 을 그 이름으로 바꾼 뒤 7 번을 다시 실행하면 모든 행을 새 조건으로 채점하고 `eval_conditions.json` 의 채점 조건을 바꾼다. 옛 점수는 보관 파일에 남는다.

## 5. 결과 파일 (`<실행 폴더>/evaluation/dev/`)

| 파일 | 한 줄 설명 |
|---|---|
| `summary.md` | 사람이 읽는 보고서. 지표별 합격률 · Q 평균 · 기계 검사 · 학습 기준 길이를 넘는 입력 행 수 |
| `summary.json` | `summary.md` 와 같은 내용의 JSON. 실험끼리 비교할 때 읽는다 |
| `eval_manifest.json` | 이 평가를 어떤 입력 · 설정으로 했는지 |
| `eval_conditions.json` | 결과를 만든 생성 · 채점 조건 기록. 6 · 7 · 8 번이 이어 쓰기 전에 비교한다 |
| `generations.jsonl` | 문항별 모델 답변 |
| `judgements.jsonl` | 문항별 채점 결과 |

### `summary.md` · `summary.json`

- 지표 C1~C4: pass · fail · na 수와 합격률. 합격률 = pass / (pass + fail), na 는 분모에서 뺀다. 모두 na 면 `-`
- Q: 채점에 성공한 문항의 평균과 점수(1~5)별 개수
- 채점 성공 · 실패(종류별) · 미채점 문항 수
- 기계 검사: 생성 · 건너뜀 수, 출력 JSON 형식 통과 · 실패, 답변 `status` 분포, 끝 토큰에서 멈춘 수, 생성 토큰 평균 · 최대. 건너뜀은 학습 길이 정책이 `false` 일 때만 생기고, 출력 예산(`training_max_total_tokens - 입력 길이`)이 `min_new_tokens`(64)보다 작은 행이다
- 학습 기준 길이를 넘는 입력: `generations.jsonl` 의 `prompt_length` 가 학습 기준 길이 `training_max_total_tokens` 보다 큰 행 수(`summary.json` 의 `machine_checks.prompt_over_training_length_rows`, 학습 기준 길이는 `machine_checks.training_max_total_tokens`, 정책은 `machine_checks.include_over_limit_samples`). 7 번 기계 검사 출력에도 나온다. 개수만 보여 주고 점수를 따로 나누지 않는다. 정책이 `true` 면 학습처럼 이 행들도 생성 · 채점되고, `false` 면 학습처럼 건너뛴다. `summary.md` 문구에 어느 쪽인지 나온다.

### `eval_manifest.json`

| 필드 | 내용 |
|---|---|
| `run_dir` · `experiment_id` | 평가한 실행 폴더와 학습 실행 ID |
| `dev` | dev 경로 · 전체 행 수 · 평가 행 수 · `max_eval_rows` |
| `conditions` | 8 번이 `eval_conditions.json` 과 비교해 통과한 생성 · 채점 조건. `eval_conditions.json` 과 같은 함수로 만들어 같은 값이다(아래 표). 학습 길이 정책 · 학습 기준 길이 · 평가 생성 길이 · dev 최장 입력 길이도 `conditions.generation.generation_config` 에 있다 |
| `judge_model_ref` | 채점 모델 `ModelRef` |
| `code_git_commit` | 평가 코드 커밋 |
| `created_at` | 저장 시각(UTC) |

### `eval_conditions.json`

| 필드 | 내용 |
|---|---|
| `generation.dev_file_sha256` · `generation.field_mapping` | dev 파일 해시와 필드 이름 바꾸기 |
| `generation.final_adapter_file_sha256` | `final_adapter/` 파일 이름별 sha256(5 번에서 실행 폴더마다 한 번 계산) |
| `generation.generation_config` | 생성에 쓴 설정. `quantization` 은 기반 모델을 올린 양자화(`run_manifest.json` 의 `actual_config.quantization`, `nf4` · `int8`). `include_over_limit_samples` 는 학습 길이 정책(`dataset_manifest.json`), `training_max_total_tokens` 는 학습 기준 길이(`actual_config.max_total_tokens`). `eval_length` 는 6 번이 정한 값으로 `eval_max_total_tokens`(생성 · 모델 로드에 쓴 길이. 정책이 `true` 면 `max(training_max_total_tokens, dev_longest_prompt_length + max_new_tokens)`, `false` 면 `training_max_total_tokens`)와 `dev_longest_prompt_length`(`max_eval_rows` 와 상관없이 dev 전체에서 잰 최장 입력 토큰 수)다. dev 해시 · `final_adapter/` 해시(토크나이저 포함) · 학습 길이 정책 · 생성 설정이 같으면 같은 값이라 7 · 8 번은 다시 재지 않고 결과 파일이 있을 때 기록 값을 이어 쓴다. 결과 파일이 없으면 7 · 8 번은 `null` 로 남긴다. `defaulted_keys` 는 기록에 없어 `SftRunSettings` 기본값을 쓴 키(`dataset_manifest.json` 에 `include_over_limit_samples` 가 없으면 이 키도 들어간다). `training_prompt` 는 학습 · 생성에 쓴 `prompt_version` · `system_instruction_sha256` · `clarification_message_sha256`(2.4 에서 학습 기록과 같다고 확인한 값) |
| `judging` | 채점 모델 이름 `judge_model_name` · `judge_transport` · `judge_prompt_version` · 지표 문서 `metrics_document_sha256` · `judge_max_new_tokens` · `judge_temperature`. 7 번 전에는 `null` |

6 번이 처음 쓰기 전에 `generation` 을, 7 번이 채점 전에 `judging` 을 기록한다. 결과 파일이 모두 없거나 비어 있으면 6 · 7 · 8 번이 기록 전체를 지금 값으로 바꾸고, `judgements.jsonl` 만 없거나 비어 있으면 7 · 8 번이 `judging` 을 지금 값으로 바꾼다.

### `generations.jsonl` (한 줄 = 한 문항)

`record_id`, 답변 원문 `answer_text`, 프롬프트 · 생성 토큰 수, `stopped_by_end_token`, 출력 JSON 검사 결과(`rag_json_valid` · `rag_json_error`), 생성하지 않았으면 `skip_reason`(학습 길이 정책이 `false` 이고 출력 예산이 `min_new_tokens` 보다 작음), `generated_at`. 입력 토큰 수 `prompt_length` 로 학습 기준 길이를 넘는 입력을 센다.

### `judgements.jsonl` (한 줄 = 한 문항)

- `record_id`, 채점 모델 `judge_model`, `prompt_version`, 채점 입력 해시 `input_hash`, 응답 상태 `response_status`(`completed` · `truncated` · `unusable`), 채점 응답 원문 `raw_text`
- `judgement`: C1~C4 는 각각 `evidence`(근거) · `verdict`(pass/fail/na) · `reason`, Q 는 `evidence` · `score`
- `failure`: 채점하지 못했을 때 `kind` 와 `detail`. 이때 `judgement` 는 `null`
  - `empty_reply` · `json_invalid` · `schema_invalid`: 응답은 받았지만 채점 JSON 으로 해석하지 못함
  - `reply_unusable`: 채점 서버 응답에 쓸 내용이 없음(추론형 모델이 토큰 상한을 추론에 다 써 빈 `content`, 거절로 `content: null`, `finish_reason` 이 `stop` · `length` 가 아님 등). `detail` 에 오류 이름과 메시지, `raw_text` 는 빈 문자열, `response_status` 는 `unusable`. 같은 행은 다시 보내도 같은 결과라 기록하고 넘어간다. 빈 응답이 많으면 `judge_max_new_tokens` 를 늘리고 7 번을 실행한다. 채점 조건이 달라 멈추면 안내대로 `judgements.jsonl` 이름을 바꾼 뒤 7 번을 다시 실행해 모든 행을 새 조건으로 채점한다(4장 「채점만 다시」)

## 6. 멈추는 경우

| 셀 | 원인 | 할 일 |
|---|---|---|
| 3 | `/content/TheFourthProjecct` 가 이미 있고(같은 런타임에서 학습 노트북 등이 먼저 clone) 브랜치가 `REPO_BRANCH` 와 다름 | 다른 코드로 평가하지 않도록 import 전에 멈춘다. `런타임` → `런타임 연결 해제 및 삭제` 후 처음부터 다시 실행하거나, 그 폴더를 지우고 3번부터 다시 실행한다 |
| 3 | 이미 있는 저장소에서 `git pull --ff-only` 실패(고친 파일이 있거나 원격과 갈라짐) | 메시지의 이유를 보고 `런타임 연결 해제 및 삭제` 후 다시 실행한다 |
| 5 | dev 형식 오류 · `id` 누락이나 중복 · 학습 프롬프트를 조립할 수 없는 행(2.5) | 메시지의 행 번호 · 사유 코드를 dev 담당자에게 알린다 |
| 5 | 평가할 수 있는 실행 폴더가 하나도 없음 | `rejected_run_dirs` 의 이유를 보고 경로 · 권한 · 학습 프롬프트 버전 · 양자화 기록(2.4)을 확인한다 |
| 7 | `judge_model_name` 이 비어 있음 | 설정 셀을 채운다 |
| 7 | 채점 서버가 설정 문제로 요청을 거절(`JudgeSettingsRejectedError`: 키 인증 실패 401 · 403, 잘못된 모델 이름 · 주소 · 온도 400 · 404) | 모든 행이 같이 실패하므로 그 자리에서 멈추고 남은 요청을 보내지 않는다. 키 · `judge_base_url` · `judge_model_name` · `judge_temperature` 를 고치고 7 번을 다시 실행한다. 이미 쓴 줄은 남는다 |
| 6 · 7 · 8 | 다른 생성 조건: dev 파일 · `field_mapping` · `final_adapter/` 파일 · 생성 설정(양자화 · 학습 길이 정책 · 평가 생성 길이 포함)이 `eval_conditions.json` 기록과 다름. 학습 길이 정책을 따르기 전 코드로 만든 결과 폴더는 기록에 `generation_config.max_total_tokens` 가 있고 `include_over_limit_samples` · `training_max_total_tokens` · `eval_length` 가 없어 항상 여기에 걸린다 | 메시지의 `기록 <값> / 지금 <값>` 을 본다. 새 조건으로 평가하려면 `eval_dirname` 을 새 이름으로 바꾸거나 기존 결과 폴더를 다른 이름으로 옮긴다. 이어 하려면 설정 · 파일을 기록과 같게 되돌린다 |
| 7 · 8 | 다른 채점 조건: `judgements.jsonl` 이 있는데 채점 모델 · transport · `JUDGE_PROMPT_VERSION` · 지표 문서 · `judge_max_new_tokens` · `judge_temperature` 가 기록과 다름 | 생성 결과는 그대로 두고 `judgements.jsonl` 을 메시지의 보관 이름으로 바꾼 뒤 7 번부터 다시 실행한다. 이어 채점하려면 채점 설정을 기록과 같게 되돌린다 |
| 6 · 7 · 8 | 결과 파일(`generations.jsonl` · `judgements.jsonl`)은 있는데 `eval_conditions.json` 이 없음(이전 버전 코드의 결과) | 어떤 조건의 결과인지 알 수 없다. `eval_dirname` 을 새 이름으로 바꾸거나 기존 결과 폴더를 옮긴 뒤 다시 실행한다 |

7 번이 멈추지 않고 넘어가는 경우

- 일시적 오류(속도 제한 429 · 시간 초과 · 서버 오류 5xx · 연결 실패, 재시도 뒤에도 실패): 그 행은 기록하지 않고 미채점으로 남긴다. 다른 행 채점은 계속한다. 결과의 `rerun_needed_rows` 에 남은 행 수, `rerun_error` 에 대표 오류가 나온다. 7 번을 다시 실행하면 그 행부터 채점한다. 429 가 반복되면 `judge_max_concurrency` 를 줄인다
- 응답에 쓸 내용이 없음: `failure.kind` = `reply_unusable` 로 기록하고 계속한다(5장). 다시 실행해도 기록된 행이라 다시 보내지 않는다

## 7. 코드 지도

| 파일 | 역할 |
|---|---|
| `eval_settings.py` | 설정 셀 값 검사, 채점 설정 만들기 |
| `dev_input.py` | dev 읽기 · 검사 · sha256 |
| `experiment_loader.py` | 실행 폴더 확인, `run_manifest.json` 으로 생성 설정 만들기 · 양자화와 학습 길이 정책 읽기 |
| `eval_preparation.py` | 5 번 셀: dev 와 평가 대상 묶기 |
| `eval_length.py` | dev 최장 입력 재기, 학습 길이 정책으로 평가 생성 길이 정하기 |
| `generation_runner.py` | 6 번 셀: 어댑터 토크나이저(기반 모델 평가는 승인 토크나이저)로 평가 생성 길이 정하기, 학습 때 양자화로 기반 모델 · 어댑터 로드(기반 모델 평가는 기반 모델만), 생성 · 이어 쓰기 |
| `base_target.py` | 기반 모델 평가: 설정 검사(`BASE_QUANTIZATION`), 양자화마다 평가 대상 만들기, 5 번 셀 입력 묶기 |
| `output_checks.py` | 기계 검사, 채점에 넘길 답변 고르기 |
| `judge_settings.py` | 채점 모델 연결 |
| `judge_prompt_text.py` | 채점 프롬프트 문구 전부 |
| `judge_prompt.py` | 채점 입력 조립 |
| `judging.py` | 채점 한 건 호출 · 응답 해석 |
| `judging_runner.py` | 7 번 셀: 동시 채점 · 이어 쓰기 |
| `summary.py` | 집계와 `summary.md` 문장 |
| `eval_conditions.py` | `eval_conditions.json` 조건 만들기 · 비교 · 기록 |
| `eval_manifest.py` · `code_version.py` | `eval_manifest.json` 필드, 코드 커밋 읽기 |
| `eval_storage.py` · `result_saving.py` | 결과 폴더 경로 · JSONL 이어 쓰기 · 파일 저장 |

## 8. 기반 모델 평가 (어댑터 없음)

학습 전 기준선으로, 어댑터 없이 기반 모델(`unsloth/Qwen3-14B`)만으로 같은 dev 셋 답변을 만들고 같은 기계 검사 · 채점을 한다. 어댑터 평가 노트북과 동작 · 결과 형식은 같고, 실행 폴더 대신 양자화를 고른다.

- 노트북: `base_model_evaluation.ipynb` (셀 구성은 어댑터 평가 노트북과 같다: 설정 → 설치 → 저장소 준비 · Drive → import → 준비 → 생성 → 출력 검사 · 채점 → 집계 · 저장)
- 실행 폴더 · `run_manifest.json` · `dataset_manifest.json` · `final_adapter/` 가 필요 없다.

### 8.1 설정

| 키 | 기본값 | 설명 |
|---|---|---|
| `BASE_QUANTIZATION` | `"both"` | `"both"`: nf4(4bit)와 int8(8bit)를 차례로 평가. `"nf4"`: `lora_sft.ipynb`(4bit) 로 학습한 어댑터와 비교할 때. `"int8"`: `lora_sft_8bit.ipynb`(8bit) 로 학습한 어댑터와 비교할 때. 다른 값이면 4 번 셀이 허용값을 보여 주고 멈춘다 |
| `base_output_dir` | `"/content/drive/MyDrive/TheFourthProjecct/finetune_runs/base"` | 결과를 저장할 폴더. 노트북을 실행한 사람의 Drive 다 |
| `dev_path` · `field_mapping` · `judge_*` · `eval_dirname` · `max_eval_rows` | 어댑터 평가와 같음 | 3장과 같은 뜻 · 같은 기본값 |

- 생성 설정은 적지 않는다. 학습 노트북 설정 셀과 같은 `SftRunSettings` 기본값(model_id `unsloth/Qwen3-14B`, `max_total_tokens` 4,096, `include_over_limit_samples=true`, `max_new_tokens` 512 등)을 쓴다. 프롬프트는 지금 코드의 학습 프롬프트다.
- 양자화마다 학습 노트북과 같은 로드 경로로 기반 모델을 올린다(`nf4` → 4bit NF4 · BF16 연산, `int8` → 8bit). 어댑터 결과와 비교할 때는 그 어댑터를 학습한 양자화의 결과를 쓴다.

### 8.2 모델과 결과 위치

- 기반 모델은 Colab 런타임이 HF Hub 에서 내려받는다(비공개 모델이면 2.2 의 `HF_TOKEN`). Drive 에는 평가 결과만 남는다.
- 결과: 양자화마다 `<base_output_dir>/base-<양자화>/evaluation/dev/` (예: `.../finetune_runs/base/base-nf4/evaluation/dev/` · `.../base/base-int8/evaluation/dev/`). 파일 구성과 뜻은 5장과 같다.
- `eval_manifest.json` 의 `run_dir` 은 `<base_output_dir>/base-<양자화>`, `experiment_id` 는 `base-Qwen3-14B-<양자화>` 다.

### 8.3 조건 기록의 차이

`eval_conditions.json` · `eval_manifest.json` 의 생성 조건은 어댑터 평가와 같은 형식이고 아래만 다르다.

- `generation.final_adapter_file_sha256`: 어댑터가 없어 빈 객체 `{}`
- `generation.generation_config.evaluated_model`: `"base"`. 기반 모델 평가 결과에만 있는 키다. 어댑터 평가 결과에는 이 키가 없어 기존 결과 폴더의 조건 비교는 그대로다
- `generation.generation_config.defaulted_keys`: 읽을 기록이 없어 모든 값이 `SftRunSettings` 기본값이므로 빈 목록
- `generation.generation_config.training_prompt`: 학습 기록이 아니라 지금 코드의 학습 프롬프트 값
- 평가 생성 길이(`eval_length`)는 `final_adapter/` 토크나이저 대신 승인 토크나이저(`tokenizer_id` 가 없으면 `model_id` 의 토크나이저)로 잰다

이어 쓰기 · 조건이 달라 멈추는 경우 · 채점만 다시 하는 방법은 4장 · 6장과 같다.
