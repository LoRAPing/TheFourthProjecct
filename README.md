# TheFourthProjecct · FinDart 공시 질의응답

기업 공시 문서를 근거로 답하는 질의응답 서비스입니다. Qwen3-14B를 4bit QLoRA로 SFT 학습하고, 학습한 어댑터를 FastAPI RAG 서비스에 연결해 시연합니다. KANT 4번째 팀 프로젝트(1팀 · LoRAPing)입니다. RAG 서비스 평가 결과, 서비스의 최종 답변 모델로는 어댑터 없는 기본 모델을 골랐습니다([RAG 최종 선택](#rag-최종-선택)).

| | |
|---|---|
| **누구를 위한 서비스인가** | 사업보고서 · 지배구조보고서 · 주요사항보고서 같은 공시 원문에서 숫자와 사실을 빠르게 확인하려는 사용자 |
| **답변에서 확인한 것** | 수치가 맞는가(C1) · 단위 · 기간 · 연결/별도가 맞는가(C2) · 지문에 없는 말을 하지 않는가(C3) · 기준 정답의 필수 내용이 있는가(C4) · 전체 품질(Q, 1~5) · 서비스가 읽을 수 있는 JSON 형식인가 |
| **시연한 모델** | `aicampusLLM/team01` 커밋 [`6fbc641`](https://huggingface.co/aicampusLLM/team01/tree/6fbc641c9254baae625ac514446fb2182f096c50) (LoRA r64 어댑터, 기반 `unsloth/Qwen3-14B`) · 튜터 배포 이름 `team01-sft` · 배포 버전 `cbe6e2f` |
| **RAG 서비스 최종 모델** | 기본 모델 `unsloth/Qwen3-14B`(어댑터 없음, 배포 이름 `qwen3-14b-base`). 학습 모델은 답이 길어져 512 토큰 출력 한도에서 JSON이 잘리는 경우가 많아 서비스에서는 쓰지 않음 |

읽는 순서: [1. 무엇을 비교했나](#1-무엇을-비교했나) → [2. 무엇으로 어떻게 학습했나](#2-무엇으로-어떻게-학습했나) → [3. 결과](#3-결과) → [4. 같은 모델을 다시 실행하기](#4-같은-모델을-다시-실행하기) → [5. 시연에서 어느 모델이 답했나](#5-시연에서-어느-모델이-답했나) → [6. 산출물 위치](#6-산출물-위치). 서비스를 직접 띄우는 방법은 [개발 · 실행 가이드](#개발--실행-가이드)에 있습니다.

---

## 1. 무엇을 비교했나

### 주제와 데이터

- **문서:** FinDart 공시 문서 201개(10개 회사: 삼성전자 · SK하이닉스 · 현대자동차 · LG전자 · SK텔레콤 · HMM · 기아 · 한국전력 · 국민은행 · 두나무). 질문셋의 `doc_id` 1,401개를 같은 지문끼리 합쳐 고유 지문 923개로 줄이고, 회사 · 공시 종류별로 이어 붙여 마크다운 문서로 만들었습니다. 라이선스는 CC BY-NC 4.0입니다.
- **질문:** 원본 14,444문항을 정제해 13,102문항을 남겼습니다(외국어 · 청크 · 이모지 · URL · 깨진 글자 등 답변 668개(608문항) 수정, 질문 31건 수정, 중복 175건 · 무관 4건 삭제).
- **질문 형태:** 회사가 빠진 질문이 섞여 있습니다. 서비스는 회사 이름이 없으면 고정 문구로 되묻고, 사용자가 회사를 말하면 원래 질문과 이어서 답합니다.

### 판정 기준

심사 모델(OpenAI `gpt-6-luna`)이 문항마다 기준 정답과 지문을 보고 판정합니다. 전체 기준은 [`data/finetune/evaluate/evaluation_metrics.md`](data/finetune/evaluate/evaluation_metrics.md)에 있습니다.

| 지표 | 이름 | 확인하는 것 | 대상 |
|---|---|---|---|
| C1 | 수치 일치 | 답변에 적힌 수치의 값이 맞는가 | 수치를 묻는 문항 |
| C2 | 기준 일치 | 단위 · 기간 · 연결/별도가 맞는가 | 수치를 묻는 문항 |
| C3 | 근거 충실 | 수치 외의 주장과 지문에 없는 수치가 답변에 없는가 | 전체 |
| C4 | 내용 일치 | 기준 정답의 필수 내용이 답변에 있는가 | 수치 외 내용을 묻는 문항 |
| Q | 일반 품질 | 정확성 · 완결성 · 간결성 (1~5점) | 전체 |

합격률은 해당 없음(na)을 분모에서 뺀 값입니다. 규칙 검사로 RAG JSON 형식 통과, 종료 토큰 정지, 상태(answered · abstained)도 셉니다.

### 대표 개발 문항: dev 11879

| | |
|---|---|
| 질문 | SK하이닉스의 이사회 구성 및 사외이사의 독립성 관련 미진한 부분이 있는가? |
| 원문 (`SK하이닉스_기업지배구조보고서공시.md`) | "(1) 미진한 부분 및 그 사유 — 당사 이사회의 구성 및 사외이사의 독립성 관련 미진한 부분은 없습니다." "(2) 향후 계획 및 보충설명 — 당사는 향후 이사회의 투명성과 공정성, 독립성 측면에서 부족한 부분이 없도록 점검하여, 이사회 중심의 경영을 강화…" |
| 기본 모델 답변 (RAG, `qwen3-14b-base`) | SK하이닉스의 이사회의 구성 및 사외이사의 독립성 관련 미진한 부분은 없습니다. 자료에 따르면, SK하이닉스는 이사회의 투명성, 공정성, 사외이사의 독립성 측면에서 부족한 부분이 없도록 점검하여 이사회 중심의 경영을 강화할 계획이라고 명시되어 있습니다. |
| 학습 모델 답변 (RAG, `team01-sft`) | 제공된 문서에 따르면, **SK하이닉스의 이사회 구성 및 사외이사의 독립성 관련 미진한 부분은 없습니다.** 문서의 "나. … 미진한 부분이 있다면 그 사유 및 향후 개선 계획을 설명한다." 항목에서 **"당사 이사회의 구성 및 사외이사의 독립성 관련 미진한 부분은 없습니다."**라고 명시하고 있습니다. … |
| 판정 (기본 모델) | C3 pass · C4 pass · Q 5 · C1 · C2 해당 없음(수치를 묻지 않음) |

이 문항은 새 Colab 복원과 튜터 배포 확인에도 쓴 문항입니다. 두 모델 모두 맞게 답했고, 학습 모델은 결론과 원문 문장을 따로 보여 주는 형식으로 답합니다.

---

## 2. 무엇으로 어떻게 학습했나

### 데이터 분할

- **문서 단위로 나눴습니다.** 같은 문서에서 나온 문항은 한 분할에만 둡니다. 처음 분할(V3)에서는 같은 공시가 학습과 시험에 나뉘어 들어간 경우가 있었습니다. 예를 들어 현대차 HMGC 주식취득 문서 369001(학습)과 370001(시험)이 같은 지문을 공유했습니다. V4에서 문서를 묶어 다시 나눠 지문 누수를 48%에서 0%로, 분할 간 회사 비율 차이를 3.1%p에서 1.6%p로 줄였습니다.
- **분할:** 학습 9,200문항 · 개발(dev) 1,040문항([`data/finetune/evaluate/dataset/dev.jsonl`](data/finetune/evaluate/dataset/dev.jsonl), sha256 `782dd6cf…`) · 최종평가(test) 1,040문항(sha256 `ac39e27a…`). 최종평가 문항은 학습 전에 확정했고 학습 코드는 test를 읽지 않습니다.
- **회사가 빠진 문항:** 되묻기 → 회사 답변 → 최종 답의 멀티턴 대화로 학습 문장을 만듭니다([`conversation_turns.py`](src/kant4/finetune/train/conversation_turns.py)).

### SFT

| 항목 | 값 |
|---|---|
| 노트북 | [`src/kant4/finetune/train/lora_sft.ipynb`](src/kant4/finetune/train/lora_sft.ipynb) (Colab, 로직은 같은 폴더의 모듈) |
| 기반 모델 | `unsloth/Qwen3-14B` @ `b8755c0b498d7b538068383748d6dc20397b4d1f` |
| 양자화 | 4bit NF4 · BF16 연산 · double quant ([`qlora_4bit.py`](src/kant4/finetune/train/qlora_4bit.py)) |
| LoRA | r 64 · alpha 64 · dropout 0.0 |
| 학습 | adamw_8bit · lr 1e-4 · 배치 2×8 · 575 step |
| 프롬프트 | 서비스와 같은 v3 프롬프트, thinking 끔 |
| 길이 | 최대 4,096 토큰이 기본이지만 긴 입력을 자르지 않음(`include_over_limit_samples=true`) |

**긴 입력을 자르지 않은 이유.** 학습 문장 중 4,096 토큰을 넘는 행이 3,740개(40.7%, p50 3,614 · p90 5,696 · 최대 8,786)였습니다. 이만큼을 자르거나 빼면 학습 데이터가 크게 줄어서, 긴 문장을 그대로 학습하고 4,096 토큰 한도의 RAG 서비스에서 dev 평가를 다시 해 최종 판단하기로 했습니다.

**팀원별 실험.** 기본 설정은 위 표와 같고, 각자 한 가지씩 바꿔 dev에서 비교했습니다. 결과는 [3. 결과](#3-결과)에 있습니다.

| 팀원 | 바꾼 것 |
|---|---|
| 송찬영 | 옵티마이저 adamw_8bit → adamw_torch |
| 정김기보 | LoRA r 64 → 16 |
| 이정수 | 바꾼 것 없음 (기본 설정) → **최종 선정** |
| 윤승환 | 시간이 부족해 학습하지 못함 |

학습 로그(`training_log.json`)와 실행 기록(`run_manifest.json` · `dataset_manifest.json`)은 선정 모델과 함께 Hub 커밋에 올라가 있습니다.

### 선호쌍 (DPO 데이터)

학습 문항 9,200개에서 고른 문항으로 선호쌍 1,807개를 만들었습니다. 한 쌍은 같은 지문 · 같은 질문에 대한 두 답변이고, 원문에 충실한 답(chosen)을 고르고 원문과 다르거나 원문에 없는 말을 덧붙인 답(rejected)을 버렸습니다. 아래는 그중 3쌍입니다.

**① HMM 사업보고서 · 무형자산** (질문 "당기말 무형자산 합계 금액은 얼마이며, 항목 중 금액이 가장 큰 것은 무엇인가?" → 되묻기 → "현대상선이요")

- 원문: 당기말금액 표 `영업권 - | 사용권 1,858 | 소프트웨어 31,808 | 개발비 - | 기타무형자산 4,481 | 탄소배출권 598 | 건설중인자산 3,991 | 합계 42,736` (백만원)
- chosen: 합계 42,736백만원, 가장 큰 항목은 소프트웨어(31,808백만원). 기타무형자산 4,481 · 건설중인자산 3,991 · 사용권 1,858 · 탄소배출권 598, 영업권 · 개발비는 없음.
- rejected: 합계와 소프트웨어는 맞지만 참고 사항에서 "'개발비'는 4,481백만원"이라고 적음.
- 선호 이유: rejected는 기타무형자산 값을 개발비로 잘못 옮겼습니다(원문의 개발비는 `-`).

**② LG전자 감사보고서제출 · 연결 손익** (질문 "당해 사업연도와 직전사업연도의 연결 매출액과 영업이익을 비교하여 설명해 주세요." → 되묻기 → "LG전자 일 겁니다")

- 원문: `연결 손익내용(원)` 표 `매출액 87,728,182,279,052 | 82,262,664,198,845`, `영업이익 3,419,675,432,802 | 3,653,293,557,630`
- chosen: 매출은 5,465,518,080,207원(약 6.6%) 증가, 영업이익은 233,618,124,828원(약 6.4%) 감소. 표와 증감률 계산식만 제시.
- rejected: 같은 수치에 "원가 상승, 판관비 증가, 혹은 수익성이 낮은 제품 비중 확대 등으로 인해 수익성이 악화되었음을 시사합니다"를 덧붙임.
- 선호 이유: 원가 · 판관비에 관한 추정은 지문에 없습니다(C3 근거 충실 위반).

**③ 한국전력 사업보고서 · 수주 현황** (질문 "2024년 말 기준 기본도급액 100억 이상 전체 사업의 기본도급액 총액, 완성공사액 총액, 계약잔액 총액은 각각 얼마인가요?" → 되묻기 → "한국전력공사 건이요")

- 원문: `1) 기본도급액 100억 이상 현황 (단위 : 백만원)` 표의 합계 행
- chosen: 기본도급액 742,841백만원 · 완성공사액 614,135백만원 · 계약잔액 128,706백만원.
- rejected: 같은 값에 억원 환산(7,428억 원 등)을 붙이고, "계약 변경 또는 추가 공사 등에 따른 것으로 보입니다"라는 추정을 덧붙임.
- 선호 이유: 묻지 않은 환산과 원문에 없는 원인 추정이 들어갔습니다.

최종 시연 모델은 SFT 어댑터이고, DPO로 학습한 버전은 시연에 쓰지 않았습니다.

---

## 3. 결과

### 개발 문항 · 지정 원문 비교 (dev 1,040문항 전체)

정답 지문을 모델에 직접 넣고 답하게 한 결과입니다. 네 실행 모두 같은 dev 셋 · 생성 설정(greedy, 답변 최대 512 토큰, 프롬프트 v3) · 심사 모델로 1,040문항을 모두 생성하고 채점했습니다. 심사 모델 응답이 JSON 형식을 어긴 행은 집계에서 뺐습니다(선정 어댑터 2건 → 1,038건, 정김기보 r16 3건 → 1,037건).

| 모델 | C1 | C2 | C3 | C4 | Q | JSON 통과 | 종료 토큰 미정지 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 기본 모델 (어댑터 없음) | 73.5% | 87.8% | **76.9%** | 56.9% | 3.88 | **99.1%** | 6 |
| 송찬영 · adamw_torch | **77.8%** | 88.9% | 75.4% | 68.9% | **4.03** | 82.8% | 178 |
| 정김기보 · r16 | 75.5% | 87.5% | 73.8% | 69.4% | 3.96 | 83.6% | 170 |
| **이정수 · 기본 설정 (선정)** | 77.1% | **89.0%** | 74.6% | **69.9%** | **4.03** | 83.9% | 167 |

- 학습으로 가장 크게 오른 것은 C4(필수 내용 포함)입니다. 기본 모델보다 13.0%p 높습니다. Q도 3.88에서 4.03으로 올랐습니다.
- 반대로 JSON 형식 통과는 99.1%에서 83.9%로 떨어졌고, 답이 끝나지 않고 끊긴 경우(종료 토큰 미정지)가 6건에서 167건으로 늘었습니다. 그래서 서비스 길이(4,096 토큰)에서 RAG로 다시 평가합니다.
- **선정 이유:** 기본 설정 어댑터는 C4 · Q가 가장 높고, 바꾼 설정이 없어 재현과 설명이 가장 단순합니다.

### 최종 문항 · 지정 원문 (test 1,040문항, 선정 모델)

학습 전에 고정한 test 1,040문항 전체를 dev와 같은 방식(지정 지문 직접 입력, 같은 생성 설정과 심사 모델)으로 생성하고 채점했습니다. 생성 1,040 · 건너뜀 0 · 누락 0, 심사 응답 JSON 오류 3건(8780 · 686 · 7942)을 빼고 1,037문항을 채점했습니다.

| 분할 | C1 | C2 | C3 | C4 | Q | JSON 통과 | 종료 토큰 미정지 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev 1,040 | 77.1% | 89.0% | 74.6% | 69.9% | 4.03 | 83.9% | 167 |
| **test 1,040** | **79.3%** (489/617) | **89.6%** (553/617) | **74.5%** (772/1,037) | **72.0%** (595/827) | **4.03** | **85.1%** | 154 |

학습에 쓰지 않은 test에서도 dev와 지표가 1~2%p 안에서 비슷하게 나왔습니다. 기본 모델의 test 지정 원문 평가는 하지 않아서, 학습 전후 차이는 dev 비교로 말합니다. 평가 코드 `9c1c65b`, 결과 파일은 팀 공유 폴더 `hub_eval/base-LJS-20261208-test-final/evaluation/test/`에 있습니다.

### RAG 서비스 · 검색 지문 비교

같은 질문을 실제 서비스(회사 판정 → hybrid 검색 상위 5개 → 문맥 4,096 토큰 예산 → 생성)로 보내 채점합니다. 러너는 [`src/kant4/finetune/evaluate/rag/runner.py`](src/kant4/finetune/evaluate/rag/runner.py), 두 실행 비교는 [`compare_runner.py`](src/kant4/finetune/evaluate/rag/compare_runner.py)입니다.

| 실행 | 분할 | 문항 수 | 답함 · 보류 · 오류 | Faithfulness | C1 | C2 | C3 | C4 | Q |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| 기본 모델 `qwen3-14b-base` | dev | 1,040 | 836 · 198 · 6 | 0.831 | 0.495 | 0.579 | 0.720 | 0.464 | 3.26 |
| 학습 모델 `team01-sft` | dev | 1,040 | 892 · 0 · 148 | 0.784 | 0.587 | 0.689 | 0.639 | 0.589 | 3.58 |
| **기본 모델 `qwen3-14b-base` (최종 선택)** | **test (최종)** | 1,040 | 814 · 214 · 6 (되묻기 6) | 0.813 | 0.491 | 0.570 | 0.723 | 0.435 | 3.20 |

세 실행 모두 같은 코드 · 같은 설정(hybrid k=5, 문맥 4,096 토큰 예산, 출력 최대 512 토큰, 프롬프트 v3, 심사 gpt-6-luna)에서 생성 모델과 분할만 바꿨습니다. 오류는 모델 답변이 서비스 JSON 형식을 통과하지 못한 경우(`output_invalid`)이고, 위 평균에서는 빠집니다. 기본 모델 dev 실행은 시작 직후 엔드포인트 콜드 스타트로 실패한 164문항을 다시 돌려 합쳤습니다. test 실행에는 콜드 스타트 실패가 없었습니다. 학습 모델의 RAG test는 최종 선택에서 빠져 돌리지 않았습니다.

**두 모델이 모두 채점된 문항만 비교** (`compare_runner`)

| 지표 | 짝 문항 | 기본 모델 | 학습 모델 | 차이 |
|---|---:|---:|---:|---:|
| Faithfulness | 723 | 0.839 | 0.825 | −0.014 |
| C1 | 502 | 0.520 | 0.588 | +0.068 |
| C2 | 502 | 0.590 | 0.693 | +0.104 |
| C3 | 888 | 0.759 | 0.640 | −0.119 |
| C4 | 846 | 0.504 | 0.587 | +0.084 |
| Q | 888 | 3.37 | 3.58 | +0.21 |

- 학습 모델은 수치(C1 · C2)와 필수 내용(C4)이 좋아지고 Q가 0.21점 올랐습니다. 대신 지문에 없는 말을 덧붙이는 경우가 늘어 C3가 0.119 떨어졌습니다.
- 학습 모델은 보류를 한 번도 하지 않았습니다. 기본 모델이 보류한 198문항 중 165문항에 답했습니다.
- 대신 148문항(14.2%)이 형식 오류로 끝났습니다. 오류를 불합격(Q 1점)으로 세면 전체 Q는 기본 3.25 · 학습 3.21로 비슷하고, 문항별 Q는 개선 230 · 유지 559 · 악화 251입니다.

**형식 오류 원인.** 오류 148문항 중 무작위 40문항을 같은 설정으로 다시 돌려 모델 원문을 기록했습니다. 36문항이 다시 오류였고, 모두 출력 512 토큰 한도에서 잘려 JSON이 닫히지 않았습니다(`json_invalid`). 문맥에 없는 출처를 인용한 오류는 없었고 입력 길이(최대 2,943 토큰)도 원인이 아니었습니다. 학습 모델은 답변 대부분(97%)을 마크다운 제목 · 굵게 · 표로 길게 썼고, 답한 문항의 답변 길이 중앙값은 학습 334자 · 기본 155자입니다. 참고로 지정 원문 test 평가에서는 답변 JSON 실패가 155건, 종료 토큰 없이 출력 한도에 닿은 경우가 154건이었습니다(두 집계가 겹치는 문항은 확인하지 않았습니다).

**test에서의 기본 모델.** 처음 보는 test에서도 Q를 뺀 지표가 dev와 0.03 안쪽이었고 Q는 0.066 낮았습니다(답한 문항의 Q는 test 3.73 · dev 3.76). 정답 문서를 검색해 온 905문항의 Q는 3.40, 못 찾은 135문항은 1.80으로, 점수를 가장 크게 가르는 것은 검색입니다. 되묻기 6문항은 한국전력기술 · 삼성물산 · KB펀드파트너스처럼 계열사 이름만 든 질문이고, 형식 오류 6문항은 목록을 길게 요구한 질문입니다.

### RAG 최종 선택

RAG 서비스에는 **기본 모델**을 씁니다. 파인튜닝 성능 자체는 나쁘지 않았습니다. 지정 원문 평가에서 C4가 56.9%에서 69.9%로 올랐고, RAG에서도 답한 문항의 C1 · C2 · C4 · Q가 높았습니다. 하지만 서비스는 입력 + 출력 4,096 토큰 한도 안에서 답을 512 토큰 이내의 JSON으로 받아야 합니다. 이 운영 제한 안에서 학습 모델은 dev 148문항(14.2%)이 형식 오류로 끝났고(표본 40문항 중 36문항이 512 토큰에서 잘림), 보류를 한 번도 하지 않았으며 근거 충실(C3)도 떨어져 성능을 제대로 끌어내기 어려웠습니다.

---

## 4. 같은 모델을 다시 실행하기

### 비공개 Hub의 고정 커밋

| 항목 | 값 |
|---|---|
| 저장소 · 브랜치 | `aicampusLLM/team01` · `base-LJS-20261208` |
| 제출 커밋 | [`6fbc641c9254baae625ac514446fb2182f096c50`](https://huggingface.co/aicampusLLM/team01/tree/6fbc641c9254baae625ac514446fb2182f096c50) |
| 올린 파일 | `adapter_model.safetensors` · `adapter_config.json` · `tokenizer.json` · `tokenizer_config.json` · `chat_template.jinja` · `run_manifest.json` · `dataset_manifest.json` · `training_log.json` |
| 어댑터 SHA-256 | `9b96b08a110358742c69ad39670cc800b57d2f721d56d7c727f105a668c9c6eb` |
| 기반 모델 · 버전 | `unsloth/Qwen3-14B` @ `b8755c0b498d7b538068383748d6dc20397b4d1f` |
| 튜터 배포 | `team01-sft`, 배포 버전 `cbe6e2f` (rank 64 그대로, 같은 기반 리비전을 NF4로 로드해 확인받음) |

### 새 Colab 복원 기록

빈 Colab 런타임에서 커밋 SHA 하나만으로 어댑터를 받아 학습 때와 같은 양자화로 기반 모델에 붙이고, dev 문항 하나에 답하게 해 복원을 확인했습니다. 아래는 그 실행 기록입니다(복원 노트북은 이 저장소에 포함하지 않았습니다).

| 항목 | 결과 (2026-12-10 07:47 UTC, Colab L4) |
|---|---|
| 내려받은 커밋 | `6fbc641c…` (요청과 일치) |
| 어댑터 SHA-256 | Hub 커밋의 LFS SHA-256과 일치 |
| 기반 모델 로드 | `unsloth/Qwen3-14B` @ `b8755c0b…`, 4bit NF4 (같은 기반 가중치: passed) |
| 질문 | dev 11879 "SK하이닉스의 이사회 구성 및 사외이사의 독립성 관련 미진한 부분이 있는가?" |
| 답변 | `{"status": "answered", "answer": "제공된 문서에 따르면, SK하이닉스의 이사회 구성 및 사외이사의 독립성 관련 미진한 부분은 **없습니다**. … '당사 이사회의 구성 및 사외이사의 독립성 관련 미진한 부분은 없습니다'라고 명시하고 있습니다.", "source_ids": ["S1"]}` |
| 생성 | 입력 887 · 생성 110 토큰, greedy, 종료 토큰으로 정지, RAG JSON 형식 통과 |

### FastAPI로 학습 모델 호출하기

처음 설치한 환경이라면 1~3단계를 모두 하고, 이미 색인이 있으면 2단계의 첫 줄과 4단계만 하면 됩니다.

1. `.env`를 만들고 DB 비밀번호와 튜터가 준 엔드포인트를 적습니다. 서비스는 `GENERATION_BASE_*` 칸의 모델로 답합니다. 임베딩(`EMBEDDING_*`)과 토크나이저(`TOKENIZER_FILE` · `EMBEDDING_TOKENIZER_FILE`) 설정은 [주요 환경변수](#5-주요-환경변수)를 따릅니다.
   ```powershell
   Copy-Item .env.example .env
   ```
   ```
   POSTGRES_PASSWORD=<영문 · 숫자 · - _ . ~ 만>
   GENERATION_BASE_TRANSPORT=http
   GENERATION_BASE_BASE_URL=<team01-sft 엔드포인트 주소>
   GENERATION_BASE_MODEL_NAME=team01-sft
   GENERATION_BASE_API_TOKEN=<1팀 호출 토큰>
   ```
2. 백엔드를 띄우고, 공시 문서(`./data/raw/*.md`)로 색인을 만든 뒤 api를 재시작합니다. 색인을 만든 뒤 재시작해야 `GET /health`의 `index_ready`가 `true`가 됩니다.
   ```powershell
   docker compose up -d --build --wait
   docker compose --profile tools run --rm cli index --rebuild
   docker compose restart api
   ```
3. 화면을 띄웁니다(자세한 순서는 [개발 · 실행 가이드](#3-docker-compose로-전체-구동)).
   ```powershell
   docker compose -f src/kant4/demo/docker-compose.yml up -d --build
   ```
4. `http://localhost:3000`에서 질문합니다. 엔드포인트가 잠들어 있으면 처음 몇 분은 503으로 실패하니 질문 하나로 먼저 깨웁니다.

최종 선택한 기본 모델로 답하게 하려면 같은 칸에 기본 모델 엔드포인트를 적습니다(`GENERATION_BASE_BASE_URL=<qwen3-14b-base 엔드포인트 주소>`, `GENERATION_BASE_MODEL_NAME=qwen3-14b-base`). 코드는 바꿀 필요가 없습니다.

---

## 5. 시연에서 어느 모델이 답했나

질문마다 Langfuse trace가 하나씩 남고, 응답의 `meta.trace_id`로 찾을 수 있습니다. trace에는 검색된 지문, 모델에 보낸 최종 입력, 호출한 모델 이름, 실제 응답이 들어 있습니다([`src/kant4/observability/`](src/kant4/observability/)).

| 시나리오 | 질문 | 응답 상태 | 모델 | trace_id |
|---|---|---|---|---|
| 싱글턴 | SK하이닉스의 이사회 구성 및 사외이사의 독립성 관련 미진한 부분이 있는가? | answered · 출처 `SK하이닉스_기업지배구조보고서공시.md` | `team01-sft` | `7239426e01a4804403ade3235676f16c` |
| 멀티턴 | 자기주식 소각 예정금액은 얼마인가요? → 삼성전자 | needs_clarification → answered (3,048,696,999,300원) · 출처 `삼성전자_주식소각결정.md` | `team01-sft` | `d1bad5a464c1954e1c7ebd002a8f4720` (되묻기) · `3099d8dfaab434f7eebbc5f00c9d8c4d` (답변) |

---

## 6. 산출물 위치

| 산출물 | 위치 |
|---|---|
| 학습 노트북 · 모듈 | [`src/kant4/finetune/train/`](src/kant4/finetune/train/) (`lora_sft.ipynb`, 8bit 변형 `lora_sft_8bit.ipynb`) |
| 평가 노트북 | [`finetuning_model_evaluation.ipynb`](src/kant4/finetune/evaluate/finetuning_model_evaluation.ipynb) · [`base_model_evaluation.ipynb`](src/kant4/finetune/evaluate/base_model_evaluation.ipynb) · [안내](src/kant4/finetune/evaluate/README.md) |
| 검색기 | [`src/kant4/rag/retrieval/`](src/kant4/rag/retrieval/) — 밀집(Qdrant) · BM25 · hybrid(RRF) · 재순위(`BAAI/bge-reranker-v2-m3`) |
| 프롬프트 템플릿 | [`src/kant4/rag/prompting/`](src/kant4/rag/prompting/) — 지시문 · 답변 프롬프트 · Qwen3 채팅 템플릿 |
| 입력 길이와 지문 순서 | [`src/kant4/rag/context/`](src/kant4/rag/context/) — 검색 순위대로 지문을 담고, 메시지 전체를 Qwen3 토큰으로 세어 4,096 − 512 예산 안에서 멈춤 |
| 회사 판정 · 되묻기 | [`src/kant4/rag/answering/`](src/kant4/rag/answering/) (`company_detection.py` · `clarification.py` · `follow_up.py`) |
| FastAPI | [`src/kant4/app/api/`](src/kant4/app/api/) — `POST /userquery` · `GET /session/{id}` · `GET /health`, 계약 [`contracts/openapi.json`](contracts/openapi.json) |
| Langfuse 연동 | [`src/kant4/observability/`](src/kant4/observability/) |
| 시연 화면 | [`src/kant4/demo/`](src/kant4/demo/) (React + nginx) |
| 판정 기준 | [`data/finetune/evaluate/evaluation_metrics.md`](data/finetune/evaluate/evaluation_metrics.md) |

**외부 예제와 라이브러리.** 서비스 API와 시연 화면은 이전 프로젝트 `shipping_rag` 0.1.1에서 옮겨 와 이 프로젝트 계약에 맞게 고쳤습니다(바뀐 점은 [`contracts/CHANGELOG.md`](contracts/CHANGELOG.md) 0.2.0). RAG 평가 러너의 구조는 같은 프로젝트의 `evaluator.py`를 참고했습니다. 검색기와 프롬프트 템플릿은 LangChain을 쓰지 않고 직접 구현했습니다. 학습은 Unsloth · TRL · PEFT · bitsandbytes, RAG 평가는 RAGAS를 씁니다.

---

# 개발 · 실행 가이드

아래는 서비스를 직접 띄우고 실험하는 방법입니다. 구조와 계약은 `.claude/skills/project-structure/SKILL.md`, 코딩 규칙은 `.claude/skills/coding-guide/SKILL.md`, 계약 변경 이력은 `contracts/CHANGELOG.md`에 있습니다.

## 서비스 구조와 질문 처리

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
  model_client/   embedding · rerank · generation · judge · decision · transports(fake · http · local 재순위)
  observability/  Langfuse 기록기 · no-op
  shared_model/   폴더끼리 주고받는 타입 · Protocol · 예외 (계약)
  util/           설정 · 로깅 · 비밀값 가리기 · 공용 도구
  finetune/       train(학습 노트북 · 모듈) · evaluate(dev 평가 · RAG 평가) · dataset
data/finetune/   evaluate/dataset/dev.jsonl · evaluation_metrics.md
tests/            src 와 같은 구조 + test_layer_rules.py
contracts/        openapi.json · CHANGELOG.md
docker-compose.yml  Dockerfile
```

데이터 라이선스: FinDart 문서와 질문셋은 CC BY-NC 4.0입니다.
