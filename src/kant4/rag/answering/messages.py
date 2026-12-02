from kant4.shared_model.types import ErrorCode

ERROR_ANSWERS: dict[ErrorCode, str] = {
    ErrorCode.INVALID_INPUT: "질문을 처리할 수 없습니다. 더 짧게 다시 질문해 주세요.",
    ErrorCode.INDEX_NOT_READY: (
        "검색 색인이 아직 준비되지 않았습니다. 잠시 후 다시 시도해 주세요."
    ),
    ErrorCode.RETRIEVAL_FAILED: (
        "자료를 검색하지 못했습니다. 잠시 후 다시 시도해 주세요."
    ),
    ErrorCode.MODEL_TIMEOUT: (
        "답변 생성이 지연되고 있습니다. 잠시 후 다시 시도해 주세요."
    ),
    ErrorCode.MODEL_FAILED: ("답변을 생성하지 못했습니다. 잠시 후 다시 시도해 주세요."),
    ErrorCode.OUTPUT_INVALID: (
        "답변을 올바른 형식으로 만들지 못했습니다. 질문을 바꿔 다시 시도해 주세요."
    ),
    ErrorCode.INTERNAL: "내부 오류가 발생했습니다.",
}

ERROR_REASONS: dict[ErrorCode, str] = {
    ErrorCode.INVALID_INPUT: "입력을 처리할 수 없다",
    ErrorCode.INDEX_NOT_READY: "색인이 준비되지 않았다",
    ErrorCode.RETRIEVAL_FAILED: "검색에 실패했다",
    ErrorCode.MODEL_TIMEOUT: "모델 응답 시간이 초과됐다",
    ErrorCode.MODEL_FAILED: "모델 호출에 실패했다",
    ErrorCode.OUTPUT_INVALID: "모델 출력이 검증을 통과하지 못했다",
    ErrorCode.INTERNAL: "서버 오류",
}

NO_EVIDENCE_ANSWER = (
    "제공된 자료에서 답할 근거를 찾지 못했습니다. 관련 문서를 추가로 확인해 주세요."
)
NO_RETRIEVAL_RESULT_REASON = "검색 결과가 없다"
NO_BUDGET_FIT_REASON = "문맥 토큰 예산 안에 들어오는 자료가 없다"


def find_error_answer(error_code: ErrorCode) -> str:
    return ERROR_ANSWERS.get(error_code, ERROR_ANSWERS[ErrorCode.INTERNAL])


def find_error_reason(error_code: ErrorCode) -> str:
    return ERROR_REASONS.get(error_code, ERROR_REASONS[ErrorCode.INTERNAL])
