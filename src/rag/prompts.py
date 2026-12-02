DISCLOSURE_QA_SYSTEM_INSTRUCTION = (
    "당신은 금융 공시 문서를 읽고 질문에 답하는 도우미입니다. "
    "주어진 공시 지문에 근거해서만 한국어로 답하세요. "
    "지문에서 근거를 찾을 수 없으면 지문에서 확인할 수 없다고 답하세요."
)

DISCLOSURE_QA_USER_TEMPLATE = "[공시 지문]\n{context}\n\n[질문]\n{question}"


def build_disclosure_qa_user_message(context: str, question: str) -> str:
    return DISCLOSURE_QA_USER_TEMPLATE.format(context=context, question=question)
