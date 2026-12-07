from typing import Literal

from pydantic import Field

from kant4.shared_model.types.base import ContractModel

PassFailVerdict = Literal["pass", "fail"]
ApplicableVerdict = Literal["pass", "fail", "na"]
QualityScore = Literal[1, 2, 3, 4, 5]


class JudgeApplicability(ContractModel):
    reason: str = Field(
        description="질문과 기준 정답만 보고 지표 적용 여부를 정한 이유 한두 문장"
    )
    numeric_metrics_apply: bool = Field(
        description="질문이 수치를 묻는 문항이면 true (C1, C2 적용)"
    )
    content_metric_applies: bool = Field(
        description="질문이 수치 외 내용을 묻는 문항이면 true (C4 적용)"
    )


class JudgeApplicableItem(ContractModel):
    evidence: str = Field(
        description="판정 전에 적는 근거. 지문과 답변의 해당 구절을 짧게 가리킨다"
    )
    verdict: ApplicableVerdict = Field(
        description="pass=합격, fail=불합격, na=해당 없음(적용 문항이 아님)"
    )


class JudgePassFailItem(ContractModel):
    evidence: str = Field(
        description="판정 전에 적는 근거. 지문과 답변의 해당 구절을 짧게 가리킨다"
    )
    verdict: PassFailVerdict = Field(description="pass=합격, fail=불합격")


class JudgeQualityItem(ContractModel):
    evidence: str = Field(
        description="점수 전에 적는 근거. 정확성, 완결성, 간결성을 짧게 짚는다"
    )
    score: QualityScore = Field(description="1~5점")


class JudgeOutput(ContractModel):
    applicability: JudgeApplicability
    c1: JudgeApplicableItem
    c2: JudgeApplicableItem
    c3: JudgePassFailItem
    c4: JudgeApplicableItem
    q: JudgeQualityItem
