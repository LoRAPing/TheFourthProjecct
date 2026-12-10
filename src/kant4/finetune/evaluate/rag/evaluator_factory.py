from kant4.finetune.evaluate.rag.errors import EvaluationSetupError
from kant4.finetune.evaluate.rag.evaluator import (
    AnswerEvaluator,
    select_extra_metric_names,
)
from kant4.finetune.evaluate.rag.judge import LlmJudge, OpenAiJudgeCompletionClient
from kant4.finetune.evaluate.rag.openai_client import create_openai_client
from kant4.finetune.evaluate.rag.ragas_metrics import (
    RagasMetricsClient,
    build_ragas_metric_set,
)
from kant4.shared_model.interfaces import Embedder
from kant4.util import EvaluationSettings

MISSING_PACKAGE_HINT = (
    "평가 의존성이 없다. uv sync --group dev --group finetune-eval 로 설치한다"
)


def create_answer_evaluator(
    settings: EvaluationSettings, embedder: Embedder | None
) -> AnswerEvaluator:
    try:
        client = create_openai_client(settings)
        metric_set = build_ragas_metric_set(client, settings, embedder)
    except ImportError as error:
        raise EvaluationSetupError(MISSING_PACKAGE_HINT) from error
    return AnswerEvaluator(
        RagasMetricsClient(metric_set),
        LlmJudge(OpenAiJudgeCompletionClient(client, settings), settings),
        settings,
        select_extra_metric_names(settings, has_embedder=embedder is not None),
    )
