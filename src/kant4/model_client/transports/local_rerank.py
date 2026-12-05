import importlib.util
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from kant4.model_client.transports.errors import (
    RerankLocalDependencyMissingError,
    RerankLocalModelLoadError,
    log_rerank_local_failure,
)
from kant4.model_client.transports.types import RerankReply, RerankRequest
from kant4.shared_model.errors import InvalidInputError

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

LOAD_ACTION = "load_rerank_model"
SCORE_BATCH_SIZE = 16
REQUIRED_PACKAGES = ("torch", "transformers")
INSTALL_COMMAND = "uv sync --group rerank-local"


@dataclass(frozen=True)
class LoadedRerankModel:
    tokenizer: "PreTrainedTokenizerBase"
    model: "PreTrainedModel"
    device: str


def find_missing_packages() -> list[str]:
    return [
        package
        for package in REQUIRED_PACKAGES
        if importlib.util.find_spec(package) is None
    ]


def check_local_rerank_dependencies() -> None:
    missing_packages = find_missing_packages()
    if not missing_packages:
        return
    error = RerankLocalDependencyMissingError(
        f"로컬 재순위에 필요한 패키지가 없다: {', '.join(missing_packages)}. "
        f"`{INSTALL_COMMAND}` 로 설치한다"
    )
    log_rerank_local_failure(LOAD_ACTION, error)
    raise error


def load_rerank_model(model_name: str) -> LoadedRerankModel:
    check_local_rerank_dependencies()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
    except (OSError, ValueError) as error:
        wrapped_error = RerankLocalModelLoadError(
            f"재순위 모델을 불러오지 못했다: {model_name}. "
            "모델 이름 · 경로와 로컬 HF 캐시를 확인한다"
        )
        log_rerank_local_failure(LOAD_ACTION, wrapped_error)
        raise wrapped_error from error
    model.to(device)
    model.eval()
    return LoadedRerankModel(tokenizer=tokenizer, model=model, device=device)


def score_text_batch(
    loaded: LoadedRerankModel,
    query: str,
    texts: Sequence[str],
    max_input_tokens: int,
) -> list[float]:
    import torch

    encoded = loaded.tokenizer(
        [query] * len(texts),
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_input_tokens,
        return_tensors="pt",
    )
    encoded = encoded.to(loaded.device)
    with torch.inference_mode():
        logits = loaded.model(**encoded).logits
    first_logits = logits.reshape(len(texts), -1)[:, 0]
    return [float(score) for score in first_logits.tolist()]


class LocalRerankTransport:
    def __init__(self, max_input_tokens: int) -> None:
        self._max_input_tokens = max_input_tokens
        self._loaded_models: dict[str, LoadedRerankModel] = {}
        self._load_lock = threading.Lock()

    def send_rerank_request(self, request: RerankRequest) -> RerankReply:
        if not request.model_name:
            raise InvalidInputError("재순위 모델 이름이 비어 있다")
        if not request.texts:
            return RerankReply(scores=[])
        loaded = self.get_loaded_model(request.model_name)
        scores: list[float] = []
        for start in range(0, len(request.texts), SCORE_BATCH_SIZE):
            batch_texts = request.texts[start : start + SCORE_BATCH_SIZE]
            scores.extend(
                score_text_batch(
                    loaded, request.query, batch_texts, self._max_input_tokens
                )
            )
        return RerankReply(scores=scores)

    def get_loaded_model(self, model_name: str) -> LoadedRerankModel:
        with self._load_lock:
            if model_name not in self._loaded_models:
                self._loaded_models[model_name] = load_rerank_model(model_name)
            return self._loaded_models[model_name]
