import importlib.util
from pathlib import Path

import pytest

from kant4.model_client.transports import (
    LocalRerankTransport,
    RerankLocalDependencyMissingError,
    RerankRequest,
    RerankTransport,
)
from kant4.model_client.transports import local_rerank as local_rerank_module
from kant4.shared_model.errors import InvalidInputError

TIMEOUT_SECONDS = 5.0
MAX_INPUT_TOKENS = 32
TEXT_COUNT = 20
SCORE_TOLERANCE = 1e-4
TINY_VOCABULARY = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "a", "b", "c"]


def build_rerank_request(
    model_name: str, query: str, texts: tuple[str, ...]
) -> RerankRequest:
    return RerankRequest(
        model_name=model_name,
        query=query,
        texts=texts,
        timeout_seconds=TIMEOUT_SECONDS,
    )


def test_local_rerank_transport_satisfies_rerank_transport_protocol() -> None:
    assert isinstance(LocalRerankTransport(MAX_INPUT_TOKENS), RerankTransport)


def test_local_rerank_transport_rejects_empty_model_name() -> None:
    transport = LocalRerankTransport(MAX_INPUT_TOKENS)
    with pytest.raises(InvalidInputError):
        transport.send_rerank_request(build_rerank_request("", "질문", ("본문",)))


def test_local_rerank_transport_returns_empty_scores_for_empty_texts() -> None:
    transport = LocalRerankTransport(MAX_INPUT_TOKENS)
    reply = transport.send_rerank_request(build_rerank_request("model", "질문", ()))
    assert reply.scores == []


def test_load_rerank_model_names_missing_packages_and_install_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    def find_no_spec(name: str) -> None:
        return None

    monkeypatch.setattr(importlib.util, "find_spec", find_no_spec)
    transport = LocalRerankTransport(MAX_INPUT_TOKENS)
    with pytest.raises(RerankLocalDependencyMissingError) as error_info:
        transport.send_rerank_request(build_rerank_request("model", "질문", ("본문",)))
    message = str(error_info.value)
    assert "torch" in message
    assert "transformers" in message
    assert local_rerank_module.INSTALL_COMMAND in message


def test_local_rerank_transport_scores_each_text_in_input_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    vocabulary_path = tmp_path / "vocab.txt"
    vocabulary_path.write_text("\n".join(TINY_VOCABULARY), encoding="utf-8")
    tokenizer = transformers.BertTokenizer(str(vocabulary_path))
    config = transformers.BertConfig(
        vocab_size=len(TINY_VOCABULARY),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=1,
    )
    model = transformers.AutoModelForSequenceClassification.from_config(config)
    model.eval()

    def load_tiny_model(model_name: str) -> local_rerank_module.LoadedRerankModel:
        return local_rerank_module.LoadedRerankModel(
            tokenizer=tokenizer, model=model, device="cpu"
        )

    monkeypatch.setattr(local_rerank_module, "load_rerank_model", load_tiny_model)
    texts = tuple("a b c"[: 1 + index % 5] for index in range(TEXT_COUNT))
    transport = LocalRerankTransport(MAX_INPUT_TOKENS)
    reply = transport.send_rerank_request(build_rerank_request("tiny", "a b", texts))
    single_scores = [
        transport.send_rerank_request(
            build_rerank_request("tiny", "a b", (text,))
        ).scores[0]
        for text in texts
    ]
    assert len(reply.scores) == TEXT_COUNT
    assert reply.scores == pytest.approx(single_scores, abs=SCORE_TOLERANCE)
