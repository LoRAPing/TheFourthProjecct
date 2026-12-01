from dataclasses import dataclass

from kant4.rag.assembly import create_answer_service, create_indexer, create_retriever
from kant4.shared_model.interfaces import AnswerService, Retriever
from kant4.shared_model.types import IndexManifest
from kant4.util import Settings


@dataclass(frozen=True)
class AnsweringServices:
    manifest: IndexManifest
    retriever: Retriever
    answer_service: AnswerService


def load_answering_services(settings: Settings) -> AnsweringServices | None:
    manifest = create_indexer(settings).get_manifest(settings.index.name)
    if manifest is None:
        return None
    retriever = create_retriever(settings, manifest)
    return AnsweringServices(
        manifest=manifest,
        retriever=retriever,
        answer_service=create_answer_service(settings, retriever),
    )
