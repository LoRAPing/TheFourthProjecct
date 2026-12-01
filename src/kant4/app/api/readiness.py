import logging
from dataclasses import dataclass

from kant4.app.service_loader import AnsweringServices, load_answering_services
from kant4.shared_model.errors import IndexNotReadyError
from kant4.shared_model.types import RetrievalMode
from kant4.util import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ServiceReadiness:
    index_name: str
    default_retrieval_mode: RetrievalMode
    services: AnsweringServices | None = None

    @property
    def index_ready(self) -> bool:
        return self.services is not None


def find_default_retrieval_mode(settings: Settings) -> RetrievalMode:
    return RetrievalMode(settings.retrieval.default_mode.value)


def build_unready_readiness(settings: Settings) -> ServiceReadiness:
    return ServiceReadiness(
        index_name=settings.index.name,
        default_retrieval_mode=find_default_retrieval_mode(settings),
    )


def inspect_service_readiness(settings: Settings) -> ServiceReadiness:
    try:
        services = load_answering_services(settings)
    except IndexNotReadyError as error:
        logger.warning(
            "색인을 쓸 수 없어 index_ready=false 로 시작한다 index=%s: %s",
            settings.index.name,
            error.message,
        )
        return build_unready_readiness(settings)
    if services is None:
        logger.warning(
            "색인이 없어 index_ready=false 로 시작한다 index=%s. "
            "python -m kant4.app.cli index 로 색인을 만들고 서버를 다시 시작한다",
            settings.index.name,
        )
        return build_unready_readiness(settings)
    return ServiceReadiness(
        index_name=settings.index.name,
        default_retrieval_mode=find_default_retrieval_mode(settings),
        services=services,
    )
