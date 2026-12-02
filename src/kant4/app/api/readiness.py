import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from kant4.app.service_loader import AnsweringServices, load_answering_services
from kant4.shared_model.errors import IndexNotReadyError
from kant4.shared_model.types import RetrievalMode
from kant4.util import Settings

READINESS_POLL_INTERVAL_SECONDS = 2.0

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ServiceReadiness:
    index_name: str
    default_retrieval_mode: RetrievalMode
    services: AnsweringServices | None = None

    @property
    def index_ready(self) -> bool:
        return self.services is not None


@dataclass(frozen=True)
class ReadinessCheck:
    readiness: ServiceReadiness
    unready_message: str | None = None


def find_default_retrieval_mode(settings: Settings) -> RetrievalMode:
    return RetrievalMode(settings.retrieval.default_mode.value)


def build_unready_readiness(settings: Settings) -> ServiceReadiness:
    return ServiceReadiness(
        index_name=settings.index.name,
        default_retrieval_mode=find_default_retrieval_mode(settings),
    )


def build_unready_check(settings: Settings, unready_message: str) -> ReadinessCheck:
    return ReadinessCheck(build_unready_readiness(settings), unready_message)


def check_service_readiness(settings: Settings) -> ReadinessCheck:
    try:
        services = load_answering_services(settings)
    except IndexNotReadyError as error:
        return build_unready_check(
            settings,
            f"색인을 쓸 수 없어 index_ready=false 로 시작한다 "
            f"index={settings.index.name}: {error.message}",
        )
    if services is None:
        return build_unready_check(
            settings,
            f"색인이 없어 index_ready=false 로 시작한다 index={settings.index.name}. "
            "python -m kant4.app.cli index 로 색인을 만들고 서버를 다시 시작한다",
        )
    return ReadinessCheck(
        ServiceReadiness(
            index_name=settings.index.name,
            default_retrieval_mode=find_default_retrieval_mode(settings),
            services=services,
        )
    )


def inspect_service_readiness(
    settings: Settings,
    wait_before_next_check: Callable[[float], None] = time.sleep,
    read_clock_seconds: Callable[[], float] = time.monotonic,
) -> ServiceReadiness:
    deadline_seconds = read_clock_seconds() + settings.index.wait_seconds
    check = check_service_readiness(settings)
    while check.unready_message is not None:
        remaining_seconds = deadline_seconds - read_clock_seconds()
        if remaining_seconds <= 0:
            break
        logger.info(
            "색인이 준비되길 기다린다 index=%s 남은 시간=%.0f초",
            settings.index.name,
            remaining_seconds,
        )
        wait_before_next_check(min(READINESS_POLL_INTERVAL_SECONDS, remaining_seconds))
        check = check_service_readiness(settings)
    if check.unready_message is not None:
        logger.warning(check.unready_message)
    return check.readiness
