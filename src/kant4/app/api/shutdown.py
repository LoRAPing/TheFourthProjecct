import logging
from collections.abc import Callable
from functools import partial

from kant4.observability import clear_trace_recorder_cache, flush_trace_recorder
from kant4.rag.assembly import close_rag_resources
from kant4.util import Settings

logger = logging.getLogger(__name__)


def build_release_steps(
    settings: Settings,
) -> tuple[tuple[str, Callable[[], None]], ...]:
    return (
        ("flush_trace_recorder", partial(flush_trace_recorder, settings)),
        ("clear_trace_recorder_cache", clear_trace_recorder_cache),
        ("close_rag_resources", close_rag_resources),
    )


def release_service_resources(settings: Settings) -> None:
    for action, release_step in build_release_steps(settings):
        try:
            release_step()
        except Exception as error:
            logger.exception(
                "종료 정리 실패 action=%s error=%s", action, type(error).__name__
            )
        else:
            logger.info("종료 정리 완료 action=%s", action)
