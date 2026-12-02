import asyncio
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from functools import partial

from fastapi import FastAPI

from kant4.app.api.readiness import ServiceReadiness, inspect_service_readiness
from kant4.app.api.routers.health import build_health_router
from kant4.app.api.routers.session import build_session_router
from kant4.app.api.routers.user_query import build_user_query_router
from kant4.app.api.shutdown import release_service_resources
from kant4.app.api.user_query_handler import UserQueryHandler
from kant4.app.request_context import RequestContextFactory
from kant4.observability import create_trace_recorder
from kant4.rag.assembly import create_session_service
from kant4.shared_model.interfaces import SessionService
from kant4.shared_model.version import CONTRACT_VERSION
from kant4.util import Settings, configure_logging, load_settings

API_TITLE = "KANT 4 RAG API"


def release_nothing() -> None:
    return None


def build_lifespan(
    release_resources: Callable[[], None],
) -> Callable[[FastAPI], AbstractAsyncContextManager[None]]:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        try:
            yield
        finally:
            await asyncio.to_thread(release_resources)

    return lifespan


def assemble_api_app(
    readiness: ServiceReadiness,
    context_factory: RequestContextFactory,
    session_service: SessionService,
    release_resources: Callable[[], None] = release_nothing,
) -> FastAPI:
    app = FastAPI(
        title=API_TITLE,
        version=CONTRACT_VERSION,
        lifespan=build_lifespan(release_resources),
    )
    app.include_router(build_health_router(readiness))
    app.include_router(
        build_user_query_router(UserQueryHandler(readiness, context_factory))
    )
    app.include_router(build_session_router(session_service))
    return app


def create_api_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = load_settings() if settings is None else settings
    configure_logging(resolved_settings)
    return assemble_api_app(
        inspect_service_readiness(resolved_settings),
        RequestContextFactory(create_trace_recorder(resolved_settings)),
        create_session_service(resolved_settings),
        partial(release_service_resources, resolved_settings),
    )
