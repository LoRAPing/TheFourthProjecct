from fastapi import APIRouter

from kant4.app.api.paths import PATH_HEALTH
from kant4.app.api.readiness import ServiceReadiness
from kant4.shared_model.types import HealthResponse


def build_health_response(readiness: ServiceReadiness) -> HealthResponse:
    services = readiness.services
    if services is None:
        return HealthResponse(index_ready=False, index_name=readiness.index_name)
    return HealthResponse(
        index_ready=True,
        index_name=services.manifest.index_name,
        embedder_id=services.manifest.embedder_id,
        supported_modes=list(services.retriever.supported_modes),
    )


def build_health_router(readiness: ServiceReadiness) -> APIRouter:
    router = APIRouter()

    @router.get(
        PATH_HEALTH,
        response_model=HealthResponse,
        summary="서버와 색인의 준비 상태를 확인한다",
    )
    async def report_health() -> HealthResponse:
        return build_health_response(readiness)

    return router
