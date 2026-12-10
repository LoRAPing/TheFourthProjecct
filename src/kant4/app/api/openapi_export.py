import json
from pathlib import Path

from fastapi import FastAPI

from kant4.app.api.factory import assemble_api_app
from kant4.app.api.readiness import build_unready_readiness
from kant4.app.request_context import RequestContextFactory
from kant4.observability import NoopTraceRecorder
from kant4.rag.assembly import create_session_service
from kant4.util import Settings

OPENAPI_INDENT = 2
OPENAPI_ENCODING = "utf-8"


def build_contract_app() -> FastAPI:
    settings = Settings()
    return assemble_api_app(
        build_unready_readiness(settings),
        RequestContextFactory(NoopTraceRecorder()),
        create_session_service(settings),
    )


def build_openapi_text() -> str:
    document = build_contract_app().openapi()
    return (
        json.dumps(document, ensure_ascii=False, indent=OPENAPI_INDENT, sort_keys=True)
        + "\n"
    )


def export_openapi_document(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_openapi_text(), encoding=OPENAPI_ENCODING, newline="\n")
