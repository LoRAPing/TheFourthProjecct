from collections.abc import Mapping
from typing import Protocol, cast

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import JsonValue


class ApiResponse(Protocol):
    @property
    def status_code(self) -> int: ...

    @property
    def text(self) -> str: ...

    def json(self) -> dict[str, JsonValue]: ...


class ApiRequestSender(Protocol):
    def get(
        self, url: str, params: Mapping[str, str | int] | None = None
    ) -> ApiResponse: ...

    def post(self, url: str, json: Mapping[str, str | int | None]) -> ApiResponse: ...


def adapt_test_client(client: TestClient) -> ApiRequestSender:
    return cast(ApiRequestSender, client)


class ApiTestClient:
    def __init__(self, app: FastAPI) -> None:
        self._sender = adapt_test_client(TestClient(app))

    def get(
        self, url: str, params: Mapping[str, str | int] | None = None
    ) -> ApiResponse:
        return self._sender.get(url, params=params)

    def post(self, url: str, body: Mapping[str, str | int | None]) -> ApiResponse:
        return self._sender.post(url, json=body)
