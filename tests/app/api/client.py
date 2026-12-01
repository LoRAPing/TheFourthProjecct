from collections.abc import Mapping

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient


class ApiTestClient:
    def __init__(self, app: FastAPI) -> None:
        self._client = TestClient(app)

    def get(
        self, url: str, params: Mapping[str, str | int] | None = None
    ) -> httpx.Response:
        return httpx.Client.get(self._client, url, params=params)

    def post(self, url: str, body: Mapping[str, str | int | None]) -> httpx.Response:
        return httpx.Client.post(self._client, url, json=body)
