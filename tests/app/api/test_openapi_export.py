import importlib.util
import json
import re
from pathlib import Path

import pytest

from kant4.app.api import export_openapi_document
from kant4.app.api.openapi_export import build_contract_app, build_openapi_text
from kant4.shared_model.version import CONTRACT_VERSION

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_PATH = REPOSITORY_ROOT / "contracts" / "openapi.json"
EXPORT_SCRIPT_PATH = REPOSITORY_ROOT / "scripts" / "export_openapi.py"
EXPORT_COMMAND = "uv run python scripts/export_openapi.py"
CONTRACT_ENDPOINT_COUNT = 3
EXPECTED_QUERY_RESPONSE_CODES = {"200", "400", "422", "500", "502", "503", "504"}
EXPECTED_SESSION_RESPONSE_CODES = {"200", "404", "422", "503"}


def assert_openapi_file_matches_the_code(path: Path) -> None:
    if path.read_text(encoding="utf-8") != build_openapi_text():
        pytest.fail(
            f"{path} 가 코드의 OpenAPI 와 다르다. 다음 명령으로 다시 만든다: "
            f"{EXPORT_COMMAND}",
            pytrace=False,
        )


def test_committed_openapi_file_matches_the_code() -> None:
    assert_openapi_file_matches_the_code(CONTRACT_PATH)


def test_committed_openapi_file_carries_the_contract_version() -> None:
    info = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))["info"]
    assert info["version"] == CONTRACT_VERSION


def test_openapi_check_fails_with_the_export_command_when_the_file_is_stale(
    tmp_path: Path,
) -> None:
    stale_path = tmp_path / "openapi.json"
    stale_path.write_text('{"openapi": "3.1.0"}\n', encoding="utf-8")
    with pytest.raises(pytest.fail.Exception, match=re.escape(EXPORT_COMMAND)):
        assert_openapi_file_matches_the_code(stale_path)


def test_openapi_check_passes_for_a_freshly_exported_file(tmp_path: Path) -> None:
    exported_path = tmp_path / "openapi.json"
    export_openapi_document(exported_path)
    assert_openapi_file_matches_the_code(exported_path)


def test_export_openapi_document_writes_sorted_utf8_json_with_final_newline(
    tmp_path: Path,
) -> None:
    exported_path = tmp_path / "nested" / "openapi.json"
    export_openapi_document(exported_path)
    raw_bytes = exported_path.read_bytes()
    text = raw_bytes.decode("utf-8")
    assert text.endswith("}\n")
    assert b"\r" not in raw_bytes
    assert "질문 한 건에 근거 문서를 붙여 답한다" in text
    canonical_text = (
        json.dumps(json.loads(text), ensure_ascii=False, indent=2, sort_keys=True)
        + "\n"
    )
    assert text == canonical_text


def test_export_openapi_document_needs_no_settings_or_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBEDDING_TRANSPORT", "not-a-transport")
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "missing" / "index"))
    export_openapi_document(tmp_path / "openapi.json")
    assert not (tmp_path / "missing").exists()


def test_openapi_document_lists_only_the_contract_paths() -> None:
    document = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    assert set(document["paths"]) == {"/health", "/userquery", "/session/{session_id}"}


def test_openapi_document_describes_userquery_responses() -> None:
    document = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    post_operation = document["paths"]["/userquery"]["post"]
    assert set(post_operation["responses"]) == EXPECTED_QUERY_RESPONSE_CODES


def test_openapi_document_describes_session_responses() -> None:
    document = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    responses = document["paths"]["/session/{session_id}"]["get"]["responses"]
    assert set(responses) == EXPECTED_SESSION_RESPONSE_CODES
    assert responses["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/SessionInfo"
    }
    assert responses["404"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/ApiError"
    }
    assert responses["503"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/ApiError"
    }


def test_openapi_document_no_longer_calls_the_session_endpoint_a_stub() -> None:
    document = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    summary = document["paths"]["/session/{session_id}"]["get"]["summary"]
    assert "항상 404" not in summary
    assert "구현되지 않아" not in summary


def test_openapi_document_gives_every_endpoint_a_summary() -> None:
    document = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    operations = [
        operation
        for path_item in document["paths"].values()
        for operation in path_item.values()
    ]
    assert len(operations) == CONTRACT_ENDPOINT_COUNT
    assert all(operation["summary"] for operation in operations)


def test_build_contract_app_serves_userquery_and_no_old_query_path() -> None:
    paths = set(build_contract_app().openapi()["paths"])
    assert "/userquery" in paths
    assert "/query" not in paths


def test_export_script_writes_the_contract_file_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = importlib.util.spec_from_file_location("export_openapi", EXPORT_SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.OPENAPI_PATH == CONTRACT_PATH
    monkeypatch.setattr(script, "OPENAPI_PATH", tmp_path / "openapi.json")
    script.export_contract_openapi()
    assert (tmp_path / "openapi.json").read_text(encoding="utf-8") == (
        build_openapi_text()
    )
