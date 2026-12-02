import ast
from dataclasses import dataclass
from pathlib import Path

import pytest

PACKAGE_NAME = "kant4"
SOURCE_ROOT = Path(__file__).resolve().parent.parent / "src"
DEMO_FOLDER_NAME = "demo"
EXCLUDED_DEMO_FOLDER_NAME = "node_modules"
RAG_SLOT_PATH_LENGTH = 2
ENTRY_POINT_FOLDER_PARTS = ("app", "cli")
MODULE_ENTRY_FILE_NAME = "__main__.py"
MAIN_MODULE_NAME = "__main__"

ALLOWED_FOLDER_IMPORTS: dict[str, frozenset[str]] = {
    "app": frozenset({"rag", "observability", "finetune", "shared_model", "util"}),
    "rag": frozenset({"model_client", "observability", "shared_model", "util"}),
    "model_client": frozenset({"observability", "shared_model", "util"}),
    "observability": frozenset({"shared_model", "util"}),
    "finetune": frozenset(
        {"rag", "model_client", "observability", "shared_model", "util"}
    ),
    "shared_model": frozenset(),
    "util": frozenset(),
    "demo": frozenset(),
}

ALLOWED_RAG_SLOT_IMPORTS: dict[str, frozenset[str]] = {
    "indexing": frozenset(),
    "retrieval": frozenset({"indexing"}),
    "context": frozenset(),
    "prompting": frozenset(),
    "session": frozenset(),
    "cache": frozenset(),
    "answering": frozenset({"retrieval", "context", "prompting", "session", "cache"}),
    "assembly": frozenset(
        {
            "indexing",
            "retrieval",
            "context",
            "prompting",
            "answering",
            "session",
            "cache",
        }
    ),
}

EXTERNAL_PACKAGE_OWNER_PREFIXES: dict[str, tuple[tuple[str, ...], ...]] = {
    "langfuse": (("observability",),),
    "fastapi": (("app", "api"),),
    "qdrant_client": (("rag", "indexing"),),
    "psycopg": (("rag", "session"),),
    "psycopg_pool": (("rag", "session"),),
    "redis": (("rag", "session"), ("rag", "cache")),
}


@dataclass(frozen=True)
class ImportEdge:
    file_path: Path
    line_number: int
    source_module: str
    target_module: str


def list_python_files(source_root: Path) -> list[Path]:
    demo_root = source_root / PACKAGE_NAME / DEMO_FOLDER_NAME
    return [
        file_path
        for file_path in sorted((source_root / PACKAGE_NAME).rglob("*.py"))
        if demo_root not in file_path.parents
    ]


def convert_file_to_module_name(source_root: Path, file_path: Path) -> str:
    relative_parts = file_path.relative_to(source_root).with_suffix("").parts
    if relative_parts[-1] == "__init__":
        relative_parts = relative_parts[:-1]
    return ".".join(relative_parts)


def resolve_from_import_base(
    node: ast.ImportFrom, source_module: str, is_package: bool
) -> str:
    imported_module = node.module or ""
    if node.level == 0:
        return imported_module
    source_parts = source_module.split(".")
    package_parts = source_parts if is_package else source_parts[:-1]
    kept_count = max(len(package_parts) - (node.level - 1), 0)
    base_parts = package_parts[:kept_count]
    if imported_module:
        base_parts.append(imported_module)
    return ".".join(base_parts)


def check_module_exists(source_root: Path, module_name: str) -> bool:
    module_path = source_root.joinpath(*module_name.split("."))
    module_file = module_path.parent / f"{module_path.name}.py"
    return module_file.is_file() or module_path.is_dir()


def resolve_imported_name(
    source_root: Path, base_module: str, imported_name: str
) -> str:
    if imported_name == "*" or not base_module:
        return base_module or imported_name
    submodule_name = f"{base_module}.{imported_name}"
    if check_module_exists(source_root, submodule_name):
        return submodule_name
    return base_module


def collect_import_targets(
    node: ast.Import | ast.ImportFrom,
    source_root: Path,
    source_module: str,
    is_package: bool,
) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    base_module = resolve_from_import_base(node, source_module, is_package)
    resolved_names = [
        resolve_imported_name(source_root, base_module, alias.name)
        for alias in node.names
    ]
    return [name for name in resolved_names if name]


def collect_file_import_edges(source_root: Path, file_path: Path) -> list[ImportEdge]:
    source_module = convert_file_to_module_name(source_root, file_path)
    is_package = file_path.name == "__init__.py"
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    edges = [
        ImportEdge(file_path, node.lineno, source_module, target_module)
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for target_module in collect_import_targets(
            node, source_root, source_module, is_package
        )
    ]
    return sorted(edges, key=lambda edge: edge.line_number)


def collect_import_edges(source_root: Path) -> list[ImportEdge]:
    edges: list[ImportEdge] = []
    for file_path in list_python_files(source_root):
        edges.extend(collect_file_import_edges(source_root, file_path))
    return edges


def check_internal_module(module_name: str) -> bool:
    return module_name == PACKAGE_NAME or module_name.startswith(f"{PACKAGE_NAME}.")


def split_internal_parts(module_name: str) -> tuple[str, ...]:
    return tuple(module_name.split("."))[1:]


def check_folder_rule_violated(
    source_parts: tuple[str, ...], target_parts: tuple[str, ...]
) -> bool:
    if not target_parts:
        return False
    source_folder = source_parts[0] if source_parts else ""
    target_folder = target_parts[0]
    if source_folder == target_folder:
        return False
    return target_folder not in ALLOWED_FOLDER_IMPORTS.get(source_folder, frozenset())


def find_rag_slot(module_parts: tuple[str, ...]) -> str | None:
    if len(module_parts) >= RAG_SLOT_PATH_LENGTH and module_parts[0] == "rag":
        return module_parts[1]
    return None


def check_rag_slot_rule_violated(
    source_parts: tuple[str, ...], target_parts: tuple[str, ...]
) -> bool:
    source_slot = find_rag_slot(source_parts)
    target_slot = find_rag_slot(target_parts)
    if source_slot is None or target_slot is None or source_slot == target_slot:
        return False
    return target_slot not in ALLOWED_RAG_SLOT_IMPORTS.get(source_slot, frozenset())


def check_external_rule_violated(
    source_parts: tuple[str, ...], target_module: str
) -> bool:
    owner_prefixes = EXTERNAL_PACKAGE_OWNER_PREFIXES.get(target_module.split(".")[0])
    if owner_prefixes is None:
        return False
    return not any(
        source_parts[: len(owner_prefix)] == owner_prefix
        for owner_prefix in owner_prefixes
    )


def check_layer_rule_violated(edge: ImportEdge) -> bool:
    source_parts = split_internal_parts(edge.source_module)
    if not check_internal_module(edge.target_module):
        return check_external_rule_violated(source_parts, edge.target_module)
    target_parts = split_internal_parts(edge.target_module)
    return check_folder_rule_violated(
        source_parts, target_parts
    ) or check_rag_slot_rule_violated(source_parts, target_parts)


def format_violation(source_root: Path, edge: ImportEdge) -> str:
    relative_path = edge.file_path.relative_to(source_root.parent).as_posix()
    return (
        f"{relative_path}:{edge.line_number}  "
        f"{edge.source_module} → {edge.target_module}"
    )


def find_demo_python_violations(source_root: Path) -> list[str]:
    demo_root = source_root / PACKAGE_NAME / DEMO_FOLDER_NAME
    return [
        f"{file_path.relative_to(source_root.parent).as_posix()}:1  "
        f"{convert_file_to_module_name(source_root, file_path)} "
        f"→ demo 에는 파이썬 파일을 둘 수 없다"
        for file_path in sorted(demo_root.rglob("*.py"))
        if EXCLUDED_DEMO_FOLDER_NAME not in file_path.parts
    ]


def check_main_name_guard(node: ast.If) -> bool:
    if not isinstance(node.test, ast.Compare):
        return False
    compared_nodes = [node.test.left, *node.test.comparators]
    has_name_variable = any(
        isinstance(compared_node, ast.Name) and compared_node.id == "__name__"
        for compared_node in compared_nodes
    )
    has_main_literal = any(
        isinstance(compared_node, ast.Constant)
        and compared_node.value == MAIN_MODULE_NAME
        for compared_node in compared_nodes
    )
    return has_name_variable and has_main_literal


def find_entry_point_line_numbers(file_path: Path) -> list[int]:
    if file_path.name == MODULE_ENTRY_FILE_NAME:
        return [1]
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and check_main_name_guard(node)
    )


def check_inside_entry_point_folder(source_root: Path, file_path: Path) -> bool:
    module_parts = split_internal_parts(
        convert_file_to_module_name(source_root, file_path)
    )
    entry_prefix_length = len(ENTRY_POINT_FOLDER_PARTS)
    return module_parts[:entry_prefix_length] == ENTRY_POINT_FOLDER_PARTS


def find_entry_point_violations(source_root: Path) -> list[str]:
    return [
        f"{file_path.relative_to(source_root.parent).as_posix()}:{line_number}  "
        f"{convert_file_to_module_name(source_root, file_path)} "
        f"→ 실행 진입점은 app/cli 에만 둔다"
        for file_path in list_python_files(source_root)
        if not check_inside_entry_point_folder(source_root, file_path)
        for line_number in find_entry_point_line_numbers(file_path)
    ]


def find_layer_violations(source_root: Path) -> list[str]:
    violations = [
        format_violation(source_root, edge)
        for edge in collect_import_edges(source_root)
        if check_layer_rule_violated(edge)
    ]
    return (
        violations
        + find_demo_python_violations(source_root)
        + find_entry_point_violations(source_root)
    )


def assert_no_layer_violations(source_root: Path) -> None:
    violations = find_layer_violations(source_root)
    if violations:
        message = f"계층 규칙 위반 {len(violations)}건\n" + "\n".join(violations)
        pytest.fail(message, pytrace=False)


SKELETON_PACKAGES = (
    "",
    "app",
    "app/api",
    "app/cli",
    "rag",
    "rag/indexing",
    "rag/retrieval",
    "rag/context",
    "rag/prompting",
    "rag/answering",
    "rag/session",
    "rag/cache",
    "model_client",
    "model_client/embedding",
    "observability",
    "shared_model",
    "shared_model/types",
    "util",
    "finetune",
    "finetune/evaluate",
)


def write_module(source_root: Path, relative_path: str, content: str) -> None:
    file_path = source_root / PACKAGE_NAME / relative_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")


def create_skeleton_tree(source_root: Path) -> Path:
    for package_path in SKELETON_PACKAGES:
        write_module(source_root, f"{package_path}/__init__.py".lstrip("/"), "")
    write_module(source_root, "rag/assembly.py", "")
    write_module(source_root, "demo/.gitkeep", "")
    return source_root


FORBIDDEN_IMPORT_CASES = [
    pytest.param(
        "app/api/routes.py",
        "from kant4.model_client.embedding import EmbeddingClient",
        "kant4.app.api.routes → kant4.model_client.embedding",
        id="app-to-model_client",
    ),
    pytest.param(
        "rag/answering/service.py",
        "import kant4.finetune",
        "kant4.rag.answering.service → kant4.finetune",
        id="rag-to-finetune",
    ),
    pytest.param(
        "rag/assembly.py",
        "from kant4.app.api import create_api_app",
        "kant4.rag.assembly → kant4.app.api",
        id="rag-to-app",
    ),
    pytest.param(
        "model_client/embedding/client.py",
        "from kant4.rag.assembly import create_indexer",
        "kant4.model_client.embedding.client → kant4.rag.assembly",
        id="model_client-to-rag",
    ),
    pytest.param(
        "model_client/embedding/client.py",
        "import kant4.app.api",
        "kant4.model_client.embedding.client → kant4.app.api",
        id="model_client-to-app",
    ),
    pytest.param(
        "model_client/embedding/client.py",
        "from kant4.finetune.evaluate import run_evaluation",
        "kant4.model_client.embedding.client → kant4.finetune.evaluate",
        id="model_client-to-finetune",
    ),
    pytest.param(
        "observability/recorder.py",
        "from kant4.rag.answering import AnswerFlow",
        "kant4.observability.recorder → kant4.rag.answering",
        id="observability-to-rag",
    ),
    pytest.param(
        "finetune/evaluate/runner.py",
        "from kant4.app.api import create_api_app",
        "kant4.finetune.evaluate.runner → kant4.app.api",
        id="finetune-to-app",
    ),
    pytest.param(
        "observability/recorder.py",
        "from kant4.model_client.embedding import EmbeddingClient",
        "kant4.observability.recorder → kant4.model_client.embedding",
        id="observability-to-model_client",
    ),
    pytest.param(
        "observability/recorder.py",
        "import kant4.finetune",
        "kant4.observability.recorder → kant4.finetune",
        id="observability-to-finetune",
    ),
    pytest.param(
        "shared_model/types/query.py",
        "from kant4.util.settings import Settings",
        "kant4.shared_model.types.query → kant4.util.settings",
        id="shared_model-to-util",
    ),
    pytest.param(
        "util/settings.py",
        "from kant4.shared_model.types import Chunk",
        "kant4.util.settings → kant4.shared_model.types",
        id="util-to-shared_model",
    ),
    pytest.param(
        "shared_model/interfaces.py",
        "from kant4.rag.answering import AnswerFlow",
        "kant4.shared_model.interfaces → kant4.rag.answering",
        id="shared_model-to-rag",
    ),
    pytest.param(
        "util/settings.py",
        "from kant4.observability import create_trace_recorder",
        "kant4.util.settings → kant4.observability",
        id="util-to-observability",
    ),
    pytest.param(
        "rag/answering/service.py",
        "from kant4 import demo",
        "kant4.rag.answering.service → kant4.demo",
        id="rag-to-demo",
    ),
    pytest.param(
        "extra/helper.py",
        "from kant4.shared_model.types import Chunk",
        "kant4.extra.helper → kant4.shared_model.types",
        id="unknown-folder-as-source",
    ),
    pytest.param(
        "app/api/routes.py",
        "from kant4.extra import helper",
        "kant4.app.api.routes → kant4.extra",
        id="unknown-folder-as-target",
    ),
    pytest.param(
        "rag/answering/service.py",
        "from ..indexing import store",
        "kant4.rag.answering.service → kant4.rag.indexing",
        id="relative-module-import",
    ),
    pytest.param(
        "rag/answering/service.py",
        "from .. import indexing",
        "kant4.rag.answering.service → kant4.rag.indexing",
        id="relative-package-import",
    ),
    pytest.param(
        "rag/answering/__init__.py",
        "from ..indexing import store",
        "kant4.rag.answering → kant4.rag.indexing",
        id="relative-import-in-package-init",
    ),
    pytest.param(
        "model_client/embedding/client.py",
        "from ...rag import assembly",
        "kant4.model_client.embedding.client → kant4.rag.assembly",
        id="relative-import-across-folders",
    ),
    pytest.param(
        "app/cli/main.py",
        "from ...model_client import embedding",
        "kant4.app.cli.main → kant4.model_client.embedding",
        id="relative-app-to-model_client",
    ),
]

FORBIDDEN_RAG_SLOT_CASES = [
    pytest.param(
        "rag/answering/service.py",
        "from kant4.rag.indexing import store",
        "kant4.rag.answering.service → kant4.rag.indexing",
        id="answering-to-indexing",
    ),
    pytest.param(
        "rag/retrieval/search.py",
        "from kant4.rag.answering import flow",
        "kant4.rag.retrieval.search → kant4.rag.answering",
        id="retrieval-to-answering",
    ),
    pytest.param(
        "rag/indexing/store.py",
        "from kant4.rag.retrieval import search",
        "kant4.rag.indexing.store → kant4.rag.retrieval",
        id="indexing-to-retrieval",
    ),
    pytest.param(
        "rag/context/budget.py",
        "from kant4.rag.prompting import templates",
        "kant4.rag.context.budget → kant4.rag.prompting",
        id="context-to-prompting",
    ),
    pytest.param(
        "rag/prompting/templates.py",
        "from kant4.rag.context import budget",
        "kant4.rag.prompting.templates → kant4.rag.context",
        id="prompting-to-context",
    ),
    pytest.param(
        "rag/context/budget.py",
        "import kant4.rag.answering",
        "kant4.rag.context.budget → kant4.rag.answering",
        id="context-to-answering",
    ),
    pytest.param(
        "rag/retrieval/search.py",
        "from kant4.rag.context import budget",
        "kant4.rag.retrieval.search → kant4.rag.context",
        id="retrieval-to-context",
    ),
    pytest.param(
        "rag/retrieval/search.py",
        "from kant4.rag.prompting import templates",
        "kant4.rag.retrieval.search → kant4.rag.prompting",
        id="retrieval-to-prompting",
    ),
    pytest.param(
        "rag/answering/service.py",
        "from kant4.rag import assembly",
        "kant4.rag.answering.service → kant4.rag.assembly",
        id="answering-to-assembly",
    ),
    pytest.param(
        "rag/retrieval/search.py",
        "from kant4.rag import assembly",
        "kant4.rag.retrieval.search → kant4.rag.assembly",
        id="retrieval-to-assembly",
    ),
    pytest.param(
        "rag/indexing/store.py",
        "from ..assembly import create_indexer",
        "kant4.rag.indexing.store → kant4.rag.assembly",
        id="indexing-to-assembly-relative",
    ),
    pytest.param(
        "rag/session/store.py",
        "from kant4.rag.answering import flow",
        "kant4.rag.session.store → kant4.rag.answering",
        id="session-to-answering",
    ),
    pytest.param(
        "rag/cache/store.py",
        "from kant4.rag.answering import flow",
        "kant4.rag.cache.store → kant4.rag.answering",
        id="cache-to-answering",
    ),
    pytest.param(
        "rag/session/store.py",
        "from kant4.rag.cache import store",
        "kant4.rag.session.store → kant4.rag.cache",
        id="session-to-cache",
    ),
    pytest.param(
        "rag/cache/store.py",
        "from kant4.rag.session import store",
        "kant4.rag.cache.store → kant4.rag.session",
        id="cache-to-session",
    ),
    pytest.param(
        "rag/retrieval/search.py",
        "from kant4.rag.session import store",
        "kant4.rag.retrieval.search → kant4.rag.session",
        id="retrieval-to-session",
    ),
    pytest.param(
        "rag/context/budget.py",
        "from kant4.rag.cache import store",
        "kant4.rag.context.budget → kant4.rag.cache",
        id="context-to-cache",
    ),
    pytest.param(
        "rag/indexing/store.py",
        "from kant4.rag.session import store",
        "kant4.rag.indexing.store → kant4.rag.session",
        id="indexing-to-session",
    ),
    pytest.param(
        "rag/prompting/templates.py",
        "import kant4.rag.cache",
        "kant4.rag.prompting.templates → kant4.rag.cache",
        id="prompting-to-cache",
    ),
    pytest.param(
        "rag/session/store.py",
        "from ..indexing import store",
        "kant4.rag.session.store → kant4.rag.indexing",
        id="session-to-indexing-relative",
    ),
    pytest.param(
        "rag/cache/store.py",
        "from kant4.rag import assembly",
        "kant4.rag.cache.store → kant4.rag.assembly",
        id="cache-to-assembly",
    ),
]

FORBIDDEN_EXTERNAL_CASES = [
    pytest.param(
        "rag/answering/service.py",
        "import langfuse",
        "kant4.rag.answering.service → langfuse",
        id="langfuse-in-rag",
    ),
    pytest.param(
        "app/api/routes.py",
        "from langfuse import Langfuse",
        "kant4.app.api.routes → langfuse",
        id="langfuse-in-app",
    ),
    pytest.param(
        "app/cli/main.py",
        "from fastapi import FastAPI",
        "kant4.app.cli.main → fastapi",
        id="fastapi-in-app-cli",
    ),
    pytest.param(
        "app/server.py",
        "import fastapi",
        "kant4.app.server → fastapi",
        id="fastapi-in-app-root",
    ),
    pytest.param(
        "rag/retrieval/search.py",
        "import fastapi.routing",
        "kant4.rag.retrieval.search → fastapi.routing",
        id="fastapi-submodule-in-rag",
    ),
    pytest.param(
        "rag/retrieval/search.py",
        "from qdrant_client import QdrantClient",
        "kant4.rag.retrieval.search → qdrant_client",
        id="qdrant_client-in-rag-retrieval",
    ),
    pytest.param(
        "rag/assembly.py",
        "import qdrant_client",
        "kant4.rag.assembly → qdrant_client",
        id="qdrant_client-in-rag-assembly",
    ),
    pytest.param(
        "rag/cache/store.py",
        "import psycopg",
        "kant4.rag.cache.store → psycopg",
        id="psycopg-in-rag-cache",
    ),
    pytest.param(
        "app/api/routes.py",
        "import psycopg",
        "kant4.app.api.routes → psycopg",
        id="psycopg-in-app-api",
    ),
    pytest.param(
        "rag/cache/store.py",
        "from psycopg_pool import ConnectionPool",
        "kant4.rag.cache.store → psycopg_pool",
        id="psycopg_pool-in-rag-cache",
    ),
    pytest.param(
        "rag/answering/service.py",
        "import redis",
        "kant4.rag.answering.service → redis",
        id="redis-in-rag-answering",
    ),
    pytest.param(
        "rag/indexing/store.py",
        "import redis.asyncio",
        "kant4.rag.indexing.store → redis.asyncio",
        id="redis-submodule-in-rag-indexing",
    ),
    pytest.param(
        "rag/indexing/store.py",
        "from redis.asyncio import Redis",
        "kant4.rag.indexing.store → redis.asyncio",
        id="redis-from-submodule-in-rag-indexing",
    ),
    pytest.param(
        "rag/indexing_extra/store.py",
        "import qdrant_client",
        "kant4.rag.indexing_extra.store → qdrant_client",
        id="qdrant_client-in-rag-indexing-lookalike",
    ),
    pytest.param(
        "rag/cache_extra/store.py",
        "import redis",
        "kant4.rag.cache_extra.store → redis",
        id="redis-in-rag-cache-lookalike",
    ),
    pytest.param(
        "app/apix/routes.py",
        "import fastapi",
        "kant4.app.apix.routes → fastapi",
        id="fastapi-in-app-apix-lookalike",
    ),
]

ALLOWED_IMPORT_CASES = [
    pytest.param(
        "app/api/routes.py",
        "from fastapi import FastAPI\n"
        "from kant4.rag.assembly import create_answer_service\n"
        "from kant4.observability import create_trace_recorder\n"
        "from kant4.shared_model.types import Chunk\n"
        "from kant4.util import settings\n"
        "from kant4.app.cli import main\n",
        id="app-api",
    ),
    pytest.param(
        "app/cli/main.py",
        "from kant4.app.api import routes\n"
        "from kant4.rag.assembly import create_indexer\n",
        id="app-cli",
    ),
    pytest.param(
        "rag/answering/service.py",
        "from kant4.rag.retrieval import search\n"
        "from kant4.rag.context import budget\n"
        "from kant4.rag.prompting import templates\n"
        "from kant4.model_client.embedding import client\n"
        "from kant4.shared_model.interfaces import Retriever\n",
        id="rag-answering",
    ),
    pytest.param(
        "rag/retrieval/search.py",
        "from ..indexing import store\n"
        "from . import ranking\n"
        "from .ranking import sort\n",
        id="rag-retrieval-relative",
    ),
    pytest.param(
        "rag/assembly.py",
        "from kant4.rag.indexing import store\n"
        "from kant4.rag.retrieval import search\n"
        "from kant4.rag.context import budget\n"
        "from kant4.rag.prompting import templates\n"
        "from kant4.rag.answering import service\n"
        "from kant4.model_client.embedding import client\n",
        id="rag-assembly",
    ),
    pytest.param(
        "observability/recorder.py",
        "import langfuse\nfrom kant4.util import settings\n"
        "from kant4.shared_model.types import Chunk\n",
        id="observability-langfuse",
    ),
    pytest.param(
        "model_client/embedding/client.py",
        "from kant4.observability import create_trace_recorder\n"
        "from kant4.model_client import embedding\n",
        id="model_client",
    ),
    pytest.param(
        "app/cli/main.py",
        "from kant4.finetune.evaluate import run_evaluation\n",
        id="app-to-finetune",
    ),
    pytest.param(
        "finetune/evaluate/runner.py",
        "from kant4.rag import assembly\n"
        "from kant4.model_client.embedding import client\n"
        "from kant4.observability import create_trace_recorder\n",
        id="finetune",
    ),
    pytest.param(
        "shared_model/types/query.py",
        "import os\nfrom pydantic import BaseModel\n"
        "from kant4.shared_model.types import index\n",
        id="shared_model-self-and-external",
    ),
    pytest.param(
        "rag/answering/service.py",
        "from kant4.rag.session import store",
        id="answering-to-session",
    ),
    pytest.param(
        "rag/answering/service.py",
        "from kant4.rag.cache import store",
        id="answering-to-cache",
    ),
    pytest.param(
        "rag/assembly.py",
        "from kant4.rag.session import store",
        id="assembly-to-session",
    ),
    pytest.param(
        "rag/assembly.py",
        "from kant4.rag.cache import store",
        id="assembly-to-cache",
    ),
    pytest.param(
        "rag/indexing/store.py",
        "import qdrant_client\nfrom qdrant_client.models import PointStruct\n",
        id="qdrant_client-in-rag-indexing",
    ),
    pytest.param(
        "rag/session/store.py",
        "import psycopg\nfrom psycopg_pool import ConnectionPool\n",
        id="psycopg-in-rag-session",
    ),
    pytest.param(
        "rag/session/cache.py",
        "import redis\n",
        id="redis-in-rag-session",
    ),
    pytest.param(
        "rag/cache/store.py",
        "import redis\nfrom redis.asyncio import Redis\n",
        id="redis-in-rag-cache",
    ),
    pytest.param(
        "rag/answering/service.py",
        "import redis_om\nimport psycopg2\nimport qdrant_client_extra\n",
        id="similar-named-packages-in-rag-answering",
    ),
]


@pytest.mark.parametrize(
    ("source_path", "source_code", "expected_edge"),
    FORBIDDEN_IMPORT_CASES + FORBIDDEN_RAG_SLOT_CASES + FORBIDDEN_EXTERNAL_CASES,
)
def test_reports_forbidden_import(
    tmp_path: Path, source_path: str, source_code: str, expected_edge: str
) -> None:
    source_root = create_skeleton_tree(tmp_path / "src")
    write_module(source_root, source_path, source_code)
    assert find_layer_violations(source_root) == [
        f"src/{PACKAGE_NAME}/{source_path}:1  {expected_edge}"
    ]


@pytest.mark.parametrize(("source_path", "source_code"), ALLOWED_IMPORT_CASES)
def test_accepts_allowed_import(
    tmp_path: Path, source_path: str, source_code: str
) -> None:
    source_root = create_skeleton_tree(tmp_path / "src")
    write_module(source_root, source_path, source_code)
    assert find_layer_violations(source_root) == []


def test_reports_import_inside_function_body(tmp_path: Path) -> None:
    source_root = create_skeleton_tree(tmp_path / "src")
    write_module(
        source_root,
        "util/loader.py",
        "def load_backend() -> None:\n    import langfuse\n",
    )
    assert find_layer_violations(source_root) == [
        "src/kant4/util/loader.py:2  kant4.util.loader → langfuse"
    ]


def test_reports_python_file_in_demo_folder(tmp_path: Path) -> None:
    source_root = create_skeleton_tree(tmp_path / "src")
    write_module(source_root, "demo/server.py", "import os\n")
    violations = find_layer_violations(source_root)
    assert len(violations) == 1
    assert violations[0].startswith("src/kant4/demo/server.py:1  kant4.demo.server")


def test_ignores_python_file_under_demo_node_modules(tmp_path: Path) -> None:
    source_root = create_skeleton_tree(tmp_path / "src")
    write_module(source_root, "demo/node_modules/tool/build.py", "import os\n")
    assert find_layer_violations(source_root) == []


ENTRY_POINT_VIOLATION_CASES = [
    pytest.param(
        "finetune/evaluate/__main__.py",
        "import sys\n",
        "src/kant4/finetune/evaluate/__main__.py:1  "
        "kant4.finetune.evaluate.__main__ → 실행 진입점은 app/cli 에만 둔다",
        id="module-entry-file-in-finetune",
    ),
    pytest.param(
        "finetune/evaluate/runner.py",
        'import sys\n\nif __name__ == "__main__":\n    sys.exit(0)\n',
        "src/kant4/finetune/evaluate/runner.py:3  "
        "kant4.finetune.evaluate.runner → 실행 진입점은 app/cli 에만 둔다",
        id="main-guard-in-finetune",
    ),
    pytest.param(
        "rag/assembly.py",
        'if "__main__" == __name__:\n    pass\n',
        "src/kant4/rag/assembly.py:1  "
        "kant4.rag.assembly → 실행 진입점은 app/cli 에만 둔다",
        id="reversed-main-guard-in-rag",
    ),
    pytest.param(
        "app/api/__main__.py",
        "",
        "src/kant4/app/api/__main__.py:1  "
        "kant4.app.api.__main__ → 실행 진입점은 app/cli 에만 둔다",
        id="module-entry-file-in-app-api",
    ),
    pytest.param(
        "app/cli_extra/runner.py",
        'if __name__ == "__main__":\n    pass\n',
        "src/kant4/app/cli_extra/runner.py:1  "
        "kant4.app.cli_extra.runner → 실행 진입점은 app/cli 에만 둔다",
        id="main-guard-in-app-cli-lookalike",
    ),
]

ALLOWED_ENTRY_POINT_CASES = [
    pytest.param(
        "app/cli/__main__.py",
        'import sys\n\nif __name__ == "__main__":\n    sys.exit(0)\n',
        id="module-entry-file-in-app-cli",
    ),
    pytest.param(
        "app/cli/commands/runner.py",
        'if __name__ == "__main__":\n    pass\n',
        id="main-guard-in-app-cli-subfolder",
    ),
    pytest.param(
        "finetune/evaluate/runner.py",
        'MODULE_NAME = __name__\nif __name__ == "runner":\n    pass\n',
        id="other-name-comparison-in-finetune",
    ),
]


@pytest.mark.parametrize(
    ("source_path", "source_code", "expected_violation"), ENTRY_POINT_VIOLATION_CASES
)
def test_reports_entry_point_outside_app_cli(
    tmp_path: Path, source_path: str, source_code: str, expected_violation: str
) -> None:
    source_root = create_skeleton_tree(tmp_path / "src")
    write_module(source_root, source_path, source_code)
    assert find_layer_violations(source_root) == [expected_violation]


@pytest.mark.parametrize(("source_path", "source_code"), ALLOWED_ENTRY_POINT_CASES)
def test_accepts_entry_point_inside_app_cli(
    tmp_path: Path, source_path: str, source_code: str
) -> None:
    source_root = create_skeleton_tree(tmp_path / "src")
    write_module(source_root, source_path, source_code)
    assert find_layer_violations(source_root) == []


def test_accepts_clean_skeleton_tree(tmp_path: Path) -> None:
    source_root = create_skeleton_tree(tmp_path / "src")
    assert_no_layer_violations(source_root)


def test_fails_after_listing_every_violation(tmp_path: Path) -> None:
    source_root = create_skeleton_tree(tmp_path / "src")
    write_module(
        source_root,
        "app/api/routes.py",
        "import os\nfrom kant4.model_client import embedding\n",
    )
    write_module(
        source_root, "rag/indexing/store.py", "from kant4.rag.answering import flow\n"
    )
    write_module(
        source_root,
        "util/settings.py",
        "from kant4.shared_model import errors\nimport langfuse\n",
    )
    expected_violations = [
        "src/kant4/app/api/routes.py:2  "
        "kant4.app.api.routes → kant4.model_client.embedding",
        "src/kant4/rag/indexing/store.py:1  "
        "kant4.rag.indexing.store → kant4.rag.answering",
        "src/kant4/util/settings.py:1  kant4.util.settings → kant4.shared_model",
        "src/kant4/util/settings.py:2  kant4.util.settings → langfuse",
    ]
    assert find_layer_violations(source_root) == expected_violations
    with pytest.raises(pytest.fail.Exception) as raised:
        assert_no_layer_violations(source_root)
    for violation in expected_violations:
        assert violation in str(raised.value)


def test_source_tree_follows_layer_rules() -> None:
    assert_no_layer_violations(SOURCE_ROOT)


def test_source_tree_keeps_entry_points_in_app_cli() -> None:
    assert find_entry_point_violations(SOURCE_ROOT) == []


def test_demo_folder_has_no_python_files() -> None:
    assert find_demo_python_violations(SOURCE_ROOT) == []
