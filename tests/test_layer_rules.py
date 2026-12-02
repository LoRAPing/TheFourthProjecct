import ast
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"

ALLOWED_LAYER_IMPORTS: dict[str, frozenset[str]] = {
    "app": frozenset({"rag", "observability", "shared", "util"}),
    "demo": frozenset({"util"}),
    "rag": frozenset({"model_client", "observability", "shared", "util"}),
    "model_client": frozenset({"observability", "shared", "util"}),
    "observability": frozenset({"shared", "util"}),
    "shared": frozenset(),
    "util": frozenset(),
    "finetune": frozenset({"rag", "model_client", "observability", "shared", "util"}),
}

EXTERNAL_PACKAGE_OWNERS: dict[str, tuple[str, ...]] = {
    "langfuse": ("observability",),
    "fastapi": ("app", "api"),
}


def list_absolute_import_targets(node: ast.Import | ast.ImportFrom) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if node.level == 0 and node.module:
        return [node.module]
    return []


def describe_import_violations(
    module_parts: tuple[str, ...], node: ast.Import | ast.ImportFrom
) -> list[str]:
    source_layer = module_parts[0]
    if isinstance(node, ast.ImportFrom) and node.level > len(module_parts) - 1:
        return [f"{source_layer} → 층 밖으로 나가는 상대 import (level {node.level})"]
    violations = []
    for target in list_absolute_import_targets(node):
        target_root = target.split(".")[0]
        if (
            target_root in ALLOWED_LAYER_IMPORTS
            and target_root != source_layer
            and target_root not in ALLOWED_LAYER_IMPORTS[source_layer]
        ):
            violations.append(f"{source_layer} → {target}")
        owner_parts = EXTERNAL_PACKAGE_OWNERS.get(target_root)
        if owner_parts and module_parts[: len(owner_parts)] != owner_parts:
            violations.append(f"{'/'.join(module_parts[:-1])} → {target}")
    return violations


def collect_layer_violations(source_root: Path) -> list[str]:
    violations = []
    for source_path in sorted(source_root.rglob("*.py")):
        relative_path = source_path.relative_to(source_root)
        module_parts = relative_path.with_suffix("").parts
        if len(module_parts) < 2 or module_parts[0] not in ALLOWED_LAYER_IMPORTS:
            violations.append(f"{relative_path.as_posix()}:1  층을 알 수 없는 파일")
            continue
        syntax_tree = ast.parse(source_path.read_text(encoding="utf-8"))
        for node in ast.walk(syntax_tree):
            if isinstance(node, ast.Import | ast.ImportFrom):
                violations.extend(
                    f"{relative_path.as_posix()}:{node.lineno}  {violation}"
                    for violation in describe_import_violations(module_parts, node)
                )
    return violations


def test_source_imports_follow_layer_rules():
    violations = collect_layer_violations(SOURCE_ROOT)

    assert not violations, "의존 방향 위반:\n" + "\n".join(violations)


def test_collect_layer_violations_reports_every_broken_rule(tmp_path):
    sources = {
        "finetune/train/allowed.py": "from rag.prompts import X\nfrom .sibling import Y\n",
        "rag/broken.py": "import json\nfrom finetune.train import settings\nimport langfuse\n",
        "app/cli/broken.py": "from model_client import client\nfrom fastapi import FastAPI\n",
        "app/api/router.py": "from fastapi import APIRouter\nfrom rag import prompts\n",
        "shared/broken.py": "from ... import outside\n",
        "loose.py": "",
    }
    for relative_name, source_text in sources.items():
        (tmp_path / relative_name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative_name).write_text(source_text, encoding="utf-8")

    assert collect_layer_violations(tmp_path) == [
        "app/cli/broken.py:1  app → model_client",
        "app/cli/broken.py:2  app/cli → fastapi",
        "loose.py:1  층을 알 수 없는 파일",
        "rag/broken.py:2  rag → finetune.train",
        "rag/broken.py:3  rag → langfuse",
        "shared/broken.py:1  shared → 층 밖으로 나가는 상대 import (level 3)",
    ]
