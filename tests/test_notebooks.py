from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, cast

import agentic


def test_notebook_code_cells_have_valid_python_syntax() -> None:
    """Every notebook code cell should parse before users open it in Jupyter."""
    failures: list[str] = []

    for path in _notebook_paths():
        cells = _read_cells(path)
        for index, cell in enumerate(cells, start=1):
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            try:
                ast.parse(source)
            except SyntaxError as exc:
                failures.append(f"{path}:{index}:{exc.lineno}: {exc.msg}")

    assert failures == []


def test_notebook_agentic_imports_resolve() -> None:
    """Notebook imports from the local agentic package should stay valid."""
    failures: list[str] = []

    for path in _notebook_paths():
        cells = _read_cells(path)
        for index, cell in enumerate(cells, start=1):
            if cell.get("cell_type") != "code":
                continue
            tree = ast.parse("".join(cell.get("source", [])))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "agentic":
                    for alias in node.names:
                        if alias.name != "*" and not hasattr(agentic, alias.name):
                            failures.append(f"{path}:{index}: missing agentic.{alias.name}")

    assert failures == []


def _notebook_paths() -> list[Path]:
    return sorted(Path("notebooks").rglob("*.ipynb"))


def _read_cells(path: Path) -> list[dict[str, Any]]:
    notebook = cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
    return cast(list[dict[str, Any]], notebook.get("cells", []))
