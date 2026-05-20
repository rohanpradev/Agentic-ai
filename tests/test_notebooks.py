from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, cast

import nbformat

import agentic

MOJIBAKE_MARKERS = (
    "\ufeff",
    "\ufffd",
    "\u00e2",
    "\u00c2",
    "\u00c3",
)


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
                ast.parse(_wrap_notebook_cell(source))
            except SyntaxError as exc:
                failures.append(f"{path}:{index}:{exc.lineno}: {exc.msg}")

    assert failures == []


def test_notebooks_have_valid_schema_and_no_bom() -> None:
    """Notebook files should be valid nbformat JSON without UTF-8 BOMs."""
    failures: list[str] = []

    for path in _notebook_paths():
        raw = path.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            failures.append(f"{path}: has UTF-8 BOM")
            continue
        try:
            notebook = nbformat.reads(raw.decode("utf-8"), as_version=4)  # type: ignore[no-untyped-call]
            nbformat.validate(notebook)
        except Exception as exc:
            failures.append(f"{path}: invalid notebook schema: {exc}")

    assert failures == []


def test_notebook_source_text_has_no_encoding_artifacts() -> None:
    """Notebook source should not contain mojibake or non-ASCII Markdown."""
    failures: list[str] = []

    for path in _notebook_paths():
        for index, cell in enumerate(_read_cells(path), start=1):
            source = "".join(cell.get("source", []))
            if any(marker in source for marker in MOJIBAKE_MARKERS):
                failures.append(f"{path}:{index}: contains mojibake marker")
            if cell.get("cell_type") == "markdown" and any(ord(char) > 127 for char in source):
                failures.append(f"{path}:{index}: markdown contains non-ASCII text")

    assert failures == []


def test_notebook_local_markdown_links_resolve() -> None:
    """Relative notebook links should point at files that exist."""
    failures: list[str] = []
    root = Path.cwd()

    for path in _notebook_paths():
        for index, cell in enumerate(_read_cells(path), start=1):
            if cell.get("cell_type") != "markdown":
                continue
            source = "".join(cell.get("source", []))
            for href in re.findall(r"\[[^\]]+\]\(([^)]+)\)", source):
                if re.match(r"^(https?:|mailto:|#)", href):
                    continue
                clean_href = href.split("#", 1)[0]
                if not clean_href:
                    continue
                target = (
                    root / clean_href.lstrip("/")
                    if clean_href.startswith("/")
                    else path.parent / clean_href
                )
                if not target.exists():
                    failures.append(f"{path}:{index}: missing link target {href}")

    assert failures == []


def test_notebook_agentic_imports_resolve() -> None:
    """Notebook imports from the local agentic package should stay valid."""
    failures: list[str] = []

    for path in _notebook_paths():
        cells = _read_cells(path)
        for index, cell in enumerate(cells, start=1):
            if cell.get("cell_type") != "code":
                continue
            tree = ast.parse(_wrap_notebook_cell("".join(cell.get("source", []))))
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


def _wrap_notebook_cell(source: str) -> str:
    """Wrap notebook code so top-level await parses during static checks."""
    return "async def __notebook_cell__():\n" + "".join(
        f"    {line}" for line in source.splitlines(keepends=True)
    )
