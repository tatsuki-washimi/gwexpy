import ast
import json
import re
from pathlib import Path
from textwrap import indent

import pytest

ROOT = Path(__file__).resolve().parents[2]
PUBLIC_DOC_SUFFIXES = {".ipynb", ".md", ".rst"}
PUBLIC_DOC_LINK_RE = re.compile(r"\]\(([^)]+\.(?:md|rst)(?:#[^)]*)?)\)")
MARKDOWN_INLINE_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+[^)]*)?\)")
MARKDOWN_REFERENCE_LINK_RE = re.compile(r"^\[[^\]]+\]:\s*(\S+)", re.MULTILINE)
HTML_LINK_ATTR_RE = re.compile(r"""\b(?:href|src)=["']([^"']+)["']""")
RST_INLINE_LINK_RE = re.compile(r"`[^`<]*<([^>]+)>`_{1,2}")
RST_ROLE_LINK_RE = re.compile(r":[a-zA-Z0-9_-]+:`[^`<]*<([^>]+)>`")
MYST_ROLE_LINK_RE = re.compile(r"\{[a-zA-Z0-9_-]+\}`([^`]+)`")
RST_HYPERLINK_TARGET_RE = re.compile(r"^\s*\.\.\s+_[^:]+:\s*(\S+)", re.MULTILINE)
RST_DIRECTIVE_TARGET_RE = re.compile(
    r"^\s*\.\.\s+(?:image|figure|include|literalinclude)::\s*(\S+)",
    re.MULTILINE,
)
MARKDOWN_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
EXPLICIT_TARGET_RE = re.compile(r"<([^>]+)>")


def _read_notebook(relative_path: str) -> dict:
    path = ROOT / relative_path
    if not path.exists() and "/ja/" in relative_path:
        path = ROOT / relative_path.replace("/ja/", "/en/", 1)
    return json.loads(path.read_text())


def _cell_source(cell: dict) -> str:
    source = cell.get("source", [])
    if isinstance(source, list):
        return "".join(source)
    return str(source)


def _iter_public_doc_texts():
    for path in sorted((ROOT / "docs" / "web").rglob("*")):
        if path.is_file() and path.suffix in PUBLIC_DOC_SUFFIXES:
            yield path, path.read_text(encoding="utf-8")


def _iter_public_doc_link_targets(path: Path, text: str):
    if path.suffix == ".ipynb":
        notebook = json.loads(text)
        for cell in notebook.get("cells", []):
            if cell.get("cell_type") == "markdown":
                yield from _iter_text_link_targets(_cell_source(cell))
        return

    yield from _iter_text_link_targets(text)


def _strip_fenced_code_blocks(text: str) -> str:
    lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in text.splitlines():
        fence_match = MARKDOWN_FENCE_RE.match(line)
        if fence_match and not in_fence:
            in_fence = True
            fence = fence_match.group(1)
            fence_char = fence[0]
            fence_len = len(fence)
            continue
        if in_fence:
            if (
                fence_match
                and fence_match.group(1)[0] == fence_char
                and len(fence_match.group(1)) >= fence_len
            ):
                in_fence = False
                fence_char = ""
                fence_len = 0
            continue
        lines.append(line)

    return "\n".join(lines)


def _normalize_link_target(target: str) -> str:
    explicit_target = EXPLICIT_TARGET_RE.search(target)
    if explicit_target:
        return explicit_target.group(1)
    return target


def _iter_text_link_targets(text: str):
    text = _strip_fenced_code_blocks(text)
    for pattern in (
        MARKDOWN_INLINE_LINK_RE,
        MARKDOWN_REFERENCE_LINK_RE,
        HTML_LINK_ATTR_RE,
        RST_INLINE_LINK_RE,
        RST_ROLE_LINK_RE,
        MYST_ROLE_LINK_RE,
        RST_HYPERLINK_TARGET_RE,
        RST_DIRECTIVE_TARGET_RE,
    ):
        for match in pattern.finditer(text):
            yield _normalize_link_target(match.group(1))


def test_interop_autosummary_uses_currentmodule_short_names():
    for rel in (
        "docs/web/en/reference/api/interop.rst",
        "docs/web/ja/reference/api/interop.rst",
    ):
        text = (ROOT / rel).read_text()
        assert "gwexpy.interop." not in text


def test_public_docs_do_not_link_internal_artifacts():
    forbidden_tokens = (
        "docs_internal/",
        "docs/developers/",
        "docs/superpowers/",
        ".agent/",
        ".harness/",
    )
    offenders = [
        f"{path.relative_to(ROOT)} -> {target}"
        for path, text in _iter_public_doc_texts()
        for target in _iter_public_doc_link_targets(path, text)
        if any(token in target for token in forbidden_tokens)
    ]

    assert not offenders, "Internal artifact links found:\n" + "\n".join(offenders)


def test_public_doc_internal_artifact_scan_strips_fenced_code_blocks():
    text = "\n".join(
        (
            "Mention docs/developers/ as prose, not as a link target.",
            "````python",
            "[example](../../docs_internal/report.md)",
            "```",
            "[still code](../../docs_internal/too-short-close.md)",
            "````",
            "~~~",
            "{doc}`code <../../docs/developers/code.md>`",
            "~~~",
        )
    )

    targets = list(_iter_text_link_targets(text))

    assert targets == []


def test_public_doc_internal_artifact_scan_reads_link_targets():
    text = "\n".join(
        (
            "[markdown](../../docs_internal/report.md)",
            "`rst link <../../docs/developers/plan.md>`_",
            ":download:`agent notes <../../.agent/notes.md>`",
            "{doc}`harness docs <../../.harness/README.md>`",
            "{doc}`../../docs/superpowers/index.md`",
        )
    )

    targets = list(_iter_text_link_targets(text))

    assert "../../docs_internal/report.md" in targets
    assert "../../docs/developers/plan.md" in targets
    assert "../../.agent/notes.md" in targets
    assert "../../.harness/README.md" in targets
    assert "../../docs/superpowers/index.md" in targets


def test_public_docs_do_not_reference_internal_api_mapping():
    offenders = [
        str(path.relative_to(ROOT))
        for path, text in _iter_public_doc_texts()
        if "API_MAPPING.md" in text
    ]

    assert not offenders, "Internal API_MAPPING.md references found:\n" + "\n".join(
        offenders
    )


def test_public_docs_relative_markdown_links_exist():
    offenders: list[str] = []

    for path, text in _iter_public_doc_texts():
        for match in PUBLIC_DOC_LINK_RE.finditer(text):
            raw_target = match.group(1)
            target = raw_target.split("#", 1)[0]
            if "://" in target or target.startswith(("#", "mailto:")):
                continue
            resolved = (path.parent / target).resolve()
            try:
                resolved.relative_to((ROOT / "docs" / "web").resolve())
            except ValueError:
                continue
            if not resolved.is_file():
                offenders.append(f"{path.relative_to(ROOT)} -> {raw_target}")

    assert not offenders, "Broken public docs links found:\n" + "\n".join(offenders)


def test_io_format_guides_do_not_start_sections_with_transition():
    for rel in (
        "docs/web/en/user_guide/io_formats.md",
        "docs/web/ja/user_guide/io_formats.md",
    ):
        lines = [line.rstrip() for line in (ROOT / rel).read_text().splitlines()]
        assert lines[3] != "---"


def test_time_frequency_comparison_notebook_has_no_transition_only_markdown_cells():
    nb = _read_notebook(
        "docs/web/en/user_guide/tutorials/time_frequency_analysis_comparison.ipynb"
    )
    markdown_cells = [
        _cell_source(cell)
        for cell in nb["cells"]
        if cell.get("cell_type") == "markdown"
    ]
    assert all(
        text.strip() != "---" and not text.strip().startswith("---\n")
        for text in markdown_cells
    )


def _segment_setup_operation(node: ast.AST) -> str | None:
    match node:
        case ast.Assign(targets=[ast.Name(id="segs")]):
            return "segs"
        case ast.Assign(
            targets=[ast.Name(id="st")],
            value=ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id="SegmentTable"), attr="from_segments"
                )
            ),
        ):
            return "st"
        case ast.Expr(
            value=ast.Call(
                func=ast.Attribute(value=ast.Name(id="st"), attr="add_series_column")
            )
        ):
            return "st.add_series_column"
    return None


def _assert_segment_setup(cell: ast.Module) -> None:
    # The legacy warning context runs at cell scope. Unwrap only that level
    # of nesting, leaving function bodies and control flow outside the check.
    allowed = set(cell.body)
    for statement in cell.body:
        if isinstance(statement, ast.With):
            allowed.update(statement.body)

    operations = set()
    for node in ast.walk(cell):
        operation = _segment_setup_operation(node)
        if operation is not None:
            assert node in allowed, f"{operation} is nested at line {node.lineno}"
            operations.add(operation)

    missing = {"segs", "st", "st.add_series_column"} - operations
    assert not missing, f"Missing segment setup: {', '.join(sorted(missing))}"


def test_segment_tutorial_setup_cells_define_segment_table_at_top_level():
    for rel in (
        "docs/web/en/user_guide/tutorials/segment_visualization.ipynb",
        "docs/web/ja/user_guide/tutorials/segment_visualization.ipynb",
        "docs/web/en/user_guide/tutorials/segment_asd_pipeline.ipynb",
        "docs/web/ja/user_guide/tutorials/segment_asd_pipeline.ipynb",
    ):
        nb = _read_notebook(rel)
        setup_cells = []
        for cell in nb["cells"]:
            source = _cell_source(cell)
            # Unrelated cells can contain IPython syntax such as %pip.
            if cell.get("cell_type") != "code" or "from_segments" not in source:
                continue
            tree = ast.parse(source, filename=rel)
            if any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "SegmentTable"
                and node.func.attr == "from_segments"
                for node in ast.walk(tree)
            ):
                setup_cells.append(tree)
        assert len(setup_cells) == 1, rel
        _assert_segment_setup(setup_cells[0])


_SEGMENT_SETUP = (
    "segs = []\nst = SegmentTable.from_segments(segs)\nst.add_series_column('raw')\n"
)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        pytest.param(
            "def setup():\n" + indent(_SEGMENT_SETUP, "    "),
            "is nested",
            id="function",
        ),
        pytest.param(
            "if enabled:\n" + indent(_SEGMENT_SETUP, "    "),
            "is nested",
            id="if",
        ),
        pytest.param(
            "try:\n" + indent(_SEGMENT_SETUP, "    ") + "except Exception:\n    pass\n",
            "is nested",
            id="try",
        ),
        pytest.param(
            _SEGMENT_SETUP.replace("segs = []\n", ""),
            "Missing segment setup: segs",
            id="missing-segs",
        ),
        pytest.param(
            _SEGMENT_SETUP.replace("st = SegmentTable", "table = SegmentTable"),
            r"(?m)^Missing segment setup: st$",
            id="missing-st",
        ),
        pytest.param(
            _SEGMENT_SETUP.replace("st.add_series_column('raw')\n", ""),
            r"Missing segment setup: st\.add_series_column",
            id="missing-add-series-column",
        ),
    ],
)
def test_segment_setup_rejects_nested_or_missing_operations(source, message):
    with pytest.raises(AssertionError, match=message):
        _assert_segment_setup(ast.parse(source))
