from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_script_module():
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "check_release_metadata.py"
    )
    spec = importlib.util.spec_from_file_location("check_release_metadata", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cff_version_parser_does_not_consume_following_fields(
    tmp_path: Path, monkeypatch
):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)
    Path("CITATION.cff").write_text(
        "\n".join(
            [
                "cff-version: 1.2.0",
                "title: GWexpy",
                "version: 0.1.1",
                "date-released: 2026-04-28",
                "url: https://example.invalid/gwexpy",
            ]
        ),
        encoding="utf-8",
    )

    assert module.get_version_from_cff() == "0.1.1"


def test_cff_version_parser_handles_quoted_values(tmp_path: Path, monkeypatch):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)

    Path("CITATION.cff").write_text("version: '0.2.0'\n", encoding="utf-8")
    assert module.get_version_from_cff() == "0.2.0"

    Path("CITATION.cff").write_text('version: "0.3.0"\n', encoding="utf-8")
    assert module.get_version_from_cff() == "0.3.0"


def test_cff_version_parser_handles_quoted_version_key(tmp_path: Path, monkeypatch):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)

    Path("CITATION.cff").write_text('"version": 1.2.3\n', encoding="utf-8")

    assert module.get_version_from_cff() == "1.2.3"


def test_cff_version_parser_rejects_quoted_value_with_trailing_junk(
    tmp_path: Path, monkeypatch, capsys
):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)
    Path("CITATION.cff").write_text(
        'version: "0.1.1" junk\n',
        encoding="utf-8",
    )

    assert module.get_version_from_cff() == ""
    assert "trailing content after quoted value" in capsys.readouterr().out


def test_cff_version_parser_handles_unquoted_inline_comment(
    tmp_path: Path, monkeypatch
):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)
    Path("CITATION.cff").write_text(
        "version: 0.4.0  # planned release\n",
        encoding="utf-8",
    )

    assert module.get_version_from_cff() == "0.4.0"


def test_cff_version_parser_ignores_nested_version(tmp_path: Path, monkeypatch):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)
    Path("CITATION.cff").write_text(
        "\n".join(
            [
                "preferred-citation:",
                "  version: 9.9.9",
                "version: 0.5.0",
            ]
        ),
        encoding="utf-8",
    )

    assert module.get_version_from_cff() == "0.5.0"


def test_cff_version_parser_accepts_space_before_colon(tmp_path: Path, monkeypatch):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)
    Path("CITATION.cff").write_text("version : 9.9.9\n", encoding="utf-8")

    assert module.get_version_from_cff() == "9.9.9"


def test_cff_version_parser_accepts_top_level_indented_version(
    tmp_path: Path, monkeypatch
):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)
    Path("CITATION.cff").write_text(
        "\n".join(
            [
                "  cff-version: 1.2.0",
                "  title: GWexpy",
                "  version: 1.2.3",
                "  preferred-citation:",
                "    version: 9.9.9",
            ]
        ),
        encoding="utf-8",
    )

    assert module.get_version_from_cff() == "1.2.3"


def test_cff_version_parser_accepts_document_start_and_indented_root_keys(
    tmp_path: Path, monkeypatch
):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)
    Path("CITATION.cff").write_text(
        "\n".join(
            [
                "---",
                "  cff-version: 1.2.0",
                "  title: GWexpy",
                '  "version": 1.2.3',
                "  preferred-citation:",
                "    version: 9.9.9",
            ]
        ),
        encoding="utf-8",
    )

    assert module.get_version_from_cff() == "1.2.3"


def test_cff_version_missing_file_errors_and_returns_empty(
    tmp_path: Path, monkeypatch, capsys
):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)

    assert module.get_version_from_cff() == ""
    assert "Error: CITATION.cff not found" in capsys.readouterr().out


def test_cff_version_parser_rejects_comment_only_value(
    tmp_path: Path, monkeypatch, capsys
):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)
    Path("CITATION.cff").write_text("version: # missing\n", encoding="utf-8")

    assert module.get_version_from_cff() == ""
    assert "empty value" in capsys.readouterr().out


def test_cff_version_parser_rejects_quoted_empty_value(
    tmp_path: Path, monkeypatch, capsys
):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)
    Path("CITATION.cff").write_text('version: ""\n', encoding="utf-8")

    assert module.get_version_from_cff() == ""
    assert "empty value" in capsys.readouterr().out


def test_cff_version_parser_rejects_unterminated_quote(
    tmp_path: Path, monkeypatch, capsys
):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)
    Path("CITATION.cff").write_text('version: "0.1.1\n', encoding="utf-8")

    assert module.get_version_from_cff() == ""
    assert "unterminated quote" in capsys.readouterr().out


def test_main_fails_when_cff_version_is_malformed(tmp_path: Path, monkeypatch, capsys):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)

    Path("gwexpy").mkdir()
    Path("gwexpy/_version.py").write_text(
        '__version__ = "0.1.1"\n',
        encoding="utf-8",
    )
    Path("CITATION.cff").write_text("version: # missing\n", encoding="utf-8")
    Path(".zenodo.json").write_text(
        json.dumps({"version": "0.1.1", "publication_date": "2026-04-28"}),
        encoding="utf-8",
    )
    Path("CHANGELOG.md").write_text("## [0.1.1] - 2026-04-28\n", encoding="utf-8")

    try:
        module.main()
    except SystemExit as exc:
        assert exc.code == 1
    else:
        raise AssertionError("malformed CITATION.cff version should fail")

    output = capsys.readouterr().out
    assert "Malformed CITATION.cff version" in output
    assert "Version mismatch in CITATION.cff" in output


def test_main_fails_when_cff_version_has_quoted_trailing_junk(
    tmp_path: Path, monkeypatch, capsys
):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)

    Path("gwexpy").mkdir()
    Path("gwexpy/_version.py").write_text(
        '__version__ = "0.1.1"\n',
        encoding="utf-8",
    )
    Path("CITATION.cff").write_text(
        'version: "0.1.1" junk\n',
        encoding="utf-8",
    )
    Path(".zenodo.json").write_text(
        json.dumps({"version": "0.1.1", "publication_date": "2026-04-28"}),
        encoding="utf-8",
    )
    Path("CHANGELOG.md").write_text("## [0.1.1] - 2026-04-28\n", encoding="utf-8")

    try:
        module.main()
    except SystemExit as exc:
        assert exc.code == 1
    else:
        raise AssertionError("quoted CITATION.cff junk should fail")

    output = capsys.readouterr().out
    assert "Malformed CITATION.cff version" in output
    assert "Version mismatch in CITATION.cff" in output


def test_main_passes_when_release_metadata_matches(tmp_path: Path, monkeypatch, capsys):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)

    Path("gwexpy").mkdir()
    Path("gwexpy/_version.py").write_text(
        '__version__ = "0.6.0"\n',
        encoding="utf-8",
    )
    Path("CITATION.cff").write_text(
        "\n".join(
            [
                "cff-version: 1.2.0",
                "version: 0.6.0 # metadata checker smoke",
                "date-released: 2026-04-28",
                "url: https://example.invalid/gwexpy",
            ]
        ),
        encoding="utf-8",
    )
    Path(".zenodo.json").write_text(
        json.dumps({"version": "0.6.0", "publication_date": "2026-04-28"}),
        encoding="utf-8",
    )
    Path("CHANGELOG.md").write_text(
        "# Changelog\n\n## [0.6.0] - 2026-04-28\n\n- Release metadata check.\n",
        encoding="utf-8",
    )

    module.main()

    assert "Release metadata validation passed!" in capsys.readouterr().out


def test_main_passes_with_yaml_spacing_variants(tmp_path: Path, monkeypatch, capsys):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)

    Path("gwexpy").mkdir()
    Path("gwexpy/_version.py").write_text(
        '__version__ = "9.9.9"\n',
        encoding="utf-8",
    )
    Path("CITATION.cff").write_text(
        "\n".join(
            [
                "  cff-version: 1.2.0",
                "  title: GWexpy",
                "  version : 9.9.9",
                "  date-released: 2026-04-28",
                "  preferred-citation:",
                "    version: 0.0.1",
            ]
        ),
        encoding="utf-8",
    )
    Path(".zenodo.json").write_text(
        json.dumps({"version": "9.9.9", "publication_date": "2026-04-28"}),
        encoding="utf-8",
    )
    Path("CHANGELOG.md").write_text("## [9.9.9] - 2026-04-28\n", encoding="utf-8")

    module.main()

    assert "Release metadata validation passed!" in capsys.readouterr().out


def test_main_fails_closed_when_cff_exists_without_parseable_version(
    tmp_path: Path, monkeypatch, capsys
):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)

    Path("gwexpy").mkdir()
    Path("gwexpy/_version.py").write_text(
        '__version__ = "1.2.3"\n',
        encoding="utf-8",
    )
    Path("CITATION.cff").write_text(
        "\n".join(
            [
                "---",
                "  cff-version: 1.2.0",
                "  title: GWexpy",
            ]
        ),
        encoding="utf-8",
    )
    Path(".zenodo.json").write_text(
        json.dumps({"version": "1.2.3", "publication_date": "2026-04-28"}),
        encoding="utf-8",
    )
    Path("CHANGELOG.md").write_text("## [1.2.3] - 2026-04-28\n", encoding="utf-8")

    try:
        module.main()
    except SystemExit as exc:
        assert exc.code == 1
    else:
        raise AssertionError("CITATION.cff without a parseable version should fail")

    output = capsys.readouterr().out
    assert "Could not parse top-level version from CITATION.cff" in output
    assert "Version mismatch in CITATION.cff" in output


def test_main_fails_closed_when_zenodo_is_missing(tmp_path: Path, monkeypatch, capsys):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)

    Path("gwexpy").mkdir()
    Path("gwexpy/_version.py").write_text(
        '__version__ = "1.2.3"\n',
        encoding="utf-8",
    )
    Path("CITATION.cff").write_text(
        "version: 1.2.3\ndate-released: 2026-04-28\n",
        encoding="utf-8",
    )
    Path("CHANGELOG.md").write_text("## [1.2.3] - 2026-04-28\n", encoding="utf-8")

    try:
        module.main()
    except SystemExit as exc:
        assert exc.code == 1
    else:
        raise AssertionError("missing .zenodo.json should fail")

    output = capsys.readouterr().out
    assert "Error: .zenodo.json not found" in output
    assert "Version mismatch in .zenodo.json" in output


def test_main_fails_when_release_dates_drift(tmp_path: Path, monkeypatch, capsys):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)

    Path("gwexpy").mkdir()
    Path("gwexpy/_version.py").write_text(
        '__version__ = "1.2.3"\n',
        encoding="utf-8",
    )
    Path("CITATION.cff").write_text(
        "version: 1.2.3\ndate-released: 2026-04-28\n",
        encoding="utf-8",
    )
    Path(".zenodo.json").write_text(
        json.dumps({"version": "1.2.3", "publication_date": "2026-04-27"}),
        encoding="utf-8",
    )
    Path("CHANGELOG.md").write_text("## [1.2.3] - 2026-04-28\n", encoding="utf-8")

    try:
        module.main()
    except SystemExit as exc:
        assert exc.code == 1
    else:
        raise AssertionError("release date drift should fail")

    output = capsys.readouterr().out
    assert "Release date mismatch" in output


def test_main_accepts_independently_valid_v026_source_dates(
    tmp_path: Path, monkeypatch, capsys
):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "gwexpy").mkdir()
    (tmp_path / "gwexpy" / "_version.py").write_text(
        '__version__ = "0.2.6"\n', encoding="utf-8"
    )
    (tmp_path / "CITATION.cff").write_text(
        "version: 0.2.6\ndate-released: 2026-10-24\n", encoding="utf-8"
    )
    (tmp_path / ".zenodo.json").write_text(
        json.dumps({"version": "0.2.6", "publication_date": "2026-10-25"}),
        encoding="utf-8",
    )
    (tmp_path / "CHANGELOG.md").write_text(
        "## [0.2.6] - 2026-10-26\n", encoding="utf-8"
    )

    module.main()

    output = capsys.readouterr().out
    assert "individually valid and independent" in output
    assert "Release metadata validation passed!" in output


def test_main_rejects_invalid_calendar_date_under_independent_policy(
    tmp_path: Path, monkeypatch, capsys
):
    module = load_script_module()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "gwexpy").mkdir()
    (tmp_path / "gwexpy" / "_version.py").write_text(
        '__version__ = "0.2.6"\n', encoding="utf-8"
    )
    (tmp_path / "CITATION.cff").write_text(
        "version: 0.2.6\ndate-released: 2026-10-24\n", encoding="utf-8"
    )
    (tmp_path / ".zenodo.json").write_text(
        json.dumps({"version": "0.2.6", "publication_date": "2026-02-30"}),
        encoding="utf-8",
    )
    (tmp_path / "CHANGELOG.md").write_text(
        "## [0.2.6] - 2026-10-26\n", encoding="utf-8"
    )

    try:
        module.main()
    except SystemExit as exc:
        assert exc.code == 1
    else:
        raise AssertionError("impossible Zenodo publication date should fail")

    assert "not a valid calendar date: 2026-02-30" in capsys.readouterr().out


def test_repository_release_identity_metadata_is_synchronized(monkeypatch, capsys):
    module = load_script_module()
    monkeypatch.chdir(ROOT)

    version = module.get_version_from_py()
    date = module.get_date_from_cff()
    assert version and date
    assert module.get_version_from_cff() == version
    assert module.get_version_from_zenodo() == version
    assert module.get_date_from_zenodo() == date
    assert f"## [{version}] - {date}" in (ROOT / "CHANGELOG.md").read_text()

    module.main()

    assert "Release metadata validation passed!" in capsys.readouterr().out
