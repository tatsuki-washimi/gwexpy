"""Contracts for the public docs release-status substitutions."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE_STATUS = ROOT / "docs_redesign/release_status.json"
DOCUMENTATION_VERSION = ROOT / "docs_redesign/about/documentation_version.md"
KNOWN_LIMITATIONS = ROOT / "docs_redesign/about/known_limitations.md"
INSTALLATION = ROOT / "docs_redesign/tutorials/installation.md"
REDESIGN_CONF = ROOT / "docs_redesign/conf.py"
JAPANESE_CATALOGUES = (
    ROOT / "docs_redesign/locales/ja/LC_MESSAGES/about/documentation_version.po",
    ROOT / "docs_redesign/locales/ja/LC_MESSAGES/about/known_limitations.po",
    ROOT / "docs_redesign/locales/ja/LC_MESSAGES/tutorials/installation.po",
)

# Construct the legacy name so this test can forbid it in live sources without
# reintroducing the literal key into the source it audits.
_LEGACY_KEY = "stable_" + "release"


def test_release_status_records_latest_published_and_example_releases() -> None:
    """Published-release metadata is independent from the development version."""
    status = json.loads(RELEASE_STATUS.read_text(encoding="utf-8"))
    assert status == {
        "latest_release": "0.2.10",
        "intro_examples_release": "0.2.4",
    }
    assert _LEGACY_KEY not in status


def test_release_status_is_consumed_by_both_language_documents() -> None:
    """EN and JA pages keep both version values substitution-driven."""
    source = DOCUMENTATION_VERSION.read_text(encoding="utf-8")
    assert "Latest release: **{{ latest_release }}**." in source
    assert "{{ intro_examples_release }}" in source

    install_source = INSTALLATION.read_text(encoding="utf-8")
    assert "GWexpy {{ latest_release }} is available on [PyPI]" in install_source
    normalized_install_source = " ".join(install_source.split())
    assert "v0.2.10 GitHub Release" in normalized_install_source
    assert "https://zenodo.org/records/24224264" in install_source
    assert "publication date 2026-11-14" in normalized_install_source
    assert (
        "Release Owner accepted Zenodo's `publication_date` of 2026-11-14 at "
        "2026-11-15T09:21:33Z" in normalized_install_source
    )
    assert "conda-forge feedstock [PR #20]" in normalized_install_source
    assert "merged at 2026-11-15T09:21:58Z" in normalized_install_source
    assert "no v0.2.10 conda-forge feedstock PR or package was observed" in (
        normalized_install_source
    )
    assert "the latest package was v0.2.9" in normalized_install_source
    assert (
        "2026-11-15T10:35:15Z service observation, the noarch repodata still "
        "did not list the package" in normalized_install_source
    )
    assert (
        "Verified on 2026-12-13 from the Anaconda release API and the current "
        "noarch repodata" in normalized_install_source
    )
    assert "`gwexpy-0.2.10-pyhc364b38_0.conda`" in normalized_install_source
    assert (
        "7f754791dc56e3c3e51469193df9ff70b2796575e03fa548b51d5774400d6bc7"
        in normalized_install_source
    )
    assert "Version 0.2.10 is available on conda-forge" in (
        normalized_install_source
    )

    catalogue = (
        ROOT / "docs_redesign/locales/ja/LC_MESSAGES/about/documentation_version.po"
    ).read_text(encoding="utf-8")
    assert "Latest release: " in catalogue
    assert "{{ latest_release }}" in catalogue
    assert "{{ intro_examples_release }}" in catalogue
    assert "最新リリース: **{{ latest_release }}**" in catalogue

    install_catalogue = (
        ROOT / "docs_redesign/locales/ja/LC_MESSAGES/tutorials/installation.po"
    ).read_text(encoding="utf-8")
    assert "GWexpy {{ latest_release }}" in install_catalogue
    assert "v0.2.10 GitHub Release" in install_catalogue
    assert "https://zenodo.org/records/24224264" in install_catalogue
    assert "公開日2026-11-14" in install_catalogue
    assert (
        "Release Ownerは2026-11-15T09:21:33Zに、Zenodoの`publication_date`"
        "として2026-11-14を承認しました" in install_catalogue
    )
    assert "2026-11-15T09:21:58Zにマージされました" in install_catalogue
    assert "v0.2.10 の conda-forge feedstock PR とパッケージは確認されておらず" in (
        install_catalogue
    )
    assert "最新パッケージは v0.2.9 でした" in install_catalogue
    assert (
        "2026-11-15T10:35:15Z の別のサービス観測では、noarch repodata に"
        "パッケージは依然として掲載されていませんでした" in install_catalogue
    )
    assert "`gwexpy-0.2.10-pyhc364b38_0.conda`" in install_catalogue
    assert (
        "（SHA-256 `7f754791dc56e3c3e51469193df9ff70b2796575e03fa548b51d5774400d6bc7`）"
        "が現在インデックスされています" in install_catalogue
    )
    assert "バージョン 0.2.10 は conda-forge で利用可能です" in (
        install_catalogue
    )


def test_legacy_release_name_is_absent_from_live_docs_contract() -> None:
    """Historical records may retain old terminology; live docs may not."""
    live_sources = (
        RELEASE_STATUS,
        DOCUMENTATION_VERSION,
        KNOWN_LIMITATIONS,
        INSTALLATION,
        REDESIGN_CONF,
        *JAPANESE_CATALOGUES,
    )
    for path in live_sources:
        assert _LEGACY_KEY not in path.read_text(encoding="utf-8"), path
