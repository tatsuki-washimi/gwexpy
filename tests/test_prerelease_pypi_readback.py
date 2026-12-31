from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from scripts.ci.validate_prerelease_pypi_readback import (
    PyPIReadbackError,
    validate_readback,
)


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _payload(tmp_path: Path) -> tuple[Path, dict[str, bytes]]:
    payload = tmp_path / "payload"
    payload.mkdir()
    files = {
        "gwexpy-0.3.0b1-py3-none-any.whl": b"wheel",
        "gwexpy-0.3.0b1.tar.gz": b"sdist",
    }
    for filename, content in files.items():
        (payload / filename).write_bytes(content)
    return payload, files


def _metadata(files: dict[str, bytes]) -> dict[str, object]:
    return {
        "info": {"version": "0.3.0b1"},
        "urls": [
            {
                "filename": filename,
                "digests": {"sha256": _sha256(content)},
                "url": f"https://files.pythonhosted.org/packages/{filename}",
            }
            for filename, content in files.items()
        ],
    }


def test_pypi_readback_matches_exact_artifact_metadata_and_downloads(
    tmp_path: Path,
) -> None:
    payload, files = _payload(tmp_path)
    metadata = _metadata(files)
    url_hashes = {
        record["url"]: record["digests"]["sha256"] for record in metadata["urls"]
    }

    result = validate_readback(
        metadata,
        payload,
        expected_version="0.3.0b1",
        download_hash=lambda url: url_hashes[url],
    )

    assert result == {filename: _sha256(content) for filename, content in files.items()}


def test_pypi_readback_rejects_extra_or_missing_versions_files(tmp_path: Path) -> None:
    payload, files = _payload(tmp_path)
    metadata = _metadata(files)
    metadata["urls"].pop()

    with pytest.raises(PyPIReadbackError, match="file set"):
        validate_readback(metadata, payload, expected_version="0.3.0b1")

    metadata = _metadata(files)
    metadata["info"] = {"version": "0.3.0rc1"}
    with pytest.raises(PyPIReadbackError, match="version metadata"):
        validate_readback(metadata, payload, expected_version="0.3.0b1")


def test_pypi_readback_rejects_hash_or_download_mismatch(tmp_path: Path) -> None:
    payload, files = _payload(tmp_path)
    metadata = _metadata(files)
    metadata["urls"][0]["digests"]["sha256"] = "0" * 64

    with pytest.raises(PyPIReadbackError, match="metadata hash"):
        validate_readback(metadata, payload, expected_version="0.3.0b1")

    metadata = _metadata(files)
    with pytest.raises(PyPIReadbackError, match="downloaded PyPI bytes"):
        validate_readback(
            metadata,
            payload,
            expected_version="0.3.0b1",
            download_hash=lambda _url: "0" * 64,
        )


def test_pypi_readback_rejects_untrusted_download_origin(tmp_path: Path) -> None:
    payload, files = _payload(tmp_path)
    metadata = _metadata(files)
    metadata["urls"][0]["url"] = "https://example.invalid/gwexpy.whl"

    with pytest.raises(PyPIReadbackError, match="untrusted"):
        validate_readback(metadata, payload, expected_version="0.3.0b1")
