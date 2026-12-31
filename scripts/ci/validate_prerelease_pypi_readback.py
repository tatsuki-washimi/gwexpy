#!/usr/bin/env python3
"""Compare public PyPI files byte-for-byte with the same-run Beta/RC payload."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

SHA256 = re.compile(r"^[0-9a-f]{64}$")


class PyPIReadbackError(ValueError):
    """Raised when the public PyPI files differ from the built payload."""


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download_hash(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname != "files.pythonhosted.org":
        raise PyPIReadbackError("PyPI returned an untrusted distribution URL")
    digest = hashlib.sha256()
    request = urllib.request.Request(
        url, headers={"User-Agent": "gwexpy-release-readback"}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            while block := response.read(1024 * 1024):
                digest.update(block)
    except (OSError, urllib.error.URLError) as exc:
        raise PyPIReadbackError("could not download the published PyPI file") from exc
    return digest.hexdigest()


def validate_readback(
    metadata: Any,
    payload_dir: Path,
    *,
    expected_version: str,
    download_hash: Callable[[str], str] = _download_hash,
) -> dict[str, str]:
    """Require exact filename and SHA-256 matches for the published files."""
    if not isinstance(metadata, dict) or not isinstance(metadata.get("urls"), list):
        raise PyPIReadbackError("PyPI version response is malformed")
    info = metadata.get("info")
    if not isinstance(info, dict) or info.get("version") != expected_version:
        raise PyPIReadbackError("PyPI version metadata does not match the request")
    if not payload_dir.is_dir() or payload_dir.is_symlink():
        raise PyPIReadbackError("same-run payload directory is invalid")
    local_files = {}
    for path in payload_dir.iterdir():
        if path.is_symlink() or not path.is_file() or path.name in local_files:
            raise PyPIReadbackError("same-run payload contains invalid entries")
        if not (path.name.endswith(".whl") or path.name.endswith(".tar.gz")):
            raise PyPIReadbackError("same-run payload contains an unexpected file")
        local_files[path.name] = path
    if (
        len(local_files) != 2
        or sum(name.endswith(".whl") for name in local_files) != 1
        or sum(name.endswith(".tar.gz") for name in local_files) != 1
    ):
        raise PyPIReadbackError(
            "same-run payload must contain exactly one wheel and sdist"
        )

    records = metadata["urls"]
    remote: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise PyPIReadbackError("PyPI file record is malformed")
        filename = record.get("filename")
        if not isinstance(filename, str) or filename in remote:
            raise PyPIReadbackError("PyPI file names are missing or duplicated")
        remote[filename] = record
    if set(remote) != set(local_files):
        raise PyPIReadbackError("PyPI file set does not match the same-run payload")

    verified: dict[str, str] = {}
    for filename, local_path in sorted(local_files.items()):
        record = remote[filename]
        digests = record.get("digests")
        remote_hash = digests.get("sha256") if isinstance(digests, dict) else None
        url = record.get("url")
        if not isinstance(remote_hash, str) or SHA256.fullmatch(remote_hash) is None:
            raise PyPIReadbackError(f"PyPI SHA-256 is missing or malformed: {filename}")
        expected_hash = _hash_file(local_path)
        if remote_hash != expected_hash or not isinstance(url, str):
            raise PyPIReadbackError(f"PyPI metadata hash mismatch: {filename}")
        if download_hash(url) != expected_hash:
            raise PyPIReadbackError(f"downloaded PyPI bytes mismatch: {filename}")
        verified[filename] = expected_hash
    return verified


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--payload-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        request = urllib.request.Request(
            f"https://pypi.org/pypi/gwexpy/{urllib.parse.quote(args.version, safe='')}/json",
            headers={
                "Accept": "application/json",
                "User-Agent": "gwexpy-release-readback",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            metadata = json.load(response)
        result = validate_readback(
            metadata, args.payload_dir, expected_version=args.version
        )
    except (
        OSError,
        urllib.error.URLError,
        json.JSONDecodeError,
        PyPIReadbackError,
    ) as exc:
        print(f"PyPI pre-release readback rejected: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"version": args.version, "files": result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
