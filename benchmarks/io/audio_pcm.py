"""Measure the compressed PCM read path with isolated installed wheels.

Generate with `python benchmarks/io/audio_pcm.py fixture stereo.flac`.
Invoke `<wheel-venv>/bin/python -I benchmarks/io/audio_pcm.py audit WHEEL VERSION`
in each arm, then interleave fresh processes for `sample WHEEL VERSION stereo.flac`.
Repeat with `--selected` for a single requested channel. Peak RSS is the Linux
process high-water mark. It excludes the decoder subprocess and is recorded
before hashing the output. The timer covers the public read only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import _worker_audit, sha256  # noqa: E402


def _make_fixture(path: Path, frames: int) -> None:
    import numpy as np

    index = np.arange(frames, dtype=np.int32)
    pcm = np.empty((frames, 2), dtype="<i2")
    pcm[:, 0] = ((index * 17) % 65536) - 32768
    pcm[:, 1] = 32767 - ((index * 101) % 65536)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-f",
            "s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-c:a",
            "flac",
            str(path),
        ],
        input=pcm.tobytes(),
        check=True,
    )
    print(
        json.dumps(
            {"frames": frames, "bytes": path.stat().st_size, "sha256": sha256(path)}
        )
    )


def _sample(path: Path, selected: bool) -> dict:
    import numpy as np

    from gwexpy.timeseries import TimeSeriesDict

    start = time.perf_counter_ns()
    result = TimeSeriesDict.read(
        path, format="flac", channels=["channel_1"] if selected else None
    )
    wall_ns = time.perf_counter_ns() - start
    peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    output = []
    for name, series in result.items():
        values = np.ascontiguousarray(series.value)
        output.append(
            {
                "name": name,
                "dtype": values.dtype.str,
                "shape": list(values.shape),
                "sha256": hashlib.sha256(values).hexdigest(),
                "axis": [float(series.t0.value), float(series.dt.value)],
                "unit": str(series.unit),
                "channel": str(series.channel),
            }
        )
    return {"wall_ns": wall_ns, "peak_rss_kib": peak_rss_kib, "output": output}


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("fixture")
    fixture.add_argument("path", type=Path)
    fixture.add_argument("--frames", type=int, default=8_000_000)
    audit = commands.add_parser("audit")
    measure = commands.add_parser("sample")
    for command in (audit, measure):
        command.add_argument("wheel", type=Path)
        command.add_argument("version")
    measure.add_argument("path", type=Path)
    measure.add_argument("--selected", action="store_true")
    args = parser.parse_args()
    if args.command == "fixture":
        _make_fixture(args.path, args.frames)
        return
    identity = _worker_audit(args.wheel, args.version, full=args.command == "audit")
    result = {"identity": identity}
    if args.command == "sample":
        result.update(_sample(args.path, args.selected))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    _main()
