r"""Measure the bounded ndscope HDF5 range read (#584) with isolated wheels.

The reader used to load the whole dataset and then call ``crop()``; it now reads
only the requested hyperslab. This harness compares two installed wheels (the
base commit and the candidate) on the same files, in fresh ``python -I``
processes, interleaved ABBA so drift hits both arms alike.

Typical use, with one venv per wheel (see ``benchmarks/io/README.md`` for the
arm preparation rules)::

    python benchmarks/io/ndscope_hdf5_range.py fixture OUT_DIR
    python benchmarks/io/ndscope_hdf5_range.py run --fixtures OUT_DIR \
        --output RESULT.json --version 0.3.0b1 \
        --python-a A/bin/python --wheel-a A.whl --label-a base \
        --python-b B/bin/python --wheel-b B.whl --label-b head

Fixture choice. Sample rate 2048 Hz is the usual fast-DQ rate of KAGRA/LIGO
auxiliary channels (the repository's real ndscope samples are 512 Hz; 2048 Hz
is a realistic upper end for a trend-free ``raw`` dataset). One channel of
float64 ``raw`` samples is written the way ``write_timeseriesdict_ndscope_hdf5``
does, as a contiguous (unchunked, uncompressed) dataset: 1 hour is 56 MiB and
1 day is 1.32 GiB. The values are a deterministic integer hash, so no random
state is involved.

Per sample the timer covers one public ``TimeSeriesDict.read`` only. Peak RSS is
the Linux ``ru_maxrss`` high-water mark of that process; ``baseline_rss_kib``
is the same counter read just before the read, so the difference is the
read's own contribution once ``gwexpy`` is imported. ``rchar`` is the bytes
requested from the kernel by ``read``/``pread`` syscalls (page-cache hits
included), taken from ``/proc/self/io``; it is a proxy for fetched bytes, not
a disk-traffic measurement. The page cache is warm: dropping it needs root, so
wall times do not include device latency. Both arms see the same cache state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import _worker_audit, sha256  # noqa: E402

RATE_HZ = 2048.0
GPS_START = 1_400_000_000.0
CHANNEL = "K1:PEM-BENCH_DQ"
UNIT = "m"
DURATIONS_S = {"1h": 3600, "1d": 86400}
WINDOWS_S = (1, 10)
BLOCK_SAMPLES = 1 << 22


def _values(first: int, last: int):
    import numpy as np

    index = np.arange(first, last, dtype=np.int64)
    return ((index * 2654435761) % 1000003).astype(np.float64) * 1e-6


def _make_fixture(path: Path, seconds: int) -> None:
    import h5py

    n_samples = seconds * int(RATE_HZ)
    with h5py.File(path, "w-") as f:
        group = f.create_group(CHANNEL)
        group.attrs["rate_hz"] = RATE_HZ
        group.attrs["gps_start"] = GPS_START
        group.attrs["unit"] = UNIT
        dataset = group.create_dataset("raw", shape=(n_samples,), dtype="<f8")
        for first in range(0, n_samples, BLOCK_SAMPLES):
            last = min(first + BLOCK_SAMPLES, n_samples)
            dataset[first:last] = _values(first, last)


def _fixture_path(root: Path, label: str) -> Path:
    return root / f"ndscope_{label}.h5"


def _read_rchar() -> int:
    for line in Path("/proc/self/io").read_text().splitlines():
        if line.startswith("rchar:"):
            return int(line.split()[1])
    raise RuntimeError("rchar not found in /proc/self/io")


def _digest(result) -> list[dict]:
    import numpy as np

    output = []
    for name, series in result.items():
        values = np.ascontiguousarray(series.value)
        output.append(
            {
                "name": name,
                "channel": str(series.channel),
                "dtype": values.dtype.str,
                "shape": list(values.shape),
                "sha256": hashlib.sha256(values.tobytes()).hexdigest(),
                "t0_hex": float(series.t0.value).hex(),
                "dt_hex": float(series.dt.value).hex(),
                "unit": str(series.unit),
            }
        )
    return output


def _window(label: str, window_s: int) -> tuple[float, float]:
    """Return a sample-grid window in the middle of the file."""
    start = GPS_START + DURATIONS_S[label] // 2
    return start, start + window_s


def _sample(path: Path, start: float, end: float) -> dict:
    from gwexpy.timeseries import TimeSeriesDict

    baseline = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rchar_before = _read_rchar()
    t_start = time.perf_counter_ns()
    result = TimeSeriesDict.read(path, format="hdf.ndscope", start=start, end=end)
    wall_ns = time.perf_counter_ns() - t_start
    rchar = _read_rchar() - rchar_before
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "wall_ns": wall_ns,
        "baseline_rss_kib": baseline,
        "peak_rss_kib": peak,
        "rchar_bytes": rchar,
        "output": _digest(result),
    }


def _fingerprint_windows() -> dict[str, tuple[float | None, float | None]]:
    """Boundary windows on the 1 h file, run against both wheels."""
    import math

    dt = 1.0 / RATE_HZ
    lo = GPS_START
    hi = GPS_START + DURATIONS_S["1h"]

    def at(index: int) -> float:
        return lo + index * dt

    mid = int(RATE_HZ) * 1800
    return {
        "full": (None, None),
        "middle_1s": (at(mid), at(mid + 2048)),
        "one_sample": (at(mid), at(mid + 1)),
        "start_minus_ulp": (math.nextafter(at(mid), -math.inf), at(mid + 8)),
        "start_plus_ulp": (math.nextafter(at(mid), math.inf), at(mid + 8)),
        "end_minus_ulp": (at(mid), math.nextafter(at(mid + 8), -math.inf)),
        "end_plus_ulp": (at(mid), math.nextafter(at(mid + 8), math.inf)),
        "half_sample": (at(mid) + dt / 2, at(mid + 8) + dt / 2),
        "sub_sample": (at(mid) + dt / 4, at(mid) + 3 * dt / 4),
        "start_only": (hi - 0.5, None),
        "end_only": (None, lo + 0.5),
        "span_edges": (lo, hi),
        "before_span_start": (lo - 5.0, lo + 0.25),
        "after_span_end": (hi - 0.25, hi + 5.0),
        "covers_all": (lo - 5.0, hi + 5.0),
        "int_bounds": (int(lo) + 1800, int(lo) + 1801),
    }


def _fingerprint(path: Path) -> dict:
    from gwexpy.timeseries import TimeSeriesDict

    outcomes: dict[str, dict[str, Any]] = {}
    for name, (start, end) in _fingerprint_windows().items():
        kwargs = {}
        if start is not None:
            kwargs["start"] = start
        if end is not None:
            kwargs["end"] = end
        for label, extra in (("gap_raise", {}), ("pad0", {"pad": 0.0})):
            if name == "full" and label == "pad0":
                continue
            try:
                result = TimeSeriesDict.read(
                    path, format="hdf.ndscope", **kwargs, **extra
                )
                outcomes[f"{name}:{label}"] = {"ok": _digest(result)}
            except Exception as exc:  # noqa: BLE001 - the outcome is the datum
                outcomes[f"{name}:{label}"] = {"error": [type(exc).__name__, str(exc)]}
    return outcomes


def _worker(args: argparse.Namespace) -> None:
    identity = _worker_audit(args.wheel, args.version, full=args.command == "audit")
    result = {"identity": identity}
    if args.command == "sample":
        start, end = _window(args.duration, args.window)
        result.update(_sample(args.path, start, end))
    elif args.command == "fingerprint":
        result["outcomes"] = _fingerprint(args.path)
    print(json.dumps(result, sort_keys=True))


def _invoke(python: Path, argv: list[str]) -> dict:
    command = [str(python), "-I", str(Path(__file__).resolve()), *argv]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _summarise(records: list[dict]) -> dict:
    wall_ms = [r["wall_ns"] / 1e6 for r in records]
    return {
        "samples": len(records),
        "wall_ms_median": statistics.median(wall_ms),
        "wall_ms_min": min(wall_ms),
        "wall_ms_max": max(wall_ms),
        "peak_rss_mib_median": statistics.median(
            r["peak_rss_kib"] / 1024 for r in records
        ),
        "net_rss_mib_median": statistics.median(
            (r["peak_rss_kib"] - r["baseline_rss_kib"]) / 1024 for r in records
        ),
        "rchar_mib_median": statistics.median(
            r["rchar_bytes"] / 2**20 for r in records
        ),
    }


def _run(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    arms = {
        args.label_a: (args.python_a, args.wheel_a),
        args.label_b: (args.python_b, args.wheel_b),
    }
    labels = list(arms)
    identities = {}
    for label, (python, wheel) in arms.items():
        identities[label] = _invoke(python, ["audit", str(wheel), args.version, "-"])[
            "identity"
        ]
    report: dict = {
        "schema": "ndscope-hdf5-range-v1",
        "version": args.version,
        "rate_hz": RATE_HZ,
        "fixtures": {
            label: {"bytes": _fixture_path(args.fixtures, label).stat().st_size}
            for label in DURATIONS_S
        },
        "identities": identities,
        "scenarios": {},
        "fingerprint": {},
    }

    # Fault-free equivalence on boundary windows, before timing anything.
    outcomes = {
        label: _invoke(
            python,
            [
                "fingerprint",
                str(wheel),
                args.version,
                str(_fixture_path(args.fixtures, "1h")),
            ],
        )["outcomes"]
        for label, (python, wheel) in arms.items()
    }
    first, second = (outcomes[label] for label in labels)
    mismatches = sorted(k for k in first if first[k] != second.get(k))
    report["fingerprint"] = {
        "cases": len(first),
        "errors": sorted(k for k, v in first.items() if "error" in v),
        "mismatches": mismatches,
    }

    for duration in DURATIONS_S:
        path = _fixture_path(args.fixtures, duration)
        for window in WINDOWS_S:
            records: dict[str, list[dict]] = {label: [] for label in labels}
            for index in range(args.samples):
                order = labels if index % 2 == 0 else labels[::-1]
                for label in order:
                    python, wheel = arms[label]
                    records[label].append(
                        _invoke(
                            python,
                            [
                                "sample",
                                str(wheel),
                                args.version,
                                str(path),
                                "--duration",
                                duration,
                                "--window",
                                str(window),
                            ],
                        )
                    )
            digests = {
                json.dumps(r["output"], sort_keys=True)
                for rs in records.values()
                for r in rs
            }
            report["scenarios"][f"{duration}_{window}s"] = {
                "outputs_identical_across_arms_and_samples": len(digests) == 1,
                "output": records[labels[0]][0]["output"],
                "arms": {label: _summarise(rs) for label, rs in records.items()},
                "raw": records,
            }
    args.output.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    _print_summary(report, labels)
    if mismatches or not all(
        s["outputs_identical_across_arms_and_samples"]
        for s in report["scenarios"].values()
    ):
        raise SystemExit("outputs differ between arms")


def _print_summary(report: dict, labels: list[str]) -> None:
    fp = report["fingerprint"]
    print(
        f"fingerprint cases={fp['cases']} mismatches={len(fp['mismatches'])} "
        f"error_cases={len(fp['errors'])}"
    )
    a, b = labels
    header = f"{'scenario':10} {'arm':6} {'wall_ms(med)':>13} {'min':>9} {'max':>9} "
    print(header + f"{'peakRSS MiB':>12} {'netRSS MiB':>11} {'rchar MiB':>10}")
    for name, scenario in report["scenarios"].items():
        for label in (a, b):
            s = scenario["arms"][label]
            print(
                f"{name:10} {label:6} {s['wall_ms_median']:13.2f} "
                f"{s['wall_ms_min']:9.2f} {s['wall_ms_max']:9.2f} "
                f"{s['peak_rss_mib_median']:12.1f} {s['net_rss_mib_median']:11.1f} "
                f"{s['rchar_mib_median']:10.2f}"
            )
        speedup = (
            scenario["arms"][a]["wall_ms_median"]
            / scenario["arms"][b]["wall_ms_median"]
        )
        print(
            f"{name:10} identical outputs: "
            f"{scenario['outputs_identical_across_arms_and_samples']}, "
            f"median speedup {a}/{b}: {speedup:.1f}x"
        )


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fixture = commands.add_parser("fixture")
    fixture.add_argument("directory", type=Path)

    run = commands.add_parser("run")
    run.add_argument("--fixtures", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--version", required=True)
    run.add_argument("--samples", type=int, default=7)
    for arm in ("a", "b"):
        run.add_argument(f"--python-{arm}", type=Path, required=True)
        run.add_argument(f"--wheel-{arm}", type=Path, required=True)
        run.add_argument(f"--label-{arm}", required=True)

    for name in ("audit", "sample", "fingerprint"):
        worker = commands.add_parser(name)
        worker.add_argument("wheel", type=Path)
        worker.add_argument("version")
        worker.add_argument("path", type=Path)
        if name == "sample":
            worker.add_argument(
                "--duration", choices=sorted(DURATIONS_S), required=True
            )
            worker.add_argument("--window", type=int, choices=WINDOWS_S, required=True)

    args = parser.parse_args()
    if args.command == "fixture":
        args.directory.mkdir(parents=True, exist_ok=True)
        manifest = {}
        for label, seconds in DURATIONS_S.items():
            path = _fixture_path(args.directory, label)
            _make_fixture(path, seconds)
            manifest[label] = {
                "path": path.name,
                "samples": seconds * int(RATE_HZ),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        print(json.dumps(manifest, indent=1, sort_keys=True))
    elif args.command == "run":
        _run(args)
    else:
        _worker(args)


if __name__ == "__main__":
    _main()
