"""Run the whole operation table with one library and save the descriptions.

Usage: ``python _dropin_run.py LIBRARY WORKDIR REPOSITORY [GWEXPY_PARENT]``.
The ``gwpy`` run must come first, because it also writes the input files.

The GWF reader is not taken from the environment, because GWpy silently falls
back to another one: the backend functions that are really called are recorded.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import os
import pickle
import sys
import threading
import warnings
from collections.abc import Iterator
from pathlib import Path

_BACKENDS = {"gwf": ("lalframe", "framel", "LDAStools")}


def _missing(backend: str | None) -> str | None:
    if backend is None:
        return None
    if backend == "unprivileged":
        root = getattr(os, "geteuid", lambda: 0)() == 0
        return "needs a user for whom folder permissions apply" if root else None
    modules = _BACKENDS.get(backend, (backend,))
    if any(importlib.util.find_spec(module) for module in modules):
        return None
    return f"{backend} backend is not installed (looked for {', '.join(modules)})"


def _new_record() -> dict[str, set[str]]:
    return {"read": set(), "write": set()}


@contextlib.contextmanager
def _recording(used: dict[str, set[str]]) -> Iterator[None]:
    """Add to ``used`` each GWpy GWF backend whose read or write is called."""

    def watch(frame, event, _) -> None:
        if event != "call" or frame.f_code.co_name not in used:
            return
        package, _, module = frame.f_globals.get("__name__", "").rpartition(".")
        if package == "gwpy.timeseries.io.gwf":
            used[frame.f_code.co_name].add(module)

    previous = sys.getprofile(), threading.getprofile()
    sys.setprofile(watch)
    threading.setprofile(watch)  # GWpy reads in new threads for parallel=
    try:
        yield
    finally:
        sys.setprofile(previous[0])
        threading.setprofile(previous[1])


def _broken_gwf(ns, folder: Path) -> str | None:
    """Write and read one small frame with plain GWpy, to see that GWF works."""
    path = str(folder / "X-PROBE-1000000000-2.gwf")
    try:
        data = ns.TimeSeries(
            [0.0, 1.0], t0=1_000_000_000, dt=1, name="X1:P", channel="X1:P"
        )
        data.write(path, format="gwf")
        ns.TimeSeries.read(path, "X1:P", format="gwf")
    except Exception as error:  # any failure of the optional backend
        return f"GWF backend does not work: {type(error).__name__}: {error}"
    return None


def main(library: str, workdir: Path) -> None:
    """Run every operation and write ``<workdir>/<library>.pkl``."""
    from astropy.utils import iers

    # No network access: leap seconds come from the installed tables.
    iers.conf.auto_download = False
    iers.conf.auto_max_age = None

    from tests.compatibility._dropin_describe import describe
    from tests.compatibility._dropin_ops_io import make_inputs
    from tests.compatibility._dropin_table import Context, Namespace, load_cases

    warnings.simplefilter("ignore")
    ns = Namespace(library)
    inputs = workdir / "inputs"
    no_gwf = inputs / "gwf-unavailable.txt"
    readers: dict[str, dict[str, set[str]]] = {}
    if library == "gwpy":
        inputs.mkdir()
        with _recording(readers.setdefault("<inputs>", _new_record())):
            reason = _missing("gwf") or _broken_gwf(ns, inputs)
            if reason:
                no_gwf.write_text(reason)
            make_inputs(ns, inputs, not reason)
    gwf_reason = no_gwf.read_text() if no_gwf.exists() else None

    results: dict[str, tuple] = {}
    for index, (name, item) in enumerate(load_cases().items()):
        reason = gwf_reason if item.needs == "gwf" else _missing(item.needs)
        if reason:
            results[name] = ("skip", reason)
            continue
        out = workdir / f"{library}-{index:03d}"
        out.mkdir()
        watched = (
            _recording(readers.setdefault(name, _new_record()))
            if item.needs == "gwf"
            else contextlib.nullcontext()
        )
        try:
            with watched:
                value = item.func(ns, Context(inputs, out))
        except Exception as error:  # the exception type is the compared result
            bases = [base.__name__ for base in type(error).__mro__]
            results[name] = ("raise", bases, str(error)[:4000])
        else:
            results[name] = ("ok", describe(value))

    imported = sys.modules.get("gwexpy")
    state = {
        "results": results,
        "gwf_readers": {
            name: {kind: sorted(modules) for kind, modules in used.items()}
            for name, used in readers.items()
        },
        "gwexpy": None if imported is None else imported.__file__,
        "gwexpy_modules": sorted(
            name for name in sys.modules if name.split(".")[0] == "gwexpy"
        ),
    }
    (workdir / f"{library}.pkl").write_bytes(pickle.dumps(state))


if __name__ == "__main__":
    if len(sys.argv) > 4:
        # The same gwexpy as the test process, ahead of any editable install.
        # Its parent folder is removed again, so that it cannot shadow ``tests``.
        sys.path.insert(0, sys.argv[4])
        importlib.import_module("gwexpy")
        del sys.path[0]
    sys.path.insert(0, sys.argv[3])
    main(sys.argv[1], Path(sys.argv[2]))
