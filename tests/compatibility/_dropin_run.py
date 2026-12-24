"""Run the whole operation table with one library and save the descriptions.

Usage: ``python _dropin_run.py LIBRARY WORKDIR REPOSITORY [GWEXPY_PARENT]``.
The ``gwpy`` run must come first, because it also writes the input files.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import pickle
import sys
import warnings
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
    if library == "gwpy":
        inputs.mkdir()
        make_inputs(ns, inputs, _missing("gwf") is None)

    results: dict[str, tuple] = {}
    for index, (name, item) in enumerate(load_cases().items()):
        reason = _missing(item.needs)
        if reason:
            results[name] = ("skip", reason)
            continue
        out = workdir / f"{library}-{index:03d}"
        out.mkdir()
        try:
            value = item.func(ns, Context(inputs, out))
        except Exception as error:  # the exception type is the compared result
            bases = [base.__name__ for base in type(error).__mro__]
            results[name] = ("raise", bases, str(error)[:300])
        else:
            results[name] = ("ok", describe(value))

    imported = sys.modules.get("gwexpy")
    state = {
        "results": results,
        "gwexpy": None if imported is None else imported.__file__,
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
