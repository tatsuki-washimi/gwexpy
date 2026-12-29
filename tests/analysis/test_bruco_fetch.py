"""Data acquisition behaviour of ``Bruco.compute``.

``TimeSeries.get`` and ``TimeSeriesDict.get`` are replaced in every test, so
nothing here contacts a data server.
"""

from __future__ import annotations

import doctest
import functools
import importlib.util
import logging
import multiprocessing
import sys
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import pytest
from gwpy.io import registry as gwpy_registry
from gwpy.io.registry import GetExceptionGroup
from gwpy.timeseries import TimeSeries, TimeSeriesDict

from gwexpy.analysis import bruco as bruco_module
from gwexpy.analysis.bruco import Bruco

LOGGER_NAME = "gwexpy.analysis.bruco"


def _series(name: str) -> TimeSeries:
    data = np.random.default_rng(0).normal(size=8 * 64)
    return TimeSeries(data, t0=0, sample_rate=64, name=name)


def _group(reason: str) -> GetExceptionGroup:
    return GetExceptionGroup(
        "failed to get data from any source", [ConnectionError(reason)]
    )


class FakeSources:
    """Stand in for both ``get`` methods and record how they were called."""

    def __init__(self, errors=None, batch_error=None):
        self.errors = errors or {}
        self.batch_error = batch_error
        self.series_calls: list[tuple[str, dict]] = []
        self.batch_calls: list[tuple[list[str], dict]] = []

    def get_series(self, channel, start, end, **kwargs):
        self.series_calls.append((channel, kwargs))
        if channel in self.errors:
            raise self.errors[channel]
        return _series(channel)

    def get_dict(self, channels, start, end, **kwargs):
        self.batch_calls.append((list(channels), kwargs))
        if self.batch_error is not None:
            raise self.batch_error
        return TimeSeriesDict({ch: _series(ch) for ch in channels})


@pytest.fixture
def install(monkeypatch):
    def _install(fake: FakeSources) -> FakeSources:
        monkeypatch.setattr(TimeSeries, "get", fake.get_series)
        monkeypatch.setattr(TimeSeriesDict, "get", fake.get_dict)
        return fake

    return _install


def _compute(parallel: int = 1):
    bruco = Bruco("X1:TARGET", ["X1:AUX-A", "X1:AUX-B"])
    return bruco.compute(
        start=0,
        duration=8,
        fftlength=1.0,
        overlap=0.5,
        parallel=parallel,
        top_n=2,
    )


def _channels(result) -> set[str]:
    return {name for name in result.top_channels.ravel() if name is not None}


def test_one_failed_channel_is_logged_and_the_rest_are_analyzed(install, caplog):
    install(
        FakeSources(
            errors={"X1:AUX-B": _group("server refused AUX-B")},
            batch_error=_group("batch refused"),
        )
    )

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        result = _compute()

    assert _channels(result) == {"X1:AUX-A"}
    assert "Falling back to individual fetch" in caplog.text
    assert "batch refused" in caplog.text
    assert "Failed to fetch individual channel X1:AUX-B" in caplog.text
    assert "server refused AUX-B" in caplog.text


@pytest.mark.parametrize(
    "make_error", [OSError, _group], ids=["OSError", "GetExceptionGroup"]
)
def test_all_channels_failing_gives_an_empty_result(install, caplog, make_error):
    install(
        FakeSources(
            errors={
                "X1:AUX-A": make_error("no A"),
                "X1:AUX-B": make_error("no B"),
            },
            batch_error=make_error("batch refused"),
        )
    )

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        result = _compute()

    assert _channels(result) == set()
    assert "Failed to fetch individual channel X1:AUX-A" in caplog.text
    assert "Failed to fetch individual channel X1:AUX-B" in caplog.text
    assert "No valid channels in this batch after fallback" in caplog.text


def test_target_failure_names_the_target_and_propagates(install, caplog):
    error = _group("server refused target")
    fake = install(FakeSources(errors={"X1:TARGET": error}))

    with caplog.at_level(logging.ERROR, logger=LOGGER_NAME):
        with pytest.raises(GetExceptionGroup) as excinfo:
            _compute()

    assert excinfo.value is error
    assert "Failed to fetch or process target channel X1:TARGET" in caplog.text
    assert "server refused target" in caplog.text
    assert fake.batch_calls == []


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, TypeError])
def test_unrelated_errors_from_individual_fetch_are_not_caught(install, error_type):
    install(
        FakeSources(
            errors={"X1:AUX-A": error_type("boom")},
            batch_error=_group("batch refused"),
        )
    )

    with pytest.raises(error_type, match="boom"):
        _compute()


def test_module_imports_without_get_exception_group(monkeypatch):
    monkeypatch.delattr(gwpy_registry, "GetExceptionGroup")
    spec = importlib.util.spec_from_file_location(
        "gwexpy.analysis._bruco_without_group", bruco_module.__file__
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)

    spec.loader.exec_module(module)

    assert module._FETCH_ERRORS == (OSError, RuntimeError, ValueError)


@pytest.mark.parametrize(("requested", "forwarded"), [(3, 3), (1, 1), (0, 1), (-1, 1)])
def test_worker_count_is_forwarded_as_parallel(
    install, monkeypatch, requested, forwarded
):
    fake = install(FakeSources())
    monkeypatch.setattr(Bruco, "_run_and_update_batch", lambda *a, **k: None)

    _compute(parallel=requested)

    # GWpy's GWOSC source raises for a negative thread count, so values below
    # one (serial coherence in Bruco) are forwarded as 1.
    assert fake.series_calls == [("X1:TARGET", {"parallel": forwarded})]
    assert fake.batch_calls == [
        (["X1:AUX-A", "X1:AUX-B"], {"allow_tape": True, "parallel": forwarded})
    ]


def _with_note(error: Exception, note: str) -> Exception:
    error.add_note(note)
    return error


def test_fetch_log_names_the_source_and_nested_reasons(install, caplog):
    inner = ExceptionGroup(
        "inner",
        [_with_note(ConnectionError("host down"), "Error from host-a")],
    )
    group = GetExceptionGroup(
        "failed to get data from any source",
        [
            _with_note(OSError("no frames"), "Error getting data from nds2 [1/2]"),
            _with_note(inner, "Error getting data from gwosc [2/2]"),
        ],
    )
    install(FakeSources(errors={"X1:AUX-B": group}, batch_error=_group("batch")))

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        _compute()

    assert "OSError: no frames (Error getting data from nds2 [1/2])" in caplog.text
    assert (
        "ConnectionError: host down (Error getting data from gwosc [2/2]; "
        "Error from host-a)" in caplog.text
    )


def test_fetch_log_is_bounded(install, caplog):
    sources = [
        _with_note(OSError("x" * 5000), f"Error getting data from s{i}")
        for i in range(30)
    ]
    group = GetExceptionGroup("failed to get data from any source", sources)
    install(FakeSources(errors={"X1:AUX-B": group}, batch_error=_group("batch")))

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        _compute()

    message = next(
        r.getMessage() for r in caplog.records if "X1:AUX-B:" in r.getMessage()
    )
    assert len(message) < 3000
    assert "Error getting data from s0" in message
    assert "20 more" in message


class _FailingExecutor:
    """A process pool whose chunks holding ``X1:AUX-B`` fail."""

    error: Exception

    def __init__(self, **kwargs):
        pass

    def submit(self, func, target, chunk, *args):
        future: Future = Future()
        if any(aux.name == "X1:AUX-B" for aux in chunk):
            future.set_exception(self.error)
        else:
            future.set_result(func(target, chunk, *args))
        return future

    def shutdown(self, wait=True):
        pass


@pytest.mark.parametrize(
    "error",
    [ValueError("bad chunk"), BrokenProcessPool("worker exited")],
    ids=["ValueError", "BrokenProcessPool"],
)
def test_failed_parallel_chunk_is_logged_with_its_channels(
    install, monkeypatch, caplog, error
):
    install(FakeSources())
    monkeypatch.setattr(_FailingExecutor, "error", error, raising=False)
    monkeypatch.setattr(bruco_module, "ProcessPoolExecutor", _FailingExecutor)

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        result = _compute(parallel=2)

    assert _channels(result) == {"X1:AUX-A"}
    [record] = [r for r in caplog.records if r.levelno == logging.WARNING]
    message = record.getMessage()
    assert "X1:AUX-B" in message
    assert "X1:AUX-A" not in message
    assert f"{type(error).__name__}: {error}" in message


def test_class_example_analyzes_pre_fetched_data_without_fetching(install):
    fake = install(FakeSources())
    rng = np.random.default_rng(1)
    signal = rng.normal(size=16 * 64)

    def series(name, data):
        return TimeSeries(data, t0=0, sample_rate=64, name=name)

    globs = {
        "target_ts": series("H1:CAL-DELTAL_EXTERNAL_DQ", signal),
        "aux_dict": TimeSeriesDict(
            {
                name: series(name, data)
                for name, data in (
                    ("H1:ASC-X_TR_A_NSUM_OUT_DQ", signal),
                    ("H1:PEM-CS_ACC_BSC1_ITMY_X_DQ", rng.normal(size=signal.size)),
                )
            }
        ),
    }
    example = doctest.DocTestParser().get_doctest(
        Bruco.__doc__, globs, "Bruco", None, 0
    )
    runner = doctest.DocTestRunner()
    report: list[str] = []

    runner.run(example, out=report.append)

    assert runner.failures == 0, "".join(report)
    assert fake.series_calls == []
    assert fake.batch_calls == []


class _InlineExecutor:
    """Run the submitted coherence jobs in this process."""

    def __init__(self, **kwargs):
        pass

    def submit(self, func, *args):
        future: Future = Future()
        future.set_result(func(*args))
        return future

    def shutdown(self, wait=True):
        pass


def _compute_provided(aux, parallel: int, batch_size: int = 100):
    """Scan pre-loaded auxiliary series only; ``aux`` maps names to lengths."""
    data = np.random.default_rng(1).normal(size=8 * 64)
    aux_data = TimeSeriesDict(
        {
            name: TimeSeries(data[:size], t0=0, sample_rate=64, name=name)
            for name, size in aux.items()
        }
    )
    return Bruco("X1:TARGET", []).compute(
        fftlength=1.0,
        overlap=0.5,
        parallel=parallel,
        batch_size=batch_size,
        top_n=2,
        target_data=_series("X1:TARGET"),
        aux_data=aux_data,
    )


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


@pytest.mark.parametrize(
    ("parallel", "executor"),
    [(1, None), (2, _InlineExecutor), (2, None)],
    ids=["serial", "parallel", "real-process-pool"],
)
def test_failed_channels_are_named_with_reasons(
    monkeypatch, caplog, parallel, executor
):
    if executor is not None:
        monkeypatch.setattr(bruco_module, "ProcessPoolExecutor", executor)
    # The first series has to cover the span; the other two cannot be analyzed.
    aux = {"X1:GOOD": 8 * 64, "X1:SHORT": 32, "X1:EMPTY": 0}

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        result = _compute_provided(aux, parallel)

    assert _channels(result) == {"X1:GOOD"}
    [message] = _warnings(caplog)
    assert "2 channel(s)" in message
    assert "X1:SHORT" in message
    assert "X1:EMPTY" in message
    assert "X1:GOOD" not in message
    assert "data length shorter than fftlength (X1:SHORT)" in message
    assert "no samples to compare (X1:EMPTY)" in message


@pytest.mark.parametrize("parallel", [1, 2])
def test_dropped_channel_warning_is_one_bounded_line_per_batch(
    monkeypatch, caplog, parallel
):
    monkeypatch.setattr(bruco_module, "ProcessPoolExecutor", _InlineExecutor)
    aux = {"X1:GOOD": 8 * 64} | {f"X1:SHORT-{i:03d}": 32 for i in range(59)}

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        _compute_provided(aux, parallel, batch_size=30)

    first, second = _warnings(caplog)
    assert "29 channel(s)" in first
    assert "30 channel(s)" in second
    for message in (first, second):
        assert message.count("X1:SHORT-") <= 11
        assert "more" in message
        assert len(message) < 3000


@pytest.mark.parametrize("parallel", [1, 2])
def test_no_warning_when_every_channel_is_analyzed(monkeypatch, caplog, parallel):
    monkeypatch.setattr(bruco_module, "ProcessPoolExecutor", _InlineExecutor)

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        result = _compute_provided({"X1:A": 8 * 64, "X1:B": 8 * 64}, parallel)

    assert _channels(result) == {"X1:A", "X1:B"}
    assert _warnings(caplog) == []


def test_parallel_chunk_warning_has_the_same_bounds(monkeypatch, caplog):
    class _BrokenExecutor(_InlineExecutor):
        def submit(self, func, *args):
            future: Future = Future()
            future.set_exception(BrokenProcessPool("x" * 5000))
            return future

    monkeypatch.setattr(bruco_module, "ProcessPoolExecutor", _BrokenExecutor)

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        _compute_provided({f"X1:AUX-{i:03d}": 8 * 64 for i in range(60)}, 2)

    [message] = _warnings(caplog)
    assert "60 channel(s)" in message
    assert message.count("X1:AUX-") <= 11
    assert "50 more" in message
    assert len(message) < 3000


@pytest.mark.parametrize(
    ("parallel", "start_method"),
    [(1, None), (2, "fork"), (2, "spawn")],
    ids=["serial", "fork", "spawn"],
)
def test_every_failed_channel_is_in_the_parent_debug_log(
    monkeypatch, caplog, parallel, start_method
):
    if start_method is not None:
        if start_method not in multiprocessing.get_all_start_methods():
            pytest.skip(f"{start_method} is not available")
        context = multiprocessing.get_context(start_method)
        monkeypatch.setattr(
            bruco_module,
            "ProcessPoolExecutor",
            functools.partial(ProcessPoolExecutor, mp_context=context),
        )
    names = [f"X1:SHORT-{i:03d}" for i in range(12)]
    aux = {"X1:GOOD": 8 * 64} | dict.fromkeys(names, 32)

    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        _compute_provided(aux, parallel)

    [warning] = _warnings(caplog)
    assert "and 2 more" in warning
    listed = sorted(
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.DEBUG and "Left out of the result" in r.getMessage()
    )
    assert len(listed) == len(names)
    for name, message in zip(names, listed):
        assert name in message
        assert "data length shorter than fftlength" in message


@pytest.mark.parametrize("extra_notes", [1, 50])
def test_fetch_log_keeps_the_source_note_after_long_notes(install, caplog, extra_notes):
    error = OSError("no frames")
    for _ in range(extra_notes):
        error.add_note("n" * 400)
    error.add_note("Error getting data from nds2 [1/1]")
    group = GetExceptionGroup("failed to get data from any source", [error])
    install(FakeSources(errors={"X1:AUX-B": group}, batch_error=_group("batch")))

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        _compute()

    message = next(
        r.getMessage() for r in caplog.records if "X1:AUX-B:" in r.getMessage()
    )
    assert "Error getting data from nds2 [1/1]" in message
    assert len(message) < 1500
