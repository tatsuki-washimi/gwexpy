"""Data acquisition behaviour of ``Bruco.compute``.

``TimeSeries.get`` and ``TimeSeriesDict.get`` are replaced in every test, so
nothing here contacts a data server.
"""

from __future__ import annotations

import importlib.util
import logging
import sys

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
