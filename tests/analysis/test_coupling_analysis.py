import logging
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from astropy import units as u
from gwpy.plot.axes import Axes
from matplotlib import pyplot as plt

from gwexpy.analysis.coupling import (
    CouplingFunctionAnalysis,
    CouplingResult,
    PercentileThreshold,
    RatioThreshold,
    _process_single_target,
    estimate_coupling,
)
from gwexpy.frequencyseries import FrequencySeries
from gwexpy.timeseries import TimeSeries, TimeSeriesDict


def test_compute_with_percentile_threshold():
    # Setup data
    fs = 100.0
    duration = 5.0
    t = np.arange(0, duration, 1 / fs)

    # Witness (High injection, low background)
    wit_inj = TimeSeries(np.random.normal(0, 10, len(t)), sample_rate=fs, name="WIT")
    wit_bkg = TimeSeries(np.random.normal(0, 1, len(t)), sample_rate=fs, name="WIT")

    # Target (High injection, low background)
    tgt_inj = TimeSeries(np.random.normal(0, 10, len(t)), sample_rate=fs, name="TGT")
    tgt_bkg = TimeSeries(np.random.normal(0, 1, len(t)), sample_rate=fs, name="TGT")

    data_inj = TimeSeriesDict({"WIT": wit_inj, "TGT": tgt_inj})
    data_bkg = TimeSeriesDict({"WIT": wit_bkg, "TGT": tgt_bkg})

    analysis = CouplingFunctionAnalysis()
    # Use PercentileThreshold for witness
    # This should trigger _build_bkg_segment_table internally
    res = analysis.compute(
        data_inj,
        data_bkg,
        fftlength=1.0,
        threshold_witness=PercentileThreshold(percentile=50, factor=1.0),
        n_jobs=1,
    )

    # Should return a single CouplingResult if only one target
    from gwexpy.analysis.coupling import CouplingResult

    assert isinstance(res, CouplingResult)
    assert res.target_name == "TGT"
    assert len(res.cf.value) > 0


def test_compute_parallel():
    # Ensure st.materialize() works for Parallel joblib calls
    pytest.importorskip("joblib")
    fs = 100.0
    duration = 5.0
    t = np.arange(0, duration, 1 / fs)

    data_inj = TimeSeriesDict(
        {
            "WIT": TimeSeries(
                np.random.normal(0, 10, len(t)), sample_rate=fs, name="WIT"
            ),
            "T1": TimeSeries(
                np.random.normal(0, 10, len(t)), sample_rate=fs, name="T1"
            ),
            "T2": TimeSeries(
                np.random.normal(0, 10, len(t)), sample_rate=fs, name="T2"
            ),
        }
    )
    data_bkg = TimeSeriesDict(
        {
            "WIT": TimeSeries(
                np.random.normal(0, 1, len(t)), sample_rate=fs, name="WIT"
            ),
            "T1": TimeSeries(np.random.normal(0, 1, len(t)), sample_rate=fs, name="T1"),
            "T2": TimeSeries(np.random.normal(0, 1, len(t)), sample_rate=fs, name="T2"),
        }
    )

    analysis = CouplingFunctionAnalysis()
    # Explicitly use PercentileThreshold to trigger the materialize path
    res = analysis.compute(
        data_inj,
        data_bkg,
        fftlength=1.0,
        threshold_witness=PercentileThreshold(),
        n_jobs=2,
    )
    assert isinstance(res, dict)
    assert len(res) == 2
    assert "T1" in res
    assert "T2" in res


def test_compute_passes_bkg_table_to_target_percentile_threshold():
    class RecordingPercentileThreshold(PercentileThreshold):
        def __init__(self):
            super().__init__(percentile=50, factor=1.0)
            self.seen_bkg_tables = []

        def threshold(self, psd_inj, psd_bkg, raw_bkg=None, **kwargs):
            self.seen_bkg_tables.append(kwargs.get("bkg_table"))
            return super().threshold(psd_inj, psd_bkg, raw_bkg=raw_bkg, **kwargs)

    fs = 100.0
    duration = 5.0
    t = np.arange(0, duration, 1 / fs)

    rng = np.random.default_rng(123)
    data_inj = TimeSeriesDict(
        {
            "WIT": TimeSeries(rng.normal(0, 10, len(t)), sample_rate=fs, name="WIT"),
            "TGT": TimeSeries(rng.normal(0, 10, len(t)), sample_rate=fs, name="TGT"),
        }
    )
    data_bkg = TimeSeriesDict(
        {
            "WIT": TimeSeries(rng.normal(0, 1, len(t)), sample_rate=fs, name="WIT"),
            "TGT": TimeSeries(rng.normal(0, 1, len(t)), sample_rate=fs, name="TGT"),
        }
    )

    threshold_target = RecordingPercentileThreshold()
    analysis = CouplingFunctionAnalysis()
    analysis.compute(
        data_inj,
        data_bkg,
        fftlength=1.0,
        threshold_witness=RatioThreshold(2.0),
        threshold_target=threshold_target,
        n_jobs=1,
    )

    assert threshold_target.seen_bkg_tables
    assert all(table is not None for table in threshold_target.seen_bkg_tables)


def test_target_threshold_internal_attribute_error_is_not_suppressed():
    class BrokenThreshold(RatioThreshold):
        def check(self, psd_inj, psd_bkg, **kwargs):
            return np.zeros_like(psd_inj.value, dtype=bool)

        def threshold(self, psd_inj, psd_bkg, **kwargs):
            raise AttributeError("broken threshold calculation")

    rng = np.random.default_rng(42)

    def series(scale, name):
        return TimeSeries(rng.normal(size=500) * scale, sample_rate=100, name=name)

    injection = TimeSeriesDict({"WIT": series(10, "WIT"), "TGT": series(1, "TGT")})
    background = TimeSeriesDict({"WIT": series(1, "WIT"), "TGT": series(1, "TGT")})
    with pytest.raises(AttributeError, match="broken threshold calculation"):
        CouplingFunctionAnalysis().compute(
            injection,
            background,
            fftlength=1,
            threshold_witness=RatioThreshold(2),
            threshold_target=BrokenThreshold(2),
            n_jobs=1,
        )


def test_cf_unit_fallback_is_logged_as_warning(caplog):
    """A failed CF unit derivation must be visible, not only a debug record (#789)."""
    frequencies = np.arange(1.0, 9.0)
    psd_kwargs = {"frequencies": frequencies, "unit": u.V**2 / u.Hz}
    injected = FrequencySeries(np.full(8, 4.0), **psd_kwargs)
    background = FrequencySeries(np.ones(8), **psd_kwargs)
    target_injected = SimpleNamespace(unit=u.V, psd=lambda **_: injected)
    target_background = SimpleNamespace(unit=u.V, psd=lambda **_: background)
    # Astropy cannot divide a unit by an arbitrary object: TypeError.
    witness = SimpleNamespace(unit=object())

    with caplog.at_level(logging.WARNING, logger="gwexpy.analysis.coupling"):
        processed = _process_single_target(
            "TGT",
            target_injected,
            target_background,
            {},
            injected,
            background,
            np.ones(8, dtype=bool),
            injected.value - background.value,
            "WIT",
            witness,
            witness,
            RatioThreshold(2.0),
            {},
            1.0,
            0.0,
            None,
        )

    records = [r for r in caplog.records if "CF unit" in r.getMessage()]
    assert [r.levelno for r in records] == [logging.WARNING]
    assert records[0].exc_info is not None
    assert "TGT" in records[0].getMessage()
    # The result is still returned. Its fallback unit is undecided (#789), so it
    # is deliberately not asserted here.
    assert processed is not None
    np.testing.assert_allclose(processed[1].cf.value, 1.0, rtol=1e-12)


def _v_ct_signals():
    """Synthetic witness (ct) / target (V) pair with finite CF and UL bins."""
    rate = 128
    t = np.arange(4096) / rate
    r = np.random.default_rng(63)
    w_tone = 5 * np.sin(2 * np.pi * 13 * t) + 5 * np.sin(2 * np.pi * 27 * t)
    t_tone = 2 * np.sin(2 * np.pi * 13 * t)
    w_b = r.normal(0, 0.2, t.size)
    t_b = r.normal(0, 0.2, t.size)
    w_i = w_b + w_tone
    t_i = t_b + t_tone

    def signals(w, target):
        return TimeSeriesDict(
            {
                "W": TimeSeries(
                    w, unit=u.ct, sample_rate=rate, t0=1_000_000_000, name="W"
                ),
                "T": TimeSeries(
                    target, unit=u.V, sample_rate=rate, t0=1_000_000_000, name="T"
                ),
            }
        )

    return signals(w_i, t_i), signals(w_b, t_b)


def _captured_projections(result, xlim):
    plot_line = Axes.plot
    captured = {}

    def record(ax, *args, **kwargs):
        if kwargs.get("label") in ("Projection", "Projection UL"):
            captured[kwargs["label"]] = (args[0].unit, args[0].value.copy())
        return plot_line(ax, *args, **kwargs)

    with patch.object(Axes, "plot", record):
        figure = result.plot(xlim=xlim)
    plt.close(figure)
    assert set(captured) == {"Projection", "Projection UL"}
    return captured


def test_drop_cf_units_default_and_opt_in(tmp_path):
    data_inj, data_bkg = _v_ct_signals()
    settings = dict(
        witness="W", fftlength=1, threshold_witness=4, threshold_target=4, n_jobs=1
    )
    default = estimate_coupling(data_inj, data_bkg, **settings)
    dropped = estimate_coupling(data_inj, data_bkg, drop_cf_units=True, **settings)

    # Default keeps the physical unit and has finite CF / UL bins.
    assert default.cf.unit == u.V / u.ct
    assert default.cf_ul.unit == u.V / u.ct
    assert np.isfinite(default.cf.value[13])
    assert np.isfinite(default.cf_ul.value[27])
    assert getattr(default, "_dropped_cf_unit", None) is None

    # Opt-in only relabels CF / UL; values, axes, mask, and PSDs are unchanged.
    assert dropped.cf.unit == u.dimensionless_unscaled
    assert dropped.cf_ul.unit == u.dimensionless_unscaled
    assert dropped._dropped_cf_unit == u.V / u.ct
    for name in ("cf", "cf_ul"):
        original, output = getattr(default, name), getattr(dropped, name)
        np.testing.assert_array_equal(output.value, original.value)
        np.testing.assert_array_equal(
            output.frequencies.value, original.frequencies.value
        )
    np.testing.assert_array_equal(dropped.valid_mask, default.valid_mask)
    for key in (
        "psd_witness_inj",
        "psd_witness_bkg",
        "psd_target_inj",
        "psd_target_bkg",
    ):
        original, output = getattr(default, key), getattr(dropped, key)
        assert output.unit == original.unit
        np.testing.assert_array_equal(output.value, original.value)

    # Physical projections in plot() are identical, with or without cropping,
    # and plotting does not mutate the stored (dropped) CF unit.
    for xlim in (None, (9, 30)):
        expected = _captured_projections(default, xlim)
        actual = _captured_projections(dropped, xlim)
        for label in expected:
            assert actual[label][0] == expected[label][0] == u.V / u.Hz**0.5
            np.testing.assert_array_equal(actual[label][1], expected[label][1])
        assert dropped.cf.unit == u.dimensionless_unscaled
        assert dropped.cf_ul.unit == u.dimensionless_unscaled

    # CSV export writes values only, so it is preserved under the opt-in.
    default_csv = tmp_path / "default.csv"
    dropped_csv = tmp_path / "dropped.csv"
    default.to_csv(default_csv)
    dropped.to_csv(dropped_csv)
    assert dropped_csv.read_text() == default_csv.read_text()


def test_plot_without_dropped_unit_uses_stored_cf_unit():
    """Legacy (pre-opt-in) results have no private unit; plot() must still work."""
    frequencies = np.arange(1.0, 9.0)
    wit_psd = FrequencySeries(np.ones(8), frequencies=frequencies, unit=u.ct**2 / u.Hz)
    tgt_psd = FrequencySeries(np.ones(8), frequencies=frequencies, unit=u.V**2 / u.Hz)
    result = CouplingResult(
        cf=FrequencySeries(
            np.ones(8), frequencies=frequencies, unit=u.dimensionless_unscaled
        ),
        cf_ul=FrequencySeries(
            np.ones(8), frequencies=frequencies, unit=u.dimensionless_unscaled
        ),
        psd_witness_inj=wit_psd,
        psd_witness_bkg=wit_psd,
        psd_target_inj=tgt_psd,
        psd_target_bkg=tgt_psd,
        valid_mask=np.ones(8, dtype=bool),
        witness_name="W",
        target_name="T",
    )
    assert getattr(result, "_dropped_cf_unit", None) is None
    # Simulate an old pickle, which predates the opt-in attribute entirely.
    delattr(result, "_dropped_cf_unit")
    assert not hasattr(result, "_dropped_cf_unit")
    captured = _captured_projections(result, None)
    for unit, values in captured.values():
        assert unit == u.ct / u.Hz**0.5
        np.testing.assert_array_equal(values, np.ones(8))
