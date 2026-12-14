import warnings

import numpy as np
import pytest
from astropy import units as u

from gwexpy.timeseries import (
    ImputeTransform,
    PCATransform,
    Pipeline,
    StandardizeTransform,
    TimeSeries,
    TimeSeriesMatrix,
)
from gwexpy.timeseries import rolling as rolling_module
from gwexpy.timeseries.collections import TimeSeriesDict, TimeSeriesList


def test_pipeline_pca_inverse_roundtrip():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    data = rng.normal(size=(3, 1, 128))
    data[0, 0, 5] = np.nan
    mat = TimeSeriesMatrix(data, dt=0.1 * u.s, t0=0.0 * u.s)

    pipe = Pipeline(
        [
            ("impute", ImputeTransform(method="mean")),
            ("standardize", StandardizeTransform()),
            ("pca", PCATransform(n_components=3)),
        ]
    )
    transformed = pipe.fit_transform(mat)
    assert isinstance(transformed, TimeSeriesMatrix)

    reconstructed = pipe.inverse_transform(transformed, strict=False)
    assert reconstructed.shape == mat.shape
    assert reconstructed.dt == mat.dt
    assert reconstructed.t0 == mat.t0

    baseline = ImputeTransform(method="mean").transform(mat)
    np.testing.assert_allclose(
        reconstructed.value,
        baseline.value,
        atol=1e-6,
        rtol=1e-3,
    )


def test_rolling_statistics_quantity_window():
    data = np.array([1.0, np.nan, 3.0, 4.0])
    ts = TimeSeries(data, dt=1.0 * u.s)

    mean_ts = ts.rolling_mean(2, nan_policy="omit")
    expected_mean = [1.0, 1.0, 3.0, 3.5]
    np.testing.assert_allclose(mean_ts.value, expected_mean, equal_nan=True)

    mean_q = ts.rolling_mean(2 * u.s, nan_policy="omit")
    np.testing.assert_allclose(mean_q.value, expected_mean, equal_nan=True)

    med_ts = ts.rolling_median(2, nan_policy="omit")
    expected_median = [1.0, 1.0, 3.0, 3.5]
    np.testing.assert_allclose(med_ts.value, expected_median, equal_nan=True)

    std_ts = ts.rolling_std(2, nan_policy="omit", ddof=0)
    expected_std = [0.0, 0.0, 0.0, 0.5]
    np.testing.assert_allclose(std_ts.value, expected_std, equal_nan=True)


# --- ImputeTransform ---


def test_impute_transform_timeseries():
    data = np.array([1.0, np.nan, 3.0, 4.0])
    ts = TimeSeries(data, dt=1.0 * u.s, unit=u.m)
    result = ImputeTransform(method="mean").transform(ts)
    assert isinstance(result, TimeSeries)
    assert not np.any(np.isnan(result.value))


def test_impute_transform_matrix():
    data = np.array([[[1.0, np.nan, 3.0], [2.0, 2.0, 2.0]]])
    mat = TimeSeriesMatrix(data, dt=1.0 * u.s, t0=0.0 * u.s)
    result = ImputeTransform(method="mean").transform(mat)
    assert isinstance(result, TimeSeriesMatrix)
    assert not np.any(np.isnan(result.value))


def test_impute_transform_dict():
    ts1 = TimeSeries([1.0, np.nan, 3.0], dt=1.0 * u.s, unit=u.m)
    ts2 = TimeSeries([np.nan, 2.0, 3.0], dt=1.0 * u.s, unit=u.m)
    td = TimeSeriesDict({"a": ts1, "b": ts2})
    result = ImputeTransform(method="mean").transform(td)
    assert isinstance(result, TimeSeriesDict)
    assert not np.any(np.isnan(result["a"].value))
    assert not np.any(np.isnan(result["b"].value))


def test_impute_transform_list():
    ts1 = TimeSeries([1.0, np.nan, 3.0], dt=1.0 * u.s, unit=u.m)
    tl = TimeSeriesList([ts1])
    result = ImputeTransform(method="mean").transform(tl)
    assert isinstance(result, TimeSeriesList)
    assert not np.any(np.isnan(result[0].value))


def test_impute_transform_unsupported_type():
    with pytest.raises(TypeError):
        ImputeTransform().transform([1, 2, 3])


# --- StandardizeTransform ---


def test_standardize_timeseries_roundtrip():
    ts = TimeSeries([1.0, 2.0, 3.0, 4.0, 5.0], dt=1.0 * u.s, unit=u.m)
    st = StandardizeTransform()
    standardized = st.fit_transform(ts)
    assert isinstance(standardized, TimeSeries)
    np.testing.assert_allclose(np.nanmean(standardized.value), 0.0, atol=1e-10)

    restored = st.inverse_transform(standardized)
    np.testing.assert_allclose(restored.value, ts.value, atol=1e-10)


def test_standardize_timeseries_robust():
    ts = TimeSeries([1.0, 2.0, 3.0, 4.0, 100.0], dt=1.0 * u.s, unit=u.m)
    st = StandardizeTransform(robust=True)
    result = st.fit_transform(ts)
    assert isinstance(result, TimeSeries)


def test_standardize_matrix_roundtrip():
    rng = np.random.default_rng(42)
    data = rng.normal(size=(2, 1, 50))
    mat = TimeSeriesMatrix(data, dt=0.1 * u.s, t0=0.0 * u.s)
    st = StandardizeTransform()
    standardized = st.fit_transform(mat)
    restored = st.inverse_transform(standardized)
    np.testing.assert_allclose(restored.value, mat.value, atol=1e-10)


def test_standardize_dict_roundtrip():
    ts1 = TimeSeries([1.0, 2.0, 3.0, 4.0, 5.0], dt=1.0 * u.s, unit=u.m)
    ts2 = TimeSeries([10.0, 20.0, 30.0, 40.0, 50.0], dt=1.0 * u.s, unit=u.m)
    td = TimeSeriesDict({"a": ts1, "b": ts2})
    st = StandardizeTransform()
    standardized = st.fit_transform(td)
    assert isinstance(standardized, TimeSeriesDict)
    restored = st.inverse_transform(standardized)
    np.testing.assert_allclose(restored["a"].value, ts1.value, atol=1e-10)


def test_standardize_list_roundtrip():
    ts1 = TimeSeries([1.0, 2.0, 3.0], dt=1.0 * u.s, unit=u.m)
    ts2 = TimeSeries([4.0, 5.0, 6.0], dt=1.0 * u.s, unit=u.m)
    tl = TimeSeriesList([ts1, ts2])
    st = StandardizeTransform()
    standardized = st.fit_transform(tl)
    assert isinstance(standardized, TimeSeriesList)
    restored = st.inverse_transform(standardized)
    np.testing.assert_allclose(restored[0].value, ts1.value, atol=1e-10)


def test_standardize_inverse_not_fitted():
    st = StandardizeTransform()
    ts = TimeSeries([1.0, 2.0, 3.0], dt=1.0 * u.s, unit=u.m)
    with pytest.raises(ValueError, match="not been fitted"):
        st.inverse_transform(ts)


def test_standardize_zero_scale():
    """Constant series should not cause division by zero."""
    ts = TimeSeries([5.0, 5.0, 5.0, 5.0], dt=1.0 * u.s, unit=u.m)
    st = StandardizeTransform()
    result = st.fit_transform(ts)
    assert np.all(np.isfinite(result.value))


# --- Pipeline: fit / transform independently ---


def test_pipeline_fit_then_transform():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(1)
    data = rng.normal(size=(2, 1, 64))
    mat = TimeSeriesMatrix(data, dt=0.1 * u.s, t0=0.0 * u.s)

    pipe = Pipeline(
        [
            ("standardize", StandardizeTransform()),
            ("pca", PCATransform(n_components=2)),
        ]
    )
    pipe.fit(mat)
    result = pipe.transform(mat)
    assert isinstance(result, TimeSeriesMatrix)


# --- Rolling Bottleneck dispatch (#1115) ---


def _explicit_slice_extremum(data, window, min_count, op):
    """Independent right-aligned explicit-slice reference."""
    func = np.min if op == "min" else np.max
    out = np.full(data.shape, np.nan, dtype=np.result_type(data, float))
    flat_in = np.asarray(data).reshape(-1, data.shape[-1])
    flat_out = out.reshape(-1, data.shape[-1])
    for row in range(flat_in.shape[0]):
        for i in range(flat_in.shape[1]):
            chunk = flat_in[row, max(0, i + 1 - window) : i + 1]
            valid = chunk[~np.isnan(chunk)]
            if valid.size >= min_count:
                flat_out[row, i] = func(valid)
    return out


def _assert_bit_equal(actual, expected):
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    finite = ~np.isnan(expected)
    if np.any(finite):
        # Exact bits (incl. signed zeros), excluding NaN payloads.
        np.testing.assert_array_equal(
            np.asarray(actual)[finite].tobytes(),
            np.asarray(expected)[finite].tobytes(),
        )


def _capture(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            return ("ok", fn(), [w.category.__name__ for w in caught])
        except Exception as exc:  # noqa: BLE001 - compared with NumPy path
            return ("error", type(exc).__name__, [w.category.__name__ for w in caught])


_ROLLING_EXTREME_DATA = np.array(
    [
        -0.0,
        0.0,
        -1.0,
        1.0,
        np.nan,
        -np.finfo(float).max,
        np.finfo(float).max,
        5e-324,
        -5e-324,
        1e308,
        -1e308,
        np.nan,
        -0.0,
        0.0,
    ],
    dtype=np.float64,
)


@pytest.mark.parametrize("op", ["min", "max"])
@pytest.mark.parametrize("window", [1, 2, 3, 5])
@pytest.mark.parametrize("backend", ["auto", "bottleneck", "numpy"])
def test_rolling_extrema_backends_match_numpy_and_explicit_slice(op, window, backend):
    ts = TimeSeries(
        _ROLLING_EXTREME_DATA.copy(), dt=1.0 * u.s, unit=u.m, name="extrema"
    )
    func = getattr(ts, f"rolling_{op}")
    result = func(window, min_count=window, backend=backend)
    expected_np = func(window, min_count=window, backend="numpy")
    expected_slice = _explicit_slice_extremum(
        _ROLLING_EXTREME_DATA, window, min_count=window, op=op
    )
    _assert_bit_equal(result.value, expected_np.value)
    _assert_bit_equal(result.value, expected_slice)


@pytest.mark.parametrize("op", ["min", "max"])
def test_rolling_extrema_signed_zero_bits(op):
    data = np.array([-0.0, 0.0, -0.0, 0.0, np.nan, -0.0])
    ts = TimeSeries(data, dt=1.0 * u.s)
    func = getattr(ts, f"rolling_{op}")
    for backend in ("auto", "bottleneck", "numpy"):
        result = func(2, backend=backend)
        _assert_bit_equal(result.value, func(2, backend="numpy").value)


def test_rolling_dispatch_monitoring(monkeypatch):
    if not rolling_module._BN_AVAILABLE:
        pytest.skip("bottleneck not available")
    calls = []
    for op in ("min", "max", "mean", "std", "median"):
        orig = getattr(rolling_module.bn, f"move_{op}")

        def make_wrapper(name, real):
            def wrapper(*args, **kwargs):
                result = real(*args, **kwargs)  # real Bottleneck, no permissive stub
                calls.append(name)  # record only on success
                return result

            return wrapper

        monkeypatch.setattr(rolling_module.bn, f"move_{op}", make_wrapper(op, orig))

    def fail_numpy(*args, **kwargs):  # pragma: no cover - must not fire
        raise AssertionError("NumPy fallback fired for an eligible dispatch")

    ts = TimeSeries([1.0, np.nan, 0.0, 3.0], dt=1.0 * u.s)
    expected_min = ts.rolling_min(2, backend="numpy").value
    expected_max = ts.rolling_max(2, backend="numpy").value

    real_numpy = rolling_module._rolling_numpy
    monkeypatch.setattr(rolling_module, "_rolling_numpy", fail_numpy)
    _assert_bit_equal(ts.rolling_min(2, backend="auto").value, expected_min)
    assert calls == ["min"]
    calls.clear()
    _assert_bit_equal(ts.rolling_max(2, backend="bottleneck").value, expected_max)
    assert calls == ["max"]
    calls.clear()
    monkeypatch.setattr(rolling_module, "_rolling_numpy", real_numpy)

    # Explicit numpy, mean/std/median, and ineligible extrema stay off
    # real Bottleneck.
    ts.rolling_min(2, backend="numpy")
    ts.rolling_mean(2, backend="auto")
    ts.rolling_median(2, backend="auto")
    ts.rolling_std(2, backend="auto")
    ts.rolling_min(2, center=True, backend="auto")
    ts.rolling_min(2, nan_policy="propagate", backend="auto")
    ts.rolling_min(99, backend="auto")
    ts.rolling_min(2, min_count=3, backend="auto")
    assert calls == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"center": True},
        {"nan_policy": "propagate"},
        {"min_count": 3},
    ],
)
@pytest.mark.parametrize("op", ["min", "max"])
def test_rolling_extrema_fallback_matches_numpy(op, kwargs):
    data = np.array([1.0, np.inf, 3.0, -np.inf, 6.0, np.nan])
    ts = TimeSeries(data, dt=1.0 * u.s)
    func = getattr(ts, f"rolling_{op}")
    auto = _capture(lambda: func(2, backend="auto", **kwargs))
    ref = _capture(lambda: func(2, backend="numpy", **kwargs))
    assert auto[0] == ref[0] == "ok"
    assert auto[2] == ref[2]
    _assert_bit_equal(auto[1].value, ref[1].value)


def test_rolling_extrema_fallback_window_exceeds_and_min_count_zero():
    ts = TimeSeries([1.0, 2.0, 3.0], dt=1.0 * u.s)
    for func_name, kwargs, window in [
        ("rolling_min", {}, 4),
        ("rolling_max", {}, 4),
        ("rolling_min", {"min_count": 0}, 2),
    ]:
        func = getattr(ts, func_name)
        auto = _capture(lambda: func(window, backend="auto", **kwargs))
        ref = _capture(lambda: func(window, backend="numpy", **kwargs))
        assert auto[0] == ref[0]
        assert auto[2] == ref[2]
        if auto[0] == "ok":
            _assert_bit_equal(auto[1].value, ref[1].value)


def test_rolling_mean_median_std_fallback_behavior_preserved():
    # Bottleneck's running mean loses this history rounding; the public
    # auto path must keep the NumPy values exactly.
    cancel = TimeSeries([1e16, 1.0, -1e16, 1.0, 1.0, 1.0, 1.0, 1.0], dt=1.0 * u.s)
    result = cancel.rolling_mean(3, backend="auto")
    expected = cancel.rolling_mean(3, backend="numpy")
    _assert_bit_equal(result.value, expected.value)
    np.testing.assert_allclose(result.value[-3:], [1.0, 1.0, 1.0])

    # ddof >= valid count: NumPy warns (Degrees of freedom <= 0); the
    # warning must survive the auto path.
    data = TimeSeries([np.nan, 1.0, np.nan, 4.0, 5.0], dt=1.0 * u.s)
    auto = _capture(lambda: data.rolling_std(3, ddof=1, backend="auto"))
    ref = _capture(lambda: data.rolling_std(3, ddof=1, backend="numpy"))
    assert auto[0] == ref[0] == "ok"
    assert auto[2] == ref[2]
    _assert_bit_equal(auto[1].value, ref[1].value)

    # Median signed-zero behaviour must match the NumPy reference
    # exactly (Bottleneck differs here; controls documented this).
    zeros = TimeSeries([-0.0, 0.0], dt=1.0 * u.s)
    med = zeros.rolling_median(1, backend="auto")
    _assert_bit_equal(med.value, zeros.rolling_median(1, backend="numpy").value)


def test_rolling_extrema_float32_dtype_matches_numpy():
    # Both paths use result_type(arr, float) (measured float64 for
    # float32 input on NumPy 1.26.4 and 2.4.6).  Assert agreement with
    # the runtime's own semantics, not a hard-coded promotion.
    data = np.array([1.0, -0.0, 2.0, np.nan, -1.0], dtype=np.float32)
    ts = TimeSeries(data, dt=1.0 * u.s, unit=u.m)
    for op in ("min", "max"):
        func = getattr(ts, f"rolling_{op}")
        auto = func(2, backend="auto")
        ref = func(2, backend="numpy")
        assert auto.value.dtype == ref.value.dtype == np.result_type(data, float)
        _assert_bit_equal(auto.value, ref.value)


def test_rolling_extrema_public_metadata_and_input_unchanged():
    data = np.array([-0.0, 1.0, np.nan, 3.0], dtype=np.float64)
    original = data.copy()
    ts = TimeSeries(data, dt=2.0 * u.s, unit=u.m, name="meta", t0=10.0 * u.s)
    result = ts.rolling_min(2, backend="auto")
    assert result.unit == ts.unit
    assert result.dt == ts.dt
    assert result.name == ts.name
    assert result.x0 == ts.x0
    assert result.dtype == ts.rolling_min(2, backend="numpy").dtype
    np.testing.assert_array_equal(data.view(np.uint8), original.view(np.uint8))

    mat_data = np.array([[[-0.0, 1.0, np.nan], [2.0, -1.0, 0.0]]], dtype=np.float64)
    mat_original = mat_data.copy()
    mat = TimeSeriesMatrix(mat_data, dt=1.0 * u.s, t0=5.0 * u.s)
    mat_result = mat.rolling_max(2, backend="auto")
    mat_expected = mat.rolling_max(2, backend="numpy")
    assert isinstance(mat_result, TimeSeriesMatrix)
    assert mat_result.dt == mat.dt
    assert mat_result.t0 == mat.t0
    _assert_bit_equal(mat_result.value, mat_expected.value)
    _assert_bit_equal(mat_result.value, _explicit_slice_extremum(mat_data, 2, 1, "max"))
    np.testing.assert_array_equal(mat_data.view(np.uint8), mat_original.view(np.uint8))

    ts_a = TimeSeries([1.0, np.nan, -0.0], dt=1.0 * u.s, unit=u.m, name="a")
    ts_b = TimeSeries([2.0, -1.0, 0.0], dt=1.0 * u.s, unit=u.s, name="b")
    td = TimeSeriesDict({"a": ts_a, "b": ts_b})
    dict_result = td.rolling_min(2, backend="auto")
    assert isinstance(dict_result, TimeSeriesDict)
    assert list(dict_result.keys()) == ["a", "b"]
    assert dict_result["a"].unit == u.m
    assert dict_result["b"].unit == u.s
    _assert_bit_equal(
        dict_result["a"].value, ts_a.rolling_min(2, backend="numpy").value
    )
    tl = TimeSeriesList([ts_a, ts_b])
    list_result = tl.rolling_max(2, backend="auto")
    assert isinstance(list_result, TimeSeriesList)
    assert [item.name for item in list_result] == [item.name for item in tl]
    _assert_bit_equal(list_result[1].value, ts_b.rolling_max(2, backend="numpy").value)
    np.testing.assert_array_equal(ts_a.value, np.array([1.0, np.nan, -0.0]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("op", ["min", "max"])
@pytest.mark.parametrize("backend", ["auto", "bottleneck"])
@pytest.mark.parametrize(
    "values",
    [
        [0.0] * 16 + [-0.0],
        [-0.0] + [0.0] * 16,
    ],
)
def test_rolling_extrema_negative_zero_long_window_parity(
    dtype, op, backend, values, monkeypatch
):
    # Long-window signed-zero tie (#1129 review): Bottleneck's sign for
    # the tie differs from NumPy's on some kernels, and NumPy's own
    # tie sign is kernel-dependent, so no absolute sign is asserted.
    # What must hold portably is exact bitwise parity with the live
    # public NumPy reference, via deliberate fallback: a Bottleneck
    # spy that fails the test if the fast path is ever taken makes
    # this independent of either kernel's tie choice.
    if not rolling_module._BN_AVAILABLE:
        pytest.skip("bottleneck not available")

    def fail_bottleneck(*args, **kwargs):  # pragma: no cover - must not fire
        raise AssertionError("Bottleneck fired for a negative-zero input")

    monkeypatch.setattr(rolling_module.bn, f"move_{op}", fail_bottleneck)
    data = np.array(values, dtype=dtype)
    ts = TimeSeries(data.copy(), dt=1.0 * u.s)
    func = getattr(ts, f"rolling_{op}")
    result = func(17, backend=backend)
    expected = func(17, backend="numpy")
    _assert_bit_equal(result.value, expected.value)


def test_rolling_extrema_int_subclass_min_count_keeps_reference_semantics():
    class WeirdInt(int):
        def __int__(self):
            return 2

    ts = TimeSeries([1.0, np.nan, 3.0], dt=1.0 * u.s)
    auto = ts.rolling_min(2, min_count=WeirdInt(1), backend="auto")
    expected = ts.rolling_min(2, min_count=WeirdInt(1), backend="numpy")
    _assert_bit_equal(auto.value, expected.value)
    # Reference semantics use the stored value 1, not int(value) == 2.
    np.testing.assert_allclose(auto.value, [1.0, 1.0, 3.0])


def test_rolling_extrema_nonstandard_center_keeps_reference_semantics():
    mat = TimeSeriesMatrix(np.empty((0, 1, 3)), dt=1.0 * u.s, t0=0.0 * u.s)
    result = mat.rolling_min(2, center=np.array([True, False]), backend="auto")
    assert result.shape == (0, 1, 3)
    assert (
        result.shape
        == mat.rolling_min(2, center=np.array([True, False]), backend="numpy").shape
    )

    ts = TimeSeries([1.0, 2.0, 3.0], dt=1.0 * u.s)
    auto = _capture(lambda: ts.rolling_min(2, center=np.array([]), backend="auto"))
    ref = _capture(lambda: ts.rolling_min(2, center=np.array([]), backend="numpy"))
    assert auto[0] == ref[0]
    assert auto[2] == ref[2]
    if auto[0] == "ok":
        _assert_bit_equal(auto[1].value, ref[1].value)
    else:
        # NumPy 2.x: truthiness of an empty array raises instead of
        # warning; the reference exception is preserved exactly.
        assert auto[1] == ref[1] == "ValueError"


def test_rolling_nan_policy_reference_evaluation_preserved():
    # The reference dispatch evaluated ``nan_policy == "omit"`` (with
    # short-circuit) before anything else, even for empty inputs.
    # Nonstandard nan_policy values must keep those side effects under
    # auto/bottleneck, and stay unevaluated under explicit numpy.
    if not rolling_module._BN_AVAILABLE:
        pytest.skip("bottleneck not available")
    mat = TimeSeriesMatrix(np.empty((0, 1, 3)), dt=1.0 * u.s, t0=0.0 * u.s)

    with pytest.raises(ValueError):
        mat.rolling_min(2, nan_policy=np.array(["omit", "propagate"]), backend="auto")
    assert mat.rolling_min(
        2, nan_policy=np.array(["omit", "propagate"]), backend="numpy"
    ).shape == (0, 1, 3)

    class RaisingEqStr(str):
        def __eq__(self, other):
            raise RuntimeError("boom-eq")

    with pytest.raises(RuntimeError, match="boom-eq"):
        mat.rolling_min(2, nan_policy=RaisingEqStr("omit"), backend="auto")
    assert mat.rolling_min(
        2, nan_policy=RaisingEqStr("omit"), backend="numpy"
    ).shape == (0, 1, 3)

    # Empty-array nan_policy: one reference warning on NumPy 1.26,
    # a ValueError on NumPy 2.x; explicit numpy never evaluates it.
    auto = _capture(lambda: mat.rolling_min(2, nan_policy=np.array([]), backend="auto"))
    ref_np = _capture(
        lambda: mat.rolling_min(2, nan_policy=np.array([]), backend="numpy")
    )
    assert ref_np[0] == "ok" and ref_np[1].shape == (0, 1, 3) and ref_np[2] == []
    if auto[0] == "ok":
        assert auto[1].shape == (0, 1, 3)
        assert auto[2] == ["DeprecationWarning"]
    else:
        assert auto[1] == "ValueError"
        assert auto[2] == []
