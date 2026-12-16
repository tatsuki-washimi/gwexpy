"""Tests for PyTorch interop adapter."""

import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gwexpy.interop import base as interop_base
from gwexpy.interop.torch_ import from_torch, to_torch
from gwexpy.timeseries import TimeSeries


def _make_ts(n=100):
    return TimeSeries(
        np.random.default_rng(42).standard_normal(n),
        t0=1000000000.0,
        dt=0.01,
        unit="m",
        name="test",
    )


class TestToTorch:
    def test_returns_tensor(self):
        ts = _make_ts()
        t = to_torch(ts)
        assert isinstance(t, torch.Tensor)
        assert t.shape == (100,)

    def test_values_preserved(self):
        ts = _make_ts()
        t = to_torch(ts)
        np.testing.assert_allclose(t.numpy(), ts.value)

    def test_dtype_override(self):
        ts = _make_ts()
        t = to_torch(ts, dtype=torch.float32)
        assert t.dtype == torch.float32

    def test_requires_grad(self):
        ts = _make_ts()
        t = to_torch(ts, requires_grad=True, dtype=torch.float64)
        assert t.requires_grad

    def test_copy_flag(self):
        ts = _make_ts()
        t = to_torch(ts, copy=True)
        assert isinstance(t, torch.Tensor)


class TestFromTorch:
    def test_roundtrip(self):
        ts = _make_ts()
        t = to_torch(ts, dtype=torch.float64)
        ts2 = from_torch(TimeSeries, t, t0=ts.t0, dt=ts.dt, unit="m")
        np.testing.assert_allclose(ts2.value, ts.value)

    def test_metadata(self):
        t = torch.randn(50, dtype=torch.float64)
        ts = from_torch(TimeSeries, t, t0=12345.0, dt=0.002, unit="V")
        assert np.isclose(ts.t0.value, 12345.0)
        assert np.isclose(ts.dt.value, 0.002)
        assert str(ts.unit) == "V"

    def test_2d_tensor_raises(self):
        t = torch.randn(3, 50, dtype=torch.float64)
        with pytest.raises(ValueError, match="multi-channel"):
            from_torch(TimeSeries, t, t0=0.0, dt=0.01, unit="V")


def _record_array_extraction(monkeypatch):
    original = interop_base.to_plain_array
    calls = []

    def record(data, copy=False):
        calls.append(copy)
        return original(data, copy=copy)

    monkeypatch.setattr(interop_base, "to_plain_array", record)
    return calls


@pytest.mark.parametrize(
    "dtype",
    [
        np.float16,
        np.float32,
        np.float64,
        np.complex64,
        np.complex128,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.bool_,
    ],
)
def test_copy_true_explicit_cpu_uses_direct_tensor_copy(dtype, monkeypatch):
    source = np.arange(8).astype(dtype)
    calls = _record_array_extraction(monkeypatch)

    result = to_torch(source, device="cpu", copy=True)

    assert calls == []
    assert result.device.type == "cpu"
    assert result.dtype == torch.from_numpy(source).dtype
    np.testing.assert_array_equal(result.numpy(), source)
    assert result.is_leaf


def test_copy_true_fast_path_isolated_in_both_directions():
    source = np.arange(8, dtype=np.float64)
    result = to_torch(source, device=torch.device("cpu"), copy=True)
    original_source = source.copy()
    original_result = result.numpy().copy()

    result[0] = -10.0
    assert np.array_equal(source, original_source)
    source[1] = -20.0
    assert np.array_equal(result.numpy()[1:], original_result[1:])


@pytest.mark.parametrize(
    "source_factory,device,exception_type",
    [
        pytest.param(
            lambda: np.arange(4, dtype=np.float64), None, None, id="implicit-device"
        ),
        pytest.param(lambda: np.empty(0, dtype=np.float64), "cpu", None, id="empty"),
        pytest.param(lambda: _readonly_array(), "cpu", None, id="readonly"),
        pytest.param(lambda: _unaligned_array(), "cpu", None, id="unaligned"),
        pytest.param(
            lambda: np.arange(4, dtype=">f8"),
            "cpu",
            ValueError,
            id="nonnative-byteorder",
        ),
        pytest.param(
            lambda: np.arange(4, dtype=np.longdouble),
            "cpu",
            TypeError,
            id="unsupported-dtype",
        ),
        pytest.param(
            lambda: np.arange(4, dtype=np.dtype(np.float64, metadata={"tag": "x"})),
            "cpu",
            None,
            id="dtype-metadata",
        ),
        pytest.param(
            lambda: _unusual_singleton_stride_array(),
            "cpu",
            None,
            id="singleton-stride",
        ),
        pytest.param(lambda: _ndarray_subclass(), "cpu", None, id="ndarray-subclass"),
        pytest.param(lambda: _make_ts(4), "cpu", None, id="timeseries"),
    ],
)
def test_copy_true_ineligible_inputs_keep_legacy_extraction(
    source_factory, device, exception_type, monkeypatch
):
    source = source_factory()
    calls = _record_array_extraction(monkeypatch)

    kwargs = {} if device is None else {"device": device}
    if exception_type is None:
        result = to_torch(source, copy=True, **kwargs)
        assert result.shape == source.shape
    else:
        with pytest.raises(exception_type):
            to_torch(source, copy=True, **kwargs)

    assert calls == [True]


def _readonly_array():
    result = np.arange(4, dtype=np.float64)
    result.flags.writeable = False
    return result


def _unaligned_array():
    storage = bytearray(1 + 4 * np.dtype(np.float64).itemsize)
    return np.ndarray((4,), dtype=np.float64, buffer=storage, offset=1)


def _unusual_singleton_stride_array():
    return np.lib.stride_tricks.as_strided(
        np.arange(4, dtype=np.float64), shape=(1, 4), strides=(128, 8)
    )


def _ndarray_subclass():
    class ArraySubclass(np.ndarray):
        pass

    return np.arange(4, dtype=np.float64).view(ArraySubclass)


@pytest.mark.parametrize("scope", ["scoped", "global"])
def test_implicit_meta_device_uses_legacy_fallback(scope, monkeypatch):
    source = np.arange(4, dtype=np.float64)
    calls = _record_array_extraction(monkeypatch)
    previous_context = getattr(torch._GLOBAL_DEVICE_CONTEXT, "device_context", None)

    try:
        if scope == "scoped":
            with torch.device("meta"):
                result = to_torch(source, copy=True)
        else:
            torch.set_default_device("meta")
            result = to_torch(source, copy=True)
    finally:
        previous_device = None if previous_context is None else previous_context.device
        torch.set_default_device(previous_device)

    assert calls == [True]
    assert result.device.type == "meta"
    assert result.shape == source.shape


@pytest.mark.parametrize("mode_kind", ["function", "dispatch"])
def test_active_torch_modes_use_legacy_fallback(mode_kind, monkeypatch):
    calls = _record_array_extraction(monkeypatch)
    source = np.arange(4, dtype=np.float64)

    if mode_kind == "function":

        class PassThrough(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        mode = PassThrough()
    else:

        class PassThrough(torch.utils._python_dispatch.TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        mode = PassThrough()

    with mode:
        result = to_torch(source, device="cpu", copy=True)

    assert calls == [True]
    assert result.device.type == "cpu"


def test_copy_false_keeps_legacy_sharing():
    source = np.arange(8, dtype=np.float64)
    result = to_torch(source, copy=False)

    result[0] = -10.0
    assert source[0] == -10.0
    source[1] = -20.0
    assert result[1].item() == -20.0


@pytest.mark.parametrize(
    "source",
    [
        np.arange(4, dtype=np.float64),
        np.arange(6, dtype=np.float32).reshape(2, 3),
        np.array(2.5, dtype=np.float64),
    ],
    ids=["vector", "matrix", "scalar"],
)
def test_copy_true_direct_path_preserves_canonical_shape_and_strides(source):
    result = to_torch(source, device="cpu", copy=True)

    assert tuple(result.shape) == source.shape
    assert tuple(result.stride()) == tuple(
        stride // source.itemsize for stride in source.strides
    )
    np.testing.assert_array_equal(result.numpy(), source)


def test_copy_true_direct_path_forwards_dtype_and_gradient_options():
    source = np.arange(4, dtype=np.float64)

    result = to_torch(
        source,
        device="cpu",
        dtype=torch.float32,
        requires_grad=True,
        copy=True,
    )

    assert result.dtype == torch.float32
    assert result.device.type == "cpu"
    assert result.requires_grad
    assert result.is_leaf
    np.testing.assert_array_equal(result.detach().numpy(), source.astype(np.float32))


def test_copy_false_readonly_keeps_legacy_warning_and_sharing():
    source = _readonly_array()
    previous_warn_always = torch.is_warn_always_enabled()

    try:
        torch.set_warn_always(False)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            to_torch(source, copy=False)

        # PyTorch's NumPy warning is once-only unless warn_always is enabled.
        torch.set_warn_always(True)
        with pytest.warns(UserWarning, match="NumPy array is not writable"):
            result = to_torch(source, copy=False)
    finally:
        torch.set_warn_always(previous_warn_always)

    assert result.data_ptr() == source.__array_interface__["data"][0]
    assert torch.is_warn_always_enabled() is previous_warn_always


def test_copy_true_negative_stride_keeps_legacy_values_and_contiguous_output(
    monkeypatch,
):
    source = np.arange(8, dtype=np.float64)[::-1]
    calls = _record_array_extraction(monkeypatch)

    result = to_torch(source, device="cpu", copy=True)

    assert calls == [True]
    assert tuple(result.stride()) == (1,)
    np.testing.assert_array_equal(result.numpy(), source)


@pytest.mark.parametrize(
    "source_factory",
    [
        lambda: np.arange(4, dtype=">f8"),
        lambda: np.arange(4, dtype=np.longdouble),
    ],
    ids=["nonnative-byteorder", "unsupported-dtype"],
)
def test_fallback_errors_match_legacy_conversion(source_factory):
    source = source_factory()
    original = interop_base.to_plain_array

    def legacy():
        data = original(source, copy=True)
        return torch.tensor(data, device="cpu", dtype=None, requires_grad=False)

    with pytest.raises(Exception) as baseline:
        legacy()
    with pytest.raises(type(baseline.value)) as actual:
        to_torch(source, device="cpu", copy=True)

    assert str(actual.value) == str(baseline.value)


def test_truthy_copy_object_keeps_legacy_evaluation_order(monkeypatch):
    class CopyFlag:
        def __init__(self):
            self.calls = []

        def __bool__(self):
            self.calls.append(len(self.calls) + 1)
            return len(self.calls) == 1

    source = np.arange(4, dtype=np.float64)
    copy_flag = CopyFlag()
    calls = _record_array_extraction(monkeypatch)

    result = to_torch(source, device="cpu", copy=copy_flag)

    assert copy_flag.calls == [1, 2]
    assert calls == [copy_flag]
    assert result.device.type == "cpu"
    np.testing.assert_array_equal(result.numpy(), source)


@pytest.mark.parametrize("dispatch_key", ["PreDispatch", "PythonDispatcher"])
def test_dispatcher_hooks_see_legacy_staging_not_caller_storage(
    dispatch_key, monkeypatch
):
    from torch._dispatch.python import enable_python_dispatcher
    from torch._subclasses.schema_check_mode import SchemaCheckMode
    from torch.overrides import _get_current_function_mode
    from torch.utils._python_dispatch import _get_current_dispatch_mode

    class StopAtLiftFresh(RuntimeError):
        pass

    source = np.arange(16, dtype=np.float64)
    caller_pointer = source.__array_interface__["data"][0]
    stage_pointers = []
    original = interop_base.to_plain_array

    def record_staging(data, copy=False):
        result = original(data, copy=copy)
        if copy:
            stage_pointers.append(result.__array_interface__["data"][0])
        return result

    monkeypatch.setattr(interop_base, "to_plain_array", record_staging)
    hook_pointers = []
    library = torch.library.Library("aten", "IMPL", dispatch_key)

    def intercept_lift_fresh(tensor):
        hook_pointers.append(tensor.data_ptr())
        raise StopAtLiftFresh

    library.impl("lift_fresh", intercept_lift_fresh)

    if dispatch_key == "PreDispatch":
        mode = SchemaCheckMode()
        mode._dispatch_key = torch._C.DispatchKey.PreDispatch

        def invoke():
            with mode:
                assert _get_current_dispatch_mode() is None
                assert _get_current_function_mode() is None
                to_torch(source, device="cpu", copy=True)

    else:

        def invoke():
            with enable_python_dispatcher():
                assert _get_current_dispatch_mode() is None
                assert _get_current_function_mode() is None
                to_torch(source, device="cpu", copy=True)

    with pytest.raises(StopAtLiftFresh):
        invoke()

    assert len(stage_pointers) == 1
    assert hook_pointers == stage_pointers
    assert hook_pointers[0] != caller_pointer
    del library
