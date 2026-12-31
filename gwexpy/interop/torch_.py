"""Interoperability with PyTorch tensors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, TypeVar, Union

import numpy as np

from ._optional import require_optional

if TYPE_CHECKING:
    import torch

    from gwexpy.timeseries import TimeSeries

T = TypeVar("T", bound="TimeSeries")

__all__ = ["to_torch", "from_torch"]


_DIRECT_COPY_DTYPES = frozenset(
    np.dtype(dtype)
    for dtype in (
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
    )
)


def _torch_modes_are_inactive(torch: Any) -> bool:
    """Return False when PyTorch mode state cannot be checked safely."""
    try:
        from torch._ops import (
            _get_current_dispatch_mode_pre_dispatch,
            _len_torch_dispatch_stack_pre_dispatch,
            mode_stack_state_for_pre_dispatch,
        )
        from torch.overrides import (
            _get_current_function_mode,
            _get_current_function_mode_stack,
        )
        from torch.utils._python_dispatch import (
            _get_current_dispatch_mode,
            _get_current_dispatch_mode_stack,
        )

        pre_dispatch_state = mode_stack_state_for_pre_dispatch()
        if (
            _get_current_function_mode() is not None
            or _get_current_function_mode_stack()
            or _get_current_dispatch_mode() is not None
            or _get_current_dispatch_mode_stack()
            or _get_current_dispatch_mode_pre_dispatch() is not None
            or _len_torch_dispatch_stack_pre_dispatch() != 0
            or pre_dispatch_state.count() != 0
        ):
            return False

        dispatch_key = torch._C.DispatchKey
        for key in (dispatch_key.PreDispatch, dispatch_key.PythonDispatcher):
            if torch._C._dispatch_tls_is_dispatch_key_included(
                key
            ) or torch._C._dispatch_tls_is_dispatch_key_excluded(key):
                return False
        return True
    except Exception:
        return False


def _can_direct_cpu_copy(torch: Any, series: Any, device: Any) -> bool:
    """Check the narrow case where torch.tensor can copy the source directly."""
    try:
        if type(series) is not np.ndarray:
            return False
        if type(device) is str:
            explicit_cpu = device == "cpu"
        elif isinstance(device, torch.device):
            explicit_cpu = device.type == "cpu" and device.index is None
        else:
            explicit_cpu = False
        if not explicit_cpu or not _torch_modes_are_inactive(torch):
            return False

        dtype = series.dtype
        if (
            series.size == 0
            or not series.flags.writeable
            or not series.flags.aligned
            or not series.flags.c_contiguous
            or not dtype.isnative
            or dtype.metadata is not None
            or dtype not in _DIRECT_COPY_DTYPES
        ):
            return False

        expected_strides = []
        stride = dtype.itemsize
        for dimension in reversed(series.shape):
            expected_strides.append(stride)
            stride *= dimension
        return series.strides == tuple(reversed(expected_strides))
    except Exception:
        return False


def to_torch(
    series: Union[TimeSeries, Any],
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
    requires_grad: bool = False,
    copy: bool = False,
) -> torch.Tensor:
    """Convert a series to a PyTorch tensor.

    Parameters
    ----------
    series : TimeSeries or array-like
        Input data.
    device : str or torch.device, optional
        Target device.
    dtype : torch.dtype, optional
        Target dtype.
    requires_grad : bool, optional
        Whether to track gradients.
    copy : bool, optional
        If True, always copy data; otherwise share memory if possible.

    Returns
    -------
    torch.Tensor
        The converted tensor.

    """
    torch = require_optional("torch")
    if copy is True and _can_direct_cpu_copy(torch, series, device):
        data = series
    else:
        from .base import to_plain_array

        data = to_plain_array(series, copy=copy)

    if copy:
        tensor = torch.tensor(
            data, device=device, dtype=dtype, requires_grad=requires_grad
        )
    else:
        tensor = torch.as_tensor(data, device=device, dtype=dtype)
        if requires_grad:
            tensor.requires_grad_(True)

    return tensor


def from_torch(
    cls: type[T],
    tensor: torch.Tensor,
    t0: Any,
    dt: Any,
    unit: Optional[str] = None,
) -> T:
    """Create a TimeSeries from a PyTorch tensor.

    Parameters
    ----------
    cls : type
        TimeSeries class to instantiate.
    tensor : torch.Tensor
        Input tensor.
    t0 : Quantity or float
        Start time.
    dt : Quantity or float
        Sample interval.
    unit : str or Unit, optional
        Data unit.

    Returns
    -------
    TimeSeries
        The created time series.

    """
    # Safe handle for conjugate and negative resolving which might not be present in all versions
    # or relevant for all tensor types.
    t = tensor.detach().cpu()
    if hasattr(t, "resolve_conj"):
        t = t.resolve_conj()
    if hasattr(t, "resolve_neg"):
        t = t.resolve_neg()
    data = t.numpy()
    if data.ndim != 1:
        raise ValueError(
            f"from_torch expects a 1-D tensor for a single TimeSeries, got shape "
            f"{tuple(data.shape)}; for multi-channel tensors use TimeSeriesMatrix/"
            "TimeSeriesDict or index a single row."
        )
    return cls(data, t0=t0, dt=dt, unit=unit)
