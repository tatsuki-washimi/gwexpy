"""Tests for MetPy interop.

Uses mock xarray DataArrays with _metpy_axis attributes. Does NOT require
MetPy to be installed.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pytest
from astropy import units as u

xr = pytest.importorskip("xarray")

from gwexpy.fields import ScalarField
from gwexpy.interop.metpy_ import from_metpy_dataarray

NT, NX, NY, NZ = 3, 4, 5, 6


def _make_metpy_da(
    nt=NT,
    nx=NX,
    ny=NY,
    nz=NZ,
    units="kelvin",
) -> Any:
    """Simulate a MetPy-dequantified DataArray with _metpy_axis attrs."""
    data = np.random.default_rng(42).random((nt, nx, ny, nz))
    da = xr.DataArray(
        data,
        dims=("time", "x", "y", "z"),
        coords={
            "time": np.arange(nt, dtype=float),
            "x": np.linspace(0, 100, nx),
            "y": np.linspace(0, 200, ny),
            "z": np.linspace(0, 10, nz),
        },
        attrs={"units": units},
    )
    da["time"].attrs["_metpy_axis"] = "time"
    da["x"].attrs["_metpy_axis"] = "x"
    da["y"].attrs["_metpy_axis"] = "y"
    da["z"].attrs["_metpy_axis"] = "vertical"
    return da


def _make_2d_metpy_da(nx=NX, ny=NY) -> Any:
    data = np.random.default_rng(0).random((nx, ny))
    da = xr.DataArray(
        data,
        dims=("x", "y"),
        coords={
            "x": np.linspace(0, 100, nx),
            "y": np.linspace(0, 200, ny),
        },
        attrs={"units": "m/s"},
    )
    da["x"].attrs["_metpy_axis"] = "x"
    da["y"].attrs["_metpy_axis"] = "y"
    return da


class TestFromMetpyDataarray:
    def test_returns_scalarfield(self):
        da = _make_metpy_da()
        sf = from_metpy_dataarray(ScalarField, da, dequantify=False)
        assert isinstance(sf, ScalarField)

    def test_shape_4d(self):
        da = _make_metpy_da()
        sf = from_metpy_dataarray(ScalarField, da, dequantify=False)
        assert sf.shape == (NT, NX, NY, NZ)

    def test_unit_preserved(self):
        da = _make_metpy_da(units="m/s")
        sf = from_metpy_dataarray(ScalarField, da, dequantify=False)
        assert sf.unit is not None
        assert "m" in str(sf.unit)

    def test_axis0_domain(self):
        da = _make_metpy_da()
        sf = from_metpy_dataarray(
            ScalarField, da, dequantify=False, axis0_domain="time"
        )
        assert sf.axis0_domain == "time"

    def test_2d_padded(self):
        da = _make_2d_metpy_da()
        sf = from_metpy_dataarray(ScalarField, da, dequantify=False)
        assert sf.ndim == 4
        assert 1 in sf.shape  # at least one singleton

    def test_pint_unit_conversion(self):
        """If units look like Pint, they are converted to astropy."""
        da = _make_metpy_da(units="meter / second")
        sf = from_metpy_dataarray(ScalarField, da, dequantify=False)
        assert sf.unit is not None

    def test_spatial_coords(self):
        da = _make_metpy_da()
        sf = from_metpy_dataarray(ScalarField, da, dequantify=False)
        ax1 = np.asarray(
            sf._axis1_index.value
            if hasattr(sf._axis1_index, "value")
            else sf._axis1_index
        )
        np.testing.assert_allclose(ax1, np.linspace(0, 100, NX))


def test_dequantify_failure_is_not_suppressed(monkeypatch):
    from types import SimpleNamespace

    from gwexpy.interop import metpy_ as module

    def fail():
        raise RuntimeError("dequantify failed")

    data = SimpleNamespace(metpy=SimpleNamespace(dequantify=fail), attrs={})
    monkeypatch.setattr(module, "from_xarray_field", lambda *args, **kwargs: object())
    with pytest.raises(RuntimeError, match="dequantify failed"):
        from_metpy_dataarray(ScalarField, data)


class TestPintUnitConversionFallback:
    """Pint failures fall back to the astropy parser without hiding bugs (#792)."""

    @pytest.mark.parametrize(
        ("units", "expected"),
        [
            ("m s-1", u.m / u.s),
            ("kg m-2 s-1", u.kg / u.m**2 / u.s),
            ("/m", u.m**-1),
        ],
    )
    def test_astropy_parses_unit_rejected_by_pint(self, units, expected, caplog):
        pytest.importorskip("pint")
        with caplog.at_level(logging.DEBUG, logger="gwexpy.interop.metpy_"):
            sf = from_metpy_dataarray(
                ScalarField, _make_metpy_da(units=units), dequantify=False
            )
        assert sf.unit == expected
        records = [r for r in caplog.records if r.name == "gwexpy.interop.metpy_"]
        assert len(records) == 1
        assert units in records[0].getMessage()
        assert records[0].exc_info is not None

    @pytest.mark.parametrize(
        "units", ["not_a_unit_xyz", "m^^2", "m(", "m/", "1/0", "degF"]
    )
    def test_unparseable_unit_still_warns_and_returns_a_field(self, units):
        pytest.importorskip("pint")
        with pytest.warns(UserWarning, match="Could not parse unit string"):
            sf = from_metpy_dataarray(
                ScalarField, _make_metpy_da(units=units), dequantify=False
            )
        assert isinstance(sf, ScalarField)

    def test_unexpected_converter_error_propagates(self, monkeypatch):
        pytest.importorskip("pint")

        def broken(_unit):
            raise RuntimeError("converter bug")

        monkeypatch.setattr("gwexpy.utils.units.pint_unit_to_astropy_unit", broken)
        with pytest.raises(RuntimeError, match="converter bug"):
            from_metpy_dataarray(ScalarField, _make_metpy_da(), dequantify=False)
