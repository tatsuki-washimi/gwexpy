"""Interoperate with MetPy xarray data arrays.

---------------------

Interoperability with MetPy xarray DataArrays.

MetPy uses Pint quantities via ``.metpy.quantify()`` / ``.metpy.dequantify()``
and CF Convention axis attributes (``_metpy_axis``).  This module strips the
Pint layer, converts units to astropy via :mod:`gwexpy.utils.units`, and
delegates to :func:`gwexpy.interop.xarray_.from_xarray_field`.

References
----------
https://unidata.github.io/MetPy/latest/

"""

from __future__ import annotations

import logging
import tokenize
from typing import Any, Literal

from gwexpy.fields import ScalarField

from ._optional import require_optional
from .xarray_ import from_xarray_field

logger = logging.getLogger(__name__)

__all__ = ["from_metpy_dataarray"]


def _convert_pint_unit_attr(da: Any, unit_str: Any, pint: Any) -> Any:
    """Rewrite ``da.attrs["units"]`` in astropy notation when Pint can parse it.

    Valid CF strings such as ``"m s-1"`` are not valid Pint expressions, so a
    Pint failure is expected; the attribute is then kept for
    :func:`from_xarray_field`, which warns when astropy cannot parse it either.
    """
    from gwexpy.utils.units import pint_unit_to_astropy_unit  # noqa: PLC0415

    try:
        ureg = pint.UnitRegistry()
        astropy_unit = pint_unit_to_astropy_unit(ureg.Unit(unit_str))
    except (
        pint.errors.PintError,
        ValueError,
        TypeError,
        ArithmeticError,
        # Pint's expression parser raises these two for malformed strings
        # such as "m/" and "m(".
        AssertionError,
        tokenize.TokenError,
    ):
        logger.debug(
            "Pint could not convert unit %r; it is left for the astropy parser.",
            unit_str,
            exc_info=True,
        )
        return da
    return da.assign_attrs(units=str(astropy_unit))


def from_metpy_dataarray(
    cls: type,
    da: Any,
    *,
    dequantify: bool = True,
    axis0_domain: Literal["time", "frequency"] = "time",
) -> ScalarField:
    """Convert a MetPy-enhanced ``xarray.DataArray`` to a ``ScalarField``.

    MetPy attaches Pint units to data arrays via ``.metpy.quantify()``.  This
    function strips the Pint layer (``dequantify``) and converts the unit to
    ``astropy.units`` before creating a ScalarField.

    Parameters
    ----------
    cls : type
        ``ScalarField`` class.
    da : xarray.DataArray
        MetPy-enhanced DataArray.  May have Pint-backed data or plain
        ``float64`` data with a ``"units"`` attribute.
    dequantify : bool, default True
        Call ``.metpy.dequantify()`` to strip Pint units and move them to
        ``attrs["units"]``.  Set to ``False`` if the array is already plain.
    axis0_domain : {"time", "frequency"}, default "time"
        Physical domain of axis0.

    Returns
    -------
    ScalarField

    Notes
    -----
    MetPy must be installed for full functionality, but the converter also
    works with plain xarray DataArrays that have ``"units"`` and
    ``"_metpy_axis"`` attributes.

    """
    require_optional("xarray")

    # Dequantify: strip Pint wrapper if present
    if dequantify and hasattr(da, "metpy"):
        da = da.metpy.dequantify()

    # Try to convert Pint unit string → astropy
    unit_str = da.attrs.get("units")
    if unit_str is not None:
        try:
            import pint  # noqa: PLC0415
        except ImportError:
            # Pint is optional: plain arrays are parsed by from_xarray_field.
            logger.debug("Pint is not installed; unit %r is kept.", unit_str)
        else:
            da = _convert_pint_unit_attr(da, unit_str, pint)

    return from_xarray_field(cls, da, axis0_domain=axis0_domain)
