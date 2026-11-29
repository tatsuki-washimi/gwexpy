"""Container builders shared by the ``root.datadisplay`` registry adapters.

Each builder maps one decoded dataDisplay plot onto a gwexpy container while
keeping the stored axes and values unchanged:

* ``TIME`` → ``TimeSeries``: ``t0`` is the GPS time of the plot origin plus the
  lower edge of the time axis; ``dt`` is the stored bin width.
* ``FFT`` → ``FrequencySeries``: frequencies are the stored bin centers (no DC
  bin is added); ``epoch`` is the GPS time dataDisplay attaches to the
  spectrum, which marks the **end of the latest data** used.
* ``FFTTIME`` → ``Spectrogram``: times are the lower edges of the stored time
  bins measured from the plot origin; frequencies are the stored bin centers.

The only numerical change ever made is the explicit, opt-in conversion of
``<unit>/Hz``-labelled FFT values to an ASD (``assume_bin_rms_amplitude``),
whose assumption, original label and factor are kept in the provenance.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from gwexpy.io.datadisplay_root import (
    DATADISPLAY_FORMAT,
    DataDisplayPlot,
    bin_rms_to_asd,
    is_unverified_normalization,
    plot_gps,
    plot_value_unit,
    read_datadisplay_plots,
    select_plots,
)
from gwexpy.io.time_selection import reject_time_selection
from gwexpy.io.utils import set_provenance

_EPOCH_REFERENCE = {
    "TIME": "start_of_time_axis",
    "FFT": "end_of_latest_data",
    "FFTTIME": "start_of_time_axis",
}


def _normalization(plot: DataDisplayPlot, unverified: bool) -> str:
    if unverified:
        return "unverified"
    if plot.plot_type == "FFTTIME":
        # dataDisplay always labels FFTTIME values "<unit>/sqrt(Hz)", even when
        # its 'hertz' option changes the computation; the file does not record
        # that option, so the label cannot confirm the normalization.
        return "label_only_hertz_option_unrecorded"
    return "as_labelled"


def _provenance(
    plot: DataDisplayPlot,
    unverified: bool,
    conversion: dict[str, Any] | None = None,
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "format": DATADISPLAY_FORMAT,
        "storage": plot.storage,
        "root_class": plot.root_class,
        "histogram_name": plot.name,
        "plot_title": plot.title,
        "plot_type": plot.plot_type,
        "unit_label": plot.value_label,  # always the label as stored
        "time_string": plot.time_string,
        "epoch_reference": _EPOCH_REFERENCE[plot.plot_type or "TIME"],
        "normalization": _normalization(plot, unverified),
    }
    if conversion is not None:
        info["normalization"] = "converted_assumed_bin_rms_to_asd"
        info["conversion"] = conversion
    return info


def _regular(axis, plot: DataDisplayPlot, what: str):
    if not axis.is_regular:
        raise ValueError(
            f"root.datadisplay: plot {plot.name!r} has a variable-width {what} "
            "axis, which cannot be represented without resampling"
        )
    return axis


def _build_timeseries(cls, plot: DataDisplayPlot, opts) -> Any:
    axis = _regular(plot.x, plot, "time")
    unit = plot_value_unit(plot)
    series = cls(
        plot.values,
        t0=plot_gps(plot) + axis.low,
        dt=axis.width,
        unit=unit,
        name=plot.channel,
        channel=plot.channel,
    )
    set_provenance(series, _provenance(plot, False))
    return series


def _build_frequencyseries(cls, plot: DataDisplayPlot, opts) -> Any:
    unit = plot_value_unit(plot, **opts)
    values: np.ndarray = plot.values
    conversion = None
    if opts.get("assume_bin_rms_amplitude") and is_unverified_normalization(plot):
        values, conversion = bin_rms_to_asd(plot)
        conversion["result_unit"] = str(unit)
        warnings.warn(
            f"root.datadisplay: plot {plot.name!r} labelled "
            f"{plot.value_label!r} was divided by sqrt(df) = "
            f"{conversion['divisor']:.6g} to give an ASD in {unit}, assuming "
            "the stored values are RMS amplitudes per frequency bin; this "
            "assumption is not verified",
            UserWarning,
            stacklevel=3,
        )
    kwargs: dict[str, Any] = {}
    if plot.x.is_regular:
        kwargs.update(f0=plot.x.low + 0.5 * plot.x.width, df=plot.x.width)
    else:
        kwargs.update(frequencies=plot.x.bin_centers())
    series = cls(
        values,
        epoch=plot_gps(plot),
        unit=unit,
        name=plot.channel,
        channel=plot.channel,
        **kwargs,
    )
    set_provenance(
        series,
        _provenance(plot, is_unverified_normalization(plot), conversion),
    )
    return series


def _build_spectrogram(cls, plot: DataDisplayPlot, opts) -> Any:
    taxis = _regular(plot.x, plot, "time")
    unit = plot_value_unit(plot, **opts)
    # dataDisplay writes "<unit>/sqrt(Hz)" on FFTTIME values whatever its
    # 'hertz' option is, and the file does not record that option.
    warnings.warn(
        f"root.datadisplay: FFTTIME plot {plot.name!r} is labelled "
        f"{plot.value_label!r} but "
        "dataDisplay writes that label regardless of its 'hertz' option, which "
        "the file does not record; the normalization is unverified. The stored "
        "values are returned unchanged",
        UserWarning,
        stacklevel=3,
    )
    kwargs: dict[str, Any] = {}
    faxis = plot.y
    if faxis is None:
        raise ValueError(
            f"root.datadisplay: FFTTIME plot {plot.name!r} is not two-dimensional"
        )
    if faxis.is_regular:
        kwargs.update(f0=faxis.low + 0.5 * faxis.width, df=faxis.width)
    else:
        kwargs.update(frequencies=faxis.bin_centers())
    spec = cls(
        np.asarray(plot.values),
        t0=plot_gps(plot) + taxis.low,
        dt=taxis.width,
        unit=unit,
        name=plot.channel,
        channel=plot.channel,
        **kwargs,
    )
    set_provenance(spec, _provenance(plot, is_unverified_normalization(plot)))
    return spec


_BUILDERS = {
    "TIME": _build_timeseries,
    "FFT": _build_frequencyseries,
    "FFTTIME": _build_spectrogram,
}


def read_collection(
    source,
    *,
    plot_type: str,
    item_cls,
    dict_cls,
    channels=None,
    key: str = "channel",
    allow_unverified_normalization: bool | None = None,
    assume_bin_rms_amplitude: bool | None = None,
    **kwargs,
):
    """Read all plots of one type into ``dict_cls`` keyed without overwriting."""
    reject_time_selection(DATADISPLAY_FORMAT, kwargs)
    for selector in ("start", "end"):
        kwargs.pop(selector, None)  # explicit None is not a request
    if plot_type == "TIME":
        if allow_unverified_normalization is not None:
            kwargs["allow_unverified_normalization"] = allow_unverified_normalization
        if assume_bin_rms_amplitude is not None:
            kwargs["assume_bin_rms_amplitude"] = assume_bin_rms_amplitude
    elif plot_type == "FFTTIME" and assume_bin_rms_amplitude is not None:
        # FFTTIME values are always labelled <unit>/sqrt(Hz): nothing to convert.
        kwargs["assume_bin_rms_amplitude"] = assume_bin_rms_amplitude
    if kwargs:
        raise TypeError(
            f"root.datadisplay {plot_type} reader got unexpected keyword "
            f"arguments: {sorted(kwargs)}"
        )
    if allow_unverified_normalization and assume_bin_rms_amplitude:
        raise ValueError(
            "allow_unverified_normalization and assume_bin_rms_amplitude are "
            "mutually exclusive: keep the stored label, or convert under the "
            "bin-RMS assumption"
        )
    if channels is not None:
        channels = tuple([channels] if isinstance(channels, str) else channels)
    opts: dict[str, bool] = {}
    if plot_type == "FFT":
        opts = {
            "allow_unverified_normalization": bool(allow_unverified_normalization),
            "assume_bin_rms_amplitude": bool(assume_bin_rms_amplitude),
        }
    elif plot_type == "FFTTIME":
        opts = {"allow_unverified_normalization": bool(allow_unverified_normalization)}
    plots = read_datadisplay_plots(source)
    selected = select_plots(plots, plot_type, channels=channels, key=key)
    if not selected:
        available = sorted(
            {
                str(p.channel if key == "channel" else p.name)
                for p in plots
                if p.plot_type == plot_type
            }
        )
        raise ValueError(
            f"root.datadisplay: no {plot_type} plot matched in {source!s} "
            f"(available: {available})"
        )
    builder = _BUILDERS[plot_type]
    result = dict_cls()
    for label, plot in selected.items():
        result[label] = builder(item_cls, plot, opts)
    set_provenance(
        result,
        {
            "format": DATADISPLAY_FORMAT,
            "plot_type": plot_type,
            "key": key,
            "channels": list(result.keys()),
        },
    )
    return result


def read_single(source, *, plot_type: str, item_cls, dict_cls, **kwargs):
    """Read exactly one plot of ``plot_type``; refuse to pick one silently."""
    result = read_collection(
        source, plot_type=plot_type, item_cls=item_cls, dict_cls=dict_cls, **kwargs
    )
    if len(result) != 1:
        found = list(result.keys())
        raise ValueError(
            f"root.datadisplay: expected exactly one {plot_type} plot, found "
            f"{len(found)} {found}; select one with channels=..."
        )
    return next(iter(result.values()))
