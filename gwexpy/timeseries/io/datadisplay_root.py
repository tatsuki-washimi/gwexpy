"""``root.datadisplay`` readers for dataDisplay ``TIME`` plots.

Use ``TimeSeriesDict.read(path, format="root.datadisplay")``. The format is
never auto-identified because ``.root`` files are shared with other readers.
"""

from __future__ import annotations

from gwpy.io.registry import default_registry as io_registry

from gwexpy.io.datadisplay_readers import read_collection, read_single
from gwexpy.io.datadisplay_root import DATADISPLAY_FORMAT

from .. import TimeSeries, TimeSeriesDict


def read_timeseriesdict_datadisplay(source, **kwargs) -> TimeSeriesDict:
    """Read every dataDisplay ``TIME`` plot into a ``TimeSeriesDict``.

    Parameters
    ----------
    source : str or path-like
        ROOT file written by dataDisplay (canvas or plain-histogram layout).
    channels : iterable of str, optional
        Channels (or histogram names with ``key="name"``) to keep.
    key : {"channel", "name"}, optional
        Dictionary key. Plots sharing a channel raise ``ValueError`` with
        ``key="channel"``; use ``key="name"`` to keep each plot.
    **kwargs
        Only ``channels`` and ``key`` are accepted; ``start``/``end`` raise
        and any other keyword raises ``TypeError``.

    Notes
    -----
    ``t0`` is the GPS time of the stored plot origin plus the lower edge of the
    time axis, and ``dt`` is the stored bin width; no rounding is applied.

    """
    return read_collection(
        source,
        plot_type="TIME",
        item_cls=TimeSeries,
        dict_cls=TimeSeriesDict,
        **kwargs,
    )


def read_timeseries_datadisplay(source, **kwargs) -> TimeSeries:
    """Read the single dataDisplay ``TIME`` plot selected by ``channels``."""
    return read_single(
        source,
        plot_type="TIME",
        item_cls=TimeSeries,
        dict_cls=TimeSeriesDict,
        **kwargs,
    )


io_registry.register_reader(
    DATADISPLAY_FORMAT, TimeSeriesDict, read_timeseriesdict_datadisplay, force=True
)
io_registry.register_reader(
    DATADISPLAY_FORMAT, TimeSeries, read_timeseries_datadisplay, force=True
)
