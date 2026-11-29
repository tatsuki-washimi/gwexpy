"""``root.datadisplay`` readers for dataDisplay ``FFT`` plots.

Use ``FrequencySeriesDict.read(path, format="root.datadisplay")``.
"""

from __future__ import annotations

from gwpy.io.registry import default_registry as io_registry

from gwexpy.io.datadisplay_readers import read_collection, read_single
from gwexpy.io.datadisplay_root import DATADISPLAY_FORMAT

from ..collections import FrequencySeriesDict
from ..frequencyseries import FrequencySeries


def read_frequencyseriesdict_datadisplay(source, **kwargs) -> FrequencySeriesDict:
    """Read every dataDisplay ``FFT`` plot into a ``FrequencySeriesDict``.

    Parameters
    ----------
    source : str or path-like
        ROOT file written by dataDisplay.
    channels : iterable of str, optional
        Channels (or histogram names with ``key="name"``) to keep.
    key : {"channel", "name"}, optional
        Dictionary key; duplicate keys raise ``ValueError``.
    allow_unverified_normalization : bool, optional
        Spectra labelled ``<unit>/Hz`` are refused by default because the
        normalization of dataDisplay's ``hertz`` mode is not confirmed. With
        ``True`` the stored values and label are kept unchanged and a warning
        is issued.
    assume_bin_rms_amplitude : bool, optional
        Explicit conversion of ``<unit>/Hz``-labelled spectra to an ASD in
        ``<unit>/sqrt(Hz)``. The stored values are assumed to be RMS
        amplitudes per frequency bin and are divided by ``sqrt(df)``, with
        ``df`` the stored bin width. The assumption comes from a numerical
        comparison with the TIME plot of one real sample; it is not confirmed
        from the dataDisplay or Frv source, so a warning is issued. The
        original label, assumption and factor are kept in the provenance
        (``_gwexpy_io["conversion"]``). Mutually exclusive with
        ``allow_unverified_normalization``; plots not labelled ``/Hz`` are
        read unchanged. No PSD conversion or other correction is applied.
    **kwargs
        Only the keywords above are accepted; ``start``/``end`` raise and any
        other keyword raises ``TypeError``.

    Notes
    -----
    Frequencies are the stored bin centers; dataDisplay omits the DC bin and
    none is added. ``epoch`` is the GPS time dataDisplay attaches to the
    spectrum: the **end** of the latest data used, not the start.

    """
    return read_collection(
        source,
        plot_type="FFT",
        item_cls=FrequencySeries,
        dict_cls=FrequencySeriesDict,
        **kwargs,
    )


def read_frequencyseries_datadisplay(source, **kwargs) -> FrequencySeries:
    """Read the single dataDisplay ``FFT`` plot selected by ``channels``."""
    return read_single(
        source,
        plot_type="FFT",
        item_cls=FrequencySeries,
        dict_cls=FrequencySeriesDict,
        **kwargs,
    )


io_registry.register_reader(
    DATADISPLAY_FORMAT,
    FrequencySeriesDict,
    read_frequencyseriesdict_datadisplay,
    force=True,
)
io_registry.register_reader(
    DATADISPLAY_FORMAT, FrequencySeries, read_frequencyseries_datadisplay, force=True
)
