"""``root.datadisplay`` readers for dataDisplay ``FFTTIME`` plots.

Use ``SpectrogramDict.read(path, format="root.datadisplay")``.
"""

from __future__ import annotations

from gwpy.io.registry import default_registry as io_registry

from gwexpy.io.datadisplay_readers import read_collection, read_single
from gwexpy.io.datadisplay_root import DATADISPLAY_FORMAT

from ..collections import SpectrogramDict
from ..spectrogram import Spectrogram


def read_spectrogramdict_datadisplay(source, **kwargs) -> SpectrogramDict:
    """Read every dataDisplay ``FFTTIME`` plot into a ``SpectrogramDict``.

    Parameters
    ----------
    source : str or path-like
        ROOT file written by dataDisplay.
    channels : iterable of str, optional
        Channels (or histogram names with ``key="name"``) to keep.
    key : {"channel", "name"}, optional
        Dictionary key; duplicate keys raise ``ValueError``.
    allow_unverified_normalization : bool, optional
        See :func:`gwexpy.frequencyseries.io.datadisplay_root.read_frequencyseriesdict_datadisplay`.
    **kwargs
        Only the keywords above are accepted; ``start``/``end`` raise and any
        other keyword raises ``TypeError``.

    Notes
    -----
    Times are the lower edges of the stored time bins from the plot origin;
    frequencies are the stored bin centers. Median-normalized spectrograms
    (label ``Normalized by median``) are refused.

    dataDisplay writes the label ``<unit>/sqrt(Hz)`` on FFTTIME values whatever
    its ``hertz`` option is, and the file does not record that option, so the
    normalization cannot be confirmed from the file. Every read therefore
    issues a ``UserWarning`` and records
    ``normalization="label_only_hertz_option_unrecorded"`` in the provenance;
    the stored values are returned unchanged. ``assume_bin_rms_amplitude`` is
    not accepted here.

    """
    return read_collection(
        source,
        plot_type="FFTTIME",
        item_cls=Spectrogram,
        dict_cls=SpectrogramDict,
        **kwargs,
    )


def read_spectrogram_datadisplay(source, **kwargs) -> Spectrogram:
    """Read the single dataDisplay ``FFTTIME`` plot selected by ``channels``."""
    return read_single(
        source,
        plot_type="FFTTIME",
        item_cls=Spectrogram,
        dict_cls=SpectrogramDict,
        **kwargs,
    )


# SpectrogramDict.read is an instance method that dispatches on ``format``
# itself (see gwexpy/spectrogram/collections.py), so only the single-series
# class goes through the registry.
io_registry.register_reader(
    DATADISPLAY_FORMAT, Spectrogram, read_spectrogram_datadisplay, force=True
)
