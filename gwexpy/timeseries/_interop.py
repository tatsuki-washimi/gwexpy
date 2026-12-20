"""Interoperability methods for TimeSeries.

This module provides interoperability with other libraries as a mixin class:
- Data Science: pandas, xarray
- Storage bridges: HDF5 groups, SQLite, Zarr stores, NetCDF4 datasets
- Domain Specific: obspy, astropy, mne, pydub, librosa
- Computational: torch, tensorflow, jax, cupy, dask
"""

from __future__ import annotations

from operator import index
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from astropy import units as u

from gwexpy.types.mixin import InteropMixin

from ._typing import TimeSeriesAttrs

if TYPE_CHECKING:
    from .collections import TimeSeriesDict


class TimeSeriesInteropMixin(TimeSeriesAttrs, InteropMixin):
    """Mixin class providing interoperability methods for TimeSeries.

    This mixin is designed to be combined with TimeSeriesCore to create
    the full TimeSeries class.
    """

    # ===============================
    # pandas
    # ===============================

    def to_pandas(
        self,
        index: Literal["datetime", "utc_datetime", "seconds", "gps"] = "datetime",
        *,
        name: str | None = None,
        copy: bool = False,
    ) -> Any:
        """Convert TimeSeries to pandas.Series.

        Parameters
        ----------
        index : str, default "datetime"
            Index type: legacy "datetime", explicit UTC-scale "utc_datetime",
            "seconds" (unix), or "gps".
        name : str, optional
            Name for the pandas Series.
        copy : bool, default False
            Whether to guarantee a copy.

        Returns
        -------
        pandas.Series

        """
        from gwexpy.interop import to_pandas_series

        return to_pandas_series(cast(Any, self), index=index, name=name, copy=copy)

    @classmethod
    def from_pandas(
        cls,
        series: Any,
        *,
        unit: Any | None = None,
        t0: Any = None,
        dt: Any = None,
        channel: Any | None = None,
        name: Any | None = None,
    ) -> Any:
        """Create TimeSeries from pandas.Series.

        Parameters
        ----------
        series : pandas.Series
            Input series.
        unit : Unit, optional
            Physical unit of the data.
        t0 : Quantity or float, optional
            Start time.
        dt : Quantity or float, optional
            Sample interval.
        channel : str or Channel, optional
            Channel to assign (a plain Series cannot carry one).
        name : str, optional
            Name to assign (overrides ``series.name``).

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_pandas_series

        return from_pandas_series(
            cast(Any, cls),
            series,
            unit=unit,
            t0=t0,
            dt=dt,
            channel=channel,
            name=name,
        )

    # ===============================
    # polars
    # ===============================

    def to_polars(
        self,
        name: str | None = None,
        as_dataframe: bool = True,
        times: str = "time",
        time_unit: str = "datetime",
    ) -> Any:
        """Convert TimeSeries to polars object.

        Parameters
        ----------
        name : str, optional
            Name for the polars Series/Column.
        as_dataframe : bool, default True
            If True, returns a DataFrame with a time column.
            If False, returns a raw Series of values.
        times : str, default "time"
            Name of the time column (only if as_dataframe=True).
        time_unit : str, default "datetime"
            Format of the time column: "datetime", "gps", or "unix".

        Returns
        -------
        polars.DataFrame or polars.Series

        """
        if as_dataframe:
            from gwexpy.interop import to_polars_dataframe

            return to_polars_dataframe(self, index_column=times, time_unit=time_unit)
        else:
            from gwexpy.interop import to_polars_series

            return to_polars_series(self, name=name)

    @classmethod
    def from_polars(
        cls,
        data: Any,
        times: str | None = "time",
        unit: Any | None = None,
        *,
        channel: Any | None = None,
        name: Any | None = None,
        t0: Any | None = None,
        dt: Any | None = None,
    ) -> Any:
        """Create TimeSeries from polars.DataFrame or polars.Series.

        Parameters
        ----------
        data : polars.DataFrame or polars.Series
            Input data.
        times : str, optional
            If data is a DataFrame, name of the column to use as time.
        unit : Unit, optional
            Physical unit.
        channel, name : optional
            Metadata to assign (a polars object cannot carry channel/name).
        t0, dt : optional
            Timing to assign for a plain Series; ignored for a DataFrame, where
            they are inferred from the time column.

        Returns
        -------
        TimeSeries

        """
        import polars as pl

        if isinstance(data, pl.DataFrame):
            from gwexpy.interop import from_polars_dataframe

            return from_polars_dataframe(
                cls, data, index_column=times, unit=unit, channel=channel, name=name
            )
        else:
            from gwexpy.interop import from_polars_series

            return from_polars_series(
                cls, data, unit=unit, t0=t0, dt=dt, channel=channel, name=name
            )

    # ===============================
    # ROOT
    # ===============================

    def to_tgraph(self, error: Any | None = None) -> Any:
        """Convert to ROOT TGraph or TGraphErrors.

        Parameters
        ----------
        error : Series, Quantity, or array-like, optional
            Error bars for the y-axis.

        Returns
        -------
        ROOT.TGraph or ROOT.TGraphErrors

        """
        from gwexpy.interop import to_tgraph

        return to_tgraph(self, error=error)

    def to_th1d(self, error: Any | None = None) -> Any:
        """Convert to ROOT TH1D.

        Parameters
        ----------
        error : Series, Quantity, or array-like, optional
            Bin errors.

        Returns
        -------
        ROOT.TH1D

        """
        from gwexpy.interop import to_th1d

        return to_th1d(self, error=error)

    @classmethod
    def from_root(cls, obj: Any, return_error: bool = False) -> Any:
        """Create TimeSeries from ROOT TGraph or TH1.

        Parameters
        ----------
        obj : ROOT.TGraph or ROOT.TH1
            Input ROOT object.
        return_error : bool, default False
            If True, return (series, error_series).

        Returns
        -------
        TimeSeries or tuple of TimeSeries

        """
        from gwexpy.interop import from_root

        return from_root(cls, obj, return_error=return_error)

    # ===============================
    # xarray
    # ===============================

    def to_xarray(
        self,
        time_coord: Literal["datetime", "utc_datetime", "seconds", "gps"] = "datetime",
    ) -> Any:
        """Convert to xarray.DataArray.

        Parameters
        ----------
        time_coord : str
            Time representation. ``"utc_datetime"`` converts absolute GPS
            instants to timezone-naive UTC datetime64 coordinates with
            microsecond precision. An observed leap second that cannot be
            represented as a datetime raises.

        Returns
        -------
        xarray.DataArray

        """
        from gwexpy.interop import to_xarray

        return to_xarray(cast(Any, self), time_coord=time_coord)

    @classmethod
    def from_xarray(
        cls,
        da: Any,
        *,
        unit: Any | None = None,
        channel: Any | None = None,
        name: Any | None = None,
    ) -> Any:
        """Create TimeSeries from xarray.DataArray.

        Parameters
        ----------
        da : xarray.DataArray
            Input DataArray.
        unit : Unit, optional
            Physical unit (overrides any stored attribute).
        channel : str or Channel, optional
            Channel to assign when absent from the DataArray attributes.
        name : str, optional
            Name to assign when absent from the DataArray.

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_xarray

        return from_xarray(cast(Any, cls), da, unit=unit, channel=channel, name=name)

    # ===============================
    # HDF5
    # ===============================

    def to_hdf5_dataset(
        self,
        group: Any,
        path: str,
        *,
        overwrite: bool = False,
        compression: str | None = None,
        compression_opts: Any = None,
    ) -> None:
        """Write to HDF5 group/dataset.

        Parameters
        ----------
        group : h5py.Group or h5py.File
            Target group.
        path : str
            Dataset path within group.
        overwrite : bool
            Whether to overwrite existing dataset.
        compression : str, optional
            Compression filter.
        compression_opts : int, optional
            Compression level.

        """
        from gwexpy.interop import to_hdf5

        to_hdf5(
            cast(Any, self),
            group,
            path,
            overwrite=overwrite,
            compression=compression,
            compression_opts=compression_opts,
        )

    @classmethod
    def from_hdf5_dataset(
        cls,
        group: Any,
        path: str,
        *,
        unit: Any | None = None,
        channel: Any | None = None,
        name: Any | None = None,
        t0: Any | None = None,
        dt: Any | None = None,
    ) -> Any:
        """Read from HDF5 group/dataset.

        Parameters
        ----------
        group : h5py.Group or h5py.File
            Source group.
        path : str
            Dataset path.
        unit, channel, name, t0, dt : optional
            Metadata to assign when absent from the dataset attributes; an
            explicit value takes priority over a stored attribute.

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_hdf5

        return from_hdf5(
            cast(Any, cls),
            group,
            path,
            unit=unit,
            channel=channel,
            name=name,
            t0=t0,
            dt=dt,
        )

    # ===============================
    # obspy
    # ===============================

    def to_obspy(
        self, *, stats_extra: dict[str, Any] | None = None, dtype: Any = None
    ) -> Any:
        """Convert to obspy.Trace.

        Parameters
        ----------
        stats_extra : dict, optional
            Extra stats to add to the Trace.
        dtype : dtype, optional
            Output data type.

        Returns
        -------
        obspy.Trace

        """
        from gwexpy.interop import to_obspy_trace

        return to_obspy_trace(cast(Any, self), stats_extra=stats_extra, dtype=dtype)

    def to_obspy_trace(
        self, *, stats_extra: dict[str, Any] | None = None, dtype: Any = None
    ) -> Any:
        """Alias for to_obspy()."""
        return self.to_obspy(stats_extra=stats_extra, dtype=dtype)

    @classmethod
    def from_obspy(
        cls,
        tr: Any,
        *,
        unit: Any | None = None,
        name_policy: str = "id",
        gap_policy: Literal["nan"] | None = None,
    ) -> Any:
        """Create TimeSeries from obspy.Trace.

        Accepts a single-trace ``obspy.Stream`` as well. A multi-trace
        ``Stream`` raises a ``TypeError`` directing to
        ``TimeSeriesDict.from_obspy``.

        Parameters
        ----------
        tr : obspy.Trace or obspy.Stream
            Input trace (or a Stream containing exactly one trace).
        unit : Unit, optional
            Physical unit.
        name_policy : str
            ``'id'`` uses the full Trace.id; other values use
            ``stats.channel``.
        gap_policy : {None, 'nan'}, optional
            ``None`` preserves the legacy conversion. ``'nan'`` converts masked
            samples in a Trace or one-trace Stream to NaN. Integer data with
            masked samples is promoted to float64. Valid samples that cannot
            be represented exactly as float64 raise ValueError. For collection
            conversions, use ``TimeSeriesDict.from_obspy`` or
            ``TimeSeriesList.from_obspy`` for Stream input.

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_obspy

        return from_obspy(
            cls, tr, unit=unit, name_policy=name_policy, gap_policy=gap_policy
        )

    @classmethod
    def from_obspy_trace(
        cls,
        tr: Any,
        *,
        unit: Any | None = None,
        name_policy: str = "id",
    ) -> Any:
        """Alias for from_obspy()."""
        return cls.from_obspy(tr, unit=unit, name_policy=name_policy)

    # ===============================
    # sqlite
    # ===============================

    def to_sqlite(
        self, conn: Any, series_id: str | None = None, *, overwrite: bool = False
    ) -> Any:
        """Save to sqlite3 database.

        Parameters
        ----------
        conn : sqlite3.Connection
            Database connection.
        series_id : str, optional
            Identifier for the series.
        overwrite : bool
            Whether to overwrite existing.

        Returns
        -------
        str
            The series_id used.

        """
        from gwexpy.interop import to_sqlite

        return to_sqlite(
            cast(Any, self), conn, series_id=series_id, overwrite=overwrite
        )

    @classmethod
    def from_sqlite(cls, conn: Any, series_id: Any) -> Any:
        """Load from sqlite3 database.

        Parameters
        ----------
        conn : sqlite3.Connection
            Database connection.
        series_id : str
            Identifier for the series.

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_sqlite

        return from_sqlite(cls, conn, series_id)

    # ===============================
    # PyTorch
    # ===============================

    # to_torch provided by InteropMixin

    @classmethod
    def from_torch(
        cls,
        tensor: Any,
        *,
        t0: Any = None,
        dt: Any = None,
        unit: Any | None = None,
    ) -> Any:
        """Create from torch.Tensor.

        Parameters
        ----------
        tensor : torch.Tensor
            Input tensor.
        t0 : Quantity or float
            Start time (required).
        dt : Quantity or float
            Sample interval (required).
        unit : Unit, optional
            Physical unit.

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_torch

        if t0 is None or dt is None:
            raise ValueError("t0 and dt are required when converting from raw tensor")
        return from_torch(cast(Any, cls), tensor, t0=t0, dt=dt, unit=unit)

    # ===============================
    # TensorFlow
    # ===============================

    # to_tensorflow provided by InteropMixin

    @classmethod
    def from_tensorflow(
        cls,
        tensor: Any,
        *,
        t0: Any = None,
        dt: Any = None,
        unit: Any | None = None,
    ) -> Any:
        """Create from tensorflow.Tensor.

        Parameters
        ----------
        tensor : tensorflow.Tensor
            Input tensor.
        t0, dt : required
            Time parameters.
        unit : Unit, optional
            Physical unit.

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_tf

        if t0 is None or dt is None:
            raise ValueError("t0 and dt are required")
        return from_tf(cls, tensor, t0=t0, dt=dt, unit=unit)

    # ===============================
    # Dask
    # ===============================

    # to_dask provided by InteropMixin

    @classmethod
    def from_dask(
        cls,
        array: Any,
        *,
        t0: Any = None,
        dt: Any = None,
        unit: Any | None = None,
        compute: bool = True,
    ) -> Any:
        """Create from dask.array.

        Parameters
        ----------
        array : dask.array.Array
            Input array.
        t0, dt : required
            Time parameters.
        unit : Unit, optional
            Physical unit.
        compute : bool
            Whether to compute immediately.

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_dask

        if t0 is None or dt is None:
            raise ValueError("t0 and dt are required")
        return from_dask(cls, array, t0=t0, dt=dt, unit=unit, compute=compute)

    # ===============================
    # Zarr
    # ===============================

    # to_zarr provided by InteropMixin

    @classmethod
    def from_zarr(cls, store: Any, path: str) -> Any:
        """Read from Zarr array.

        Parameters
        ----------
        store : str or zarr.Store
            Source store.
        path : str
            Array path.

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_zarr

        return from_zarr(cast(Any, cls), store, path)

    # ===============================
    # netCDF4
    # ===============================

    def to_netcdf4(self, ds: Any, var_name: str, **kwargs: Any) -> None:
        """Write to a live netCDF4 Dataset object.

        Parameters
        ----------
        ds : netCDF4.Dataset
            Target dataset.
        var_name : str
            Variable name.
        **kwargs
            Additional arguments for createVariable.

        """
        from gwexpy.interop import to_netcdf4

        to_netcdf4(cast(Any, self), ds, var_name, **kwargs)

    @classmethod
    def from_netcdf4(
        cls,
        ds: Any,
        var_name: str,
        *,
        unit: Any | None = None,
        channel: Any | None = None,
        name: Any | None = None,
        t0: Any | None = None,
        dt: Any | None = None,
    ) -> Any:
        """Read from a live netCDF4 Dataset object.

        Parameters
        ----------
        ds : netCDF4.Dataset
            Source dataset.
        var_name : str
            Variable name.
        unit, channel, name, t0, dt : optional
            Metadata to assign when absent from the variable attributes; an
            explicit value takes priority over a stored attribute.

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_netcdf4

        return from_netcdf4(
            cast(Any, cls),
            ds,
            var_name,
            unit=unit,
            channel=channel,
            name=name,
            t0=t0,
            dt=dt,
        )

    # ===============================
    # JAX
    # ===============================

    # ===============================
    # JAX
    # ===============================

    # to_jax provided by InteropMixin

    @classmethod
    def from_jax(
        cls,
        array: Any,
        *,
        t0: Any = None,
        dt: Any = None,
        unit: Any | None = None,
    ) -> Any:
        """Create from jax array.

        Parameters
        ----------
        array : jax.numpy.ndarray
            Input array.
        t0, dt : required
            Time parameters.
        unit : Unit, optional
            Physical unit.

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_jax

        if t0 is None or dt is None:
            raise ValueError("t0 and dt are required")
        return from_jax(cast(Any, cls), array, t0=t0, dt=dt, unit=unit)

    # ===============================
    # CuPy
    # ===============================

    # to_cupy provided by InteropMixin

    @classmethod
    def from_cupy(
        cls,
        array: Any,
        *,
        t0: Any = None,
        dt: Any = None,
        unit: Any | None = None,
    ) -> Any:
        """Create from cupy array.

        Parameters
        ----------
        array : cupy.ndarray
            Input array.
        t0, dt : required
            Time parameters.
        unit : Unit, optional
            Physical unit.

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_cupy

        if t0 is None or dt is None:
            raise ValueError("t0 and dt are required")
        return from_cupy(cast(Any, cls), array, t0=t0, dt=dt, unit=unit)

    # ===============================
    # librosa
    # ===============================

    def to_librosa(self, y_dtype: Any = np.float32) -> Any:
        """Export to librosa-compatible numpy array.

        Parameters
        ----------
        y_dtype : dtype
            Output dtype (librosa expects float32).

        Returns
        -------
        tuple
            (y, sr) where y is the audio signal and sr is sample rate.

        """
        from gwexpy.interop import to_librosa

        return to_librosa(self, y_dtype=y_dtype)

    # ===============================
    # pydub
    # ===============================

    def to_pydub(self, sample_width: int = 2, channels: int = 1) -> Any:
        """Export to pydub.AudioSegment.

        Parameters
        ----------
        sample_width : int
            Bytes per sample (1, 2, or 4).
        channels : int
            Number of audio channels.

        Returns
        -------
        pydub.AudioSegment

        """
        from gwexpy.interop import to_pydub

        return to_pydub(self, sample_width=sample_width, channels=channels)

    @classmethod
    def from_pydub(cls, seg: Any, *, unit: Any | None = None) -> Any:
        """Create from pydub.AudioSegment.

        Parameters
        ----------
        seg : pydub.AudioSegment
            Input audio segment.
        unit : Unit, optional
            Physical unit.

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_pydub

        return from_pydub(cls, seg, unit=unit)

    # ===============================
    # astropy
    # ===============================

    def to_astropy_timeseries(
        self, column: str = "value", time_format: str = "gps"
    ) -> Any:
        """Convert to astropy.timeseries.TimeSeries.

        Parameters
        ----------
        column : str
            Column name for the data values.
        time_format : str
            Time format ('gps', 'unix', etc.).

        Returns
        -------
        astropy.timeseries.TimeSeries

        """
        from gwexpy.interop import to_astropy_timeseries

        return to_astropy_timeseries(self, column=column, time_format=time_format)

    @classmethod
    def from_astropy_timeseries(
        cls,
        ap_ts: Any,
        column: str = "value",
        unit: Any | None = None,
    ) -> Any:
        """Create from astropy.timeseries.TimeSeries.

        Parameters
        ----------
        ap_ts : astropy.timeseries.TimeSeries
            Input TimeSeries.
        column : str
            Column name containing data.
        unit : Unit, optional
            Physical unit.

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_astropy_timeseries

        return from_astropy_timeseries(cls, ap_ts, column=column, unit=unit)

    # ===============================
    # MNE
    # ===============================

    def to_mne(self, info: Any = None) -> Any:
        """Convert to ``mne.io.RawArray`` (single-channel).

        Parameters
        ----------
        info : mne.Info, optional
            Channel information. Created if not provided.

        Returns
        -------
        mne.io.RawArray

        """
        from gwexpy.interop import to_mne_rawarray

        return to_mne_rawarray(self, info=info)

    @classmethod
    def from_mne(cls, raw: Any, channel: str, *, unit: Any | None = None) -> Any:
        """Create TimeSeries from mne.io.Raw.

        Parameters
        ----------
        raw : mne.io.Raw
            Input MNE data.
        channel : str
            Channel name to extract. REQUIRED.
        unit : Unit, optional
            Physical unit.

        Returns
        -------
        TimeSeries

        """
        # We implement extraction here to support single-channel requirement
        # without relying on TimeSeriesDict logic in interop
        try:
            data, times = raw.get_data(picks=[channel], return_times=True)
        except (ValueError, IndexError) as e:
            # MNE raises ValueError or IndexError if channel not found depending on version/context
            raise ValueError(f"Channel '{channel}' not found or invalid: {e}")

        if data.shape[0] == 0:
            raise ValueError(f"Channel '{channel}' not found in MNE object")

        value = data[0]
        sfreq = raw.info["sfreq"]
        dt = 1.0 / sfreq

        from gwexpy.interop.mne_ import _raw_channel_epoch, _raw_exact_dt

        exact_t0_ns = _raw_channel_epoch(raw, channel)
        if exact_t0_ns is not None:
            return cls(
                value,
                t0_ns=exact_t0_ns,
                dt=_raw_exact_dt(raw, channel) * u.ns,
                unit=unit,
                name=channel,
            )

        t0 = 0
        if raw.info["meas_date"]:
            from gwexpy.time import to_gps

            t0 = to_gps(raw.info["meas_date"])
        t0 = t0 + index(raw.first_samp) / sfreq

        return cls(value, t0=t0, dt=dt, unit=unit, name=channel)

    # ===============================
    # JSON / Dict
    # ===============================

    def to_json(self) -> str:
        """Convert TimeSeries to a JSON string.

        Returns
        -------
        str

        """
        from gwexpy.interop import to_json

        return to_json(self)

    @classmethod
    def from_json(
        cls,
        json_str: str,
        *,
        unit: Any | None = None,
        channel: Any | None = None,
        name: Any | None = None,
        t0: Any | None = None,
        dt: Any | None = None,
    ) -> Any:
        """Create TimeSeries from a JSON string.

        Parameters
        ----------
        json_str : str
            JSON representation.
        unit, channel, name, t0, dt : optional
            Metadata to assign when absent from the payload; an explicit value
            takes priority over a value stored in the JSON.

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_json

        return from_json(
            cls, json_str, unit=unit, channel=channel, name=name, t0=t0, dt=dt
        )

    def to_dict(self) -> dict:
        """Convert TimeSeries to a dictionary.

        Returns
        -------
        dict

        """
        # Note: TimeSeriesMatrix also has to_dict which returns TimeSeriesDict.
        # This one returns a plain python dict of metadata and values.
        from gwexpy.interop import to_dict

        return to_dict(self)

    @classmethod
    def from_dict(
        cls,
        data_dict: dict,
        *,
        unit: Any | None = None,
        channel: Any | None = None,
        name: Any | None = None,
        t0: Any | None = None,
        dt: Any | None = None,
    ) -> Any:
        """Create TimeSeries from a dictionary.

        Parameters
        ----------
        data_dict : dict
            Dictionary representation.
        unit, channel, name, t0, dt : optional
            Metadata to assign when absent from the dictionary; an explicit
            value takes priority over a value stored in ``data_dict``.

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_dict

        return from_dict(
            cls, data_dict, unit=unit, channel=channel, name=name, t0=t0, dt=dt
        )

    # ===============================
    # Neo
    # ===============================

    def to_neo(self, units: Any | None = None) -> Any:
        """Convert to neo.AnalogSignal.

        Parameters
        ----------
        units : str or Unit, optional
            Units for the signal.

        Returns
        -------
        neo.core.AnalogSignal

        """
        from gwexpy.interop import to_neo

        return to_neo(self, units=units)

    # ===============================
    # PySpice
    # ===============================

    @classmethod
    def from_pyspice_transient(
        cls,
        analysis: Any,
        *,
        node: str | None = None,
        branch: str | None = None,
        unit: Any | None = None,
    ) -> Any:
        """Create from a PySpice TransientAnalysis.

        Parameters
        ----------
        analysis : PySpice.Spice.Simulation.TransientAnalysis
            The transient analysis result from a PySpice simulation.
        node : str, optional
            Node name to extract. If *None* and *branch* is also *None*,
            all nodes and branches are returned as a :class:`TimeSeriesDict`.
        branch : str, optional
            Branch name to extract (e.g. the name of a voltage source for
            current measurement). Cannot be combined with *node*.
        unit : str or astropy.units.Unit, optional
            Unit to assign to the result.

        Returns
        -------
        TimeSeries or TimeSeriesDict

        """
        from gwexpy.interop import from_pyspice_transient

        return from_pyspice_transient(
            cls, analysis, node=node, branch=branch, unit=unit
        )

    # ===============================
    # scikit-rf
    # ===============================

    @classmethod
    def from_skrf_impulse_response(
        cls,
        ntwk: Any,
        *,
        port_pair: tuple[int, int] | None = None,
        n: int | None = None,
        pad: int = 0,
        unit: Any | None = None,
    ) -> Any:
        """Create from a scikit-rf Network impulse response.

        Parameters
        ----------
        ntwk : skrf.Network
            The scikit-rf Network object.
        port_pair : tuple[int, int], optional
            Zero-based ``(row, col)`` port indices to compute the impulse
            response for. If *None*, all port pairs are computed and a
            :class:`TimeSeriesDict` is returned for multi-port networks.
        n : int, optional
            Number of IFFT points. See ``Network.impulse_response``.
        pad : int, default 0
            Number of zero-padding points.
        unit : str or astropy.units.Unit, optional
            Unit to assign to the result.

        Returns
        -------
        TimeSeries or TimeSeriesDict

        """
        from gwexpy.interop import from_skrf_impulse_response

        return from_skrf_impulse_response(
            cls, ntwk, port_pair=port_pair, n=n, pad=pad, unit=unit
        )

    @classmethod
    def from_skrf_step_response(
        cls,
        ntwk: Any,
        *,
        port_pair: tuple[int, int] | None = None,
        n: int | None = None,
        pad: int = 0,
        unit: Any | None = None,
    ) -> Any:
        """Create from a scikit-rf Network step response.

        Parameters
        ----------
        ntwk : skrf.Network
            The scikit-rf Network object.
        port_pair : tuple[int, int], optional
            Zero-based ``(row, col)`` port indices to compute the step
            response for. If *None*, all port pairs are computed and a
            :class:`TimeSeriesDict` is returned for multi-port networks.
        n : int, optional
            Number of IFFT points. See ``Network.step_response``.
        pad : int, default 0
            Number of zero-padding points.
        unit : str or astropy.units.Unit, optional
            Unit to assign to the result.

        Returns
        -------
        TimeSeries or TimeSeriesDict

        """
        from gwexpy.interop import from_skrf_step_response

        return from_skrf_step_response(
            cls, ntwk, port_pair=port_pair, n=n, pad=pad, unit=unit
        )

    # ===============================
    # pyroomacoustics
    # ===============================

    @classmethod
    def from_pyroomacoustics_rir(
        cls,
        room: Any,
        *,
        source: int | None = None,
        mic: int | None = None,
        unit: Any | None = None,
    ) -> Any:
        """Create from pyroomacoustics room impulse responses.

        Parameters
        ----------
        room : pyroomacoustics.Room
            Room object after ``compute_rir()`` or ``simulate()`` has been called.
        source : int, optional
            Source index. If *None* and *mic* is also *None*, all pairs
            are returned as a :class:`TimeSeriesDict`.
        mic : int, optional
            Microphone index.
        unit : str or astropy.units.Unit, optional
            Unit to assign to the result.

        Returns
        -------
        TimeSeries or TimeSeriesDict

        """
        from gwexpy.interop import from_pyroomacoustics_rir

        return from_pyroomacoustics_rir(cls, room, source=source, mic=mic, unit=unit)

    @classmethod
    def from_pyroomacoustics_mic_signals(
        cls,
        room: Any,
        *,
        mic: int | None = None,
        unit: Any | None = None,
    ) -> Any:
        """Create from pyroomacoustics simulated microphone signals.

        Parameters
        ----------
        room : pyroomacoustics.Room
            Room object after ``simulate()`` has been called.
        mic : int, optional
            Microphone index. If *None*, all microphones are returned
            as a :class:`TimeSeriesDict`.
        unit : str or astropy.units.Unit, optional
            Unit to assign to the result.

        Returns
        -------
        TimeSeries or TimeSeriesDict

        """
        from gwexpy.interop import from_pyroomacoustics_mic_signals

        return from_pyroomacoustics_mic_signals(cls, room, mic=mic, unit=unit)

    @classmethod
    def from_pyroomacoustics_source(
        cls,
        room: Any,
        *,
        source: int = 0,
        unit: Any | None = None,
    ) -> Any:
        """Create from a pyroomacoustics sound source signal.

        Parameters
        ----------
        room : pyroomacoustics.Room
            Room object with at least one source added.
        source : int, default 0
            Source index.
        unit : str or astropy.units.Unit, optional
            Unit to assign to the result.

        Returns
        -------
        TimeSeries

        """
        from gwexpy.interop import from_pyroomacoustics_source

        return from_pyroomacoustics_source(cls, room, source=source, unit=unit)

    def to_pyroomacoustics_source(self) -> tuple[np.ndarray, int]:
        """Export as a signal and sample rate tuple for pyroomacoustics.

        Returns
        -------
        signal : numpy.ndarray
            1D float64 array of the signal samples.
        fs : int
            Sample rate in Hz.

        """
        from gwexpy.interop import to_pyroomacoustics_source

        return to_pyroomacoustics_source(self)

    def to_timeseriesdict(self, include_quantiles: bool = True) -> TimeSeriesDict:
        """Expand this series and its uncertainty metadata into a ``TimeSeriesDict``.

        Each returned entry is an independent ``TimeSeries`` copy without
        attached uncertainty metadata, preserving time-axis metadata (``t0``,
        ``dt``, ``time_reference``, ``_gwex_t0_gps_ns``), physical units, and
        channel/name metadata so callers can perform arbitrary manual error
        propagation or pass individual components to GWpy APIs.

        Parameters
        ----------
        include_quantiles : bool, optional
            If ``True`` (default), include each stored quantile series under
            keys formatted as ``f"q{level:g}"`` (e.g. ``"q0.1"``, ``"q0.5"``,
            ``"q0.9"``).

        Returns
        -------
        TimeSeriesDict
            Dictionary containing ``"value"`` and, when present, ``"lower"``,
            ``"upper"``, ``"estimate_mean"``, and quantile entries.

        """
        from gwexpy.types._uncertainty import (
            UncertaintyMixin,
            suppress_uncertainty_drop_warning,
        )

        from .collections import TimeSeriesDict

        def _plain_copy(series: Any) -> Any:
            with suppress_uncertainty_drop_warning():
                copied = series.copy()
            if isinstance(copied, UncertaintyMixin):
                copied._clear_uncertainty()
            return copied

        result = TimeSeriesDict()
        result["value"] = _plain_copy(self)
        lower = getattr(self, "lower", None)
        if lower is not None:
            result["lower"] = _plain_copy(lower)
        upper = getattr(self, "upper", None)
        if upper is not None:
            result["upper"] = _plain_copy(upper)
        estimate_mean = getattr(self, "estimate_mean", None)
        if estimate_mean is not None:
            result["estimate_mean"] = _plain_copy(estimate_mean)
        if include_quantiles:
            quantiles = getattr(self, "quantiles", None)
            if quantiles is not None:
                for level, qseries in sorted(quantiles.items()):
                    result[f"q{level:g}"] = _plain_copy(qseries)
        return result
