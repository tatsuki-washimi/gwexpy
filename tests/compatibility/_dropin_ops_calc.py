"""Operations on series: construction, editing and spectral analysis."""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
from astropy import units as u

from tests.compatibility._dropin_describe import describe_array
from tests.compatibility._dropin_table import (
    Raises,
    always,
    case,
    differs,
    numpy_rejects,
)

GPS = 1_000_000_000

_PICKLE = "a pickle round trip changes the sample spacing"


def noise(size: int = 1024, seed: int = 1234) -> np.ndarray:
    """Return reproducible white noise."""
    return np.random.default_rng(seed).standard_normal(size)


def series(ns: Any, data: Any = None, **kwargs: Any) -> Any:
    """Return a TimeSeries of 100 Hz noise starting at a GPS time."""
    options = {"t0": GPS, "sample_rate": 100, "unit": "m", "name": "X1:A"}
    options.update(kwargs)
    return ns.TimeSeries(noise() if data is None else data, **options)


def _register(name: str, func: Any, **options: Any) -> None:
    case(name, **options)(func)


# -- construction -------------------------------------------------------------

_INPUTS: dict[str, dict[str, Any]] = {
    "float32": {"data": noise().astype("float32")},
    "int16": {"data": (noise() * 1000).astype("int16")},
    "complex128": {"data": noise() + 1j * noise(seed=5)},
    "with-nan": {"data": np.where(np.arange(1024) % 100 == 7, np.nan, noise())},
    "tiny-strain": {"data": noise() * 1e-21, "unit": "strain"},
    "one-sample": {"data": [1.5]},
    "gps-zero-rate-1024": {"t0": 0, "sample_rate": 1024},
    "fractional-gps-rate-1000": {"t0": GPS + 1 / 3, "sample_rate": 1000},
    "no-unit-no-name": {"unit": None, "name": None},
    "channel-and-epoch": {"channel": "X1:B", "t0": None, "epoch": GPS},
}
for _label, _options in _INPUTS.items():
    _register(f"new-{_label}", lambda ns, ctx, o=_options: series(ns, **dict(o)))


@case("new-times-irregular")
def _irregular(ns, ctx):
    return ns.TimeSeries([1.0, 2.0, 3.0], times=[GPS, GPS + 1, GPS + 4], unit="m")


# -- editing ------------------------------------------------------------------


@case("crop-on-grid")
def _crop(ns, ctx):
    return series(ns).crop(GPS + 1, GPS + 2)


@case("crop-off-grid")
def _crop_off(ns, ctx):
    return series(ns).crop(GPS + 1.0033, GPS + 2.0071)


@case("append-contiguous")
def _append(ns, ctx):
    full = series(ns)
    return full[:500].copy().append(full[500:], inplace=False)


@case("append-gap-pad")
def _append_pad(ns, ctx):
    full = series(ns)
    return full[:100].copy().append(full[200:], gap="pad", pad=-3, inplace=False)


@case("prepend")
def _prepend(ns, ctx):
    full = series(ns)
    return full[500:].copy().prepend(full[:500], inplace=False)


@case("shift")
def _shift(ns, ctx):
    data = series(ns)
    data.shift(2.5)
    return data


@case("pad-both-sides")
def _pad(ns, ctx):
    return series(ns).pad(10)


@case("resample-integer")
def _resample(ns, ctx):
    return series(ns).resample(50)


@case("resample-quantity")
def _resample_quantity(ns, ctx):
    return series(ns, sample_rate=1000).resample(100 * u.Hz)


@case(
    "resample-string",
    known="a sample rate given as a string raises",
    expect=Raises("UnitConversionError", "are not convertible"),
)
def _resample_string(ns, ctx):
    return series(ns).resample("50")


@case("slice-step")
def _slice(ns, ctx):
    return series(ns)[10:200:3]


@case("value-at")
def _value_at(ns, ctx):
    return series(ns, sample_rate=128).value_at(GPS + 1.5)


@case("arithmetic-scalar")
def _scalar(ns, ctx):
    return (series(ns) * 3 - 1 * u.m) / 7


@case("arithmetic-series")
def _multiply(ns, ctx):
    return series(ns) * series(ns, noise(seed=2), unit="V")


@case("arithmetic-compatible-units")
def _units(ns, ctx):
    return series(ns) + series(ns, noise(seed=2), unit="mm")


@case("arithmetic-tiny-square")
def _tiny(ns, ctx):
    return series(ns, noise() * 1e-21, unit="strain") ** 2


@case("statistics")
def _statistics(ns, ctx):
    data = series(ns)
    return [data.mean(), data.std(), data.max(), data.median(), data.diff()]


@case("copy")
def _copy(ns, ctx):
    return series(ns).copy()


# -- pickle -------------------------------------------------------------------


def _round_trip(value: Any) -> Any:
    return pickle.loads(pickle.dumps(value))


# What GWexpy has after a round trip: the spacing taken from two GPS times.
_DX = 0.009999990463256836
_CROP_START = 1_000_000_001.009999


def _quantity(value: Any, unit: str, kind: str = "Quantity") -> tuple[Any, ...]:
    return ("quantity", kind, describe_array(value), unit)


_PICKLE_DX = differs({"result.dx": always(_quantity(_DX, "s"))})


@case("pickle-gps", known=_PICKLE, expect=_PICKLE_DX)
def _pickle(ns, ctx):
    return _round_trip(series(ns))


@case("pickle-gps-after-times", known=_PICKLE, expect=_PICKLE_DX)
def _pickle_times(ns, ctx):
    data = series(ns)
    assert data.times is not None
    return _round_trip(data)


@case(
    "pickle-then-crop",
    known="a pickle round trip changes the spacing, so a later crop returns "
    "other samples, start time and coordinates",
    expect=differs(
        {
            # One sample later than GWpy's samples 100 to 199.
            "result.value": always(describe_array(noise()[101:201])),
            "result.epoch": always(("epoch", describe_array(_CROP_START))),
            "result.x0": always(_quantity(_CROP_START, "s")),
            "result.dx": always(_quantity(_DX, "s")),
            "result.xindex": always(
                _quantity(GPS + np.arange(101, 201) * _DX, "s", "Index")
            ),
        }
    ),
)
def _pickle_crop(ns, ctx):
    return _round_trip(series(ns)).crop(GPS + 1, GPS + 2)


@case("pickle-gps-zero-exact-rate")
def _pickle_zero(ns, ctx):
    return _round_trip(series(ns, t0=0, sample_rate=1024))


@case("pickle-irregular")
def _pickle_irregular(ns, ctx):
    return _round_trip(_irregular(ns, ctx))


@case(
    "pickle-frequencyseries",
    known=_PICKLE,
    expect=differs({"result.dx": always(_quantity(0.09999999999999964, "Hz"))}),
)
def _pickle_frequency(ns, ctx):
    return _round_trip(ns.FrequencySeries(noise(64), f0=10, df=0.1, unit="m"))


# -- spectral analysis and filtering ------------------------------------------


def _pair(ns: Any) -> tuple[Any, Any]:
    first = series(ns, noise(2048), sample_rate=1024)
    mixed = 0.5 * noise(2048) + noise(2048, seed=9)
    return first, series(ns, mixed, sample_rate=1024, unit="V", name="X1:B")


_ANALYSES: dict[str, Any] = {
    "fft": lambda x, y: x.fft(),
    "psd-default": lambda x, y: x.psd(),
    "psd-welch": lambda x, y: x.psd(0.5, 0.25, method="welch", window="hann"),
    "asd": lambda x, y: x.asd(0.5, 0.25),
    "csd": lambda x, y: x.csd(y, 0.5, 0.25),
    "coherence": lambda x, y: x.coherence(y, 0.5, 0.25),
    "spectrogram": lambda x, y: x.spectrogram(0.5, fftlength=0.25),
    "spectrogram2": lambda x, y: x.spectrogram2(0.25, overlap=0.125),
    "rms": lambda x, y: x.rms(0.5),
    "zpk": lambda x, y: x.zpk([0], [-10], 1),
    "bandpass": lambda x, y: x.bandpass(30, 100),
    "notch": lambda x, y: x.notch(60),
    "whiten": lambda x, y: x.whiten(0.5, 0.25),
    "demodulate": lambda x, y: x.demodulate(50, stride=0.5),
    "heterodyne": lambda x, y: x.heterodyne(
        2 * np.pi * 50 * np.arange(x.size) / 1024, stride=0.5
    ),
}
for _label, _analysis in _ANALYSES.items():
    _register(_label, lambda ns, ctx, f=_analysis: f(*_pair(ns)))


@case("q-transform")
def _q_transform(ns, ctx):
    data = series(ns, noise(8192), sample_rate=1024)
    return data.q_transform(frange=(20, 200), qrange=(4, 16), fduration=1, whiten=False)


@case("psd-float32")
def _psd_float32(ns, ctx):
    return series(ns, noise().astype("float32")).psd(1, method="welch")


@case("asd-tiny-strain")
def _asd_tiny(ns, ctx):
    return series(ns, noise() * 1e-21, unit="strain").asd(1)


_COMPLEX = noise() + 1j * noise()


# NumPy 1 drops the imaginary part with a warning; NumPy 2 raises.
@case("fft-complex", gwpy_raises=numpy_rejects(lambda: np.fft.rfft(_COMPLEX)))
def _fft_complex(ns, ctx):
    return series(ns, _COMPLEX).fft()


@case("psd-with-nan")
def _psd_nan(ns, ctx):
    return series(ns, np.where(np.arange(1024) == 7, np.nan, noise())).psd(1)


@case("frequencyseries-operations")
def _frequency(ns, ctx):
    data = ns.FrequencySeries(noise(128), df=0.5, unit="m", name="X1:A")
    return [data.crop(5, 20), data * 2, data.interpolate(0.25), data.zpk([], [-5], 1)]


@case("spectrogram-operations")
def _spectrogram(ns, ctx):
    data = _pair(ns)[0].spectrogram(0.25)
    return [
        data.crop_frequencies(20, 100),
        data.percentile(50),
        data.ratio("median"),
        data.crop(GPS + 0.5, GPS + 1.5),
        data**0.5,
    ]
