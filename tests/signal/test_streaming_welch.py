import numpy as np
import pytest
from scipy.signal import csd, welch

from gwexpy.signal.streaming_welch import StreamingWelch


def test_chunked_matches_scipy():
    rng = np.random.default_rng(4)
    x = rng.normal(size=103)
    y = rng.normal(size=103)
    stream = StreamingWelch(128, 32, 16, detrend=False)
    for lo, hi in ((0, 7), (7, 55), (55, 103)):
        stream.update(np.column_stack((x[lo:hi], y[lo:hi])), lo)
    pxx, pxy, pyy = stream.mean()
    assert stream.count == 5
    assert np.allclose(
        pxx, welch(x, 128, window="hann", nperseg=32, noverlap=16, detrend=False)[1]
    )
    assert np.allclose(
        pxy, csd(x, y, 128, window="hann", nperseg=32, noverlap=16, detrend=False)[1]
    )
    assert np.allclose(
        pyy, welch(y, 128, window="hann", nperseg=32, noverlap=16, detrend=False)[1]
    )


def test_constant_detrend_and_rejections_are_atomic():
    rng = np.random.default_rng(9)
    data = rng.normal(size=(64, 2)) + 10
    stream = StreamingWelch(64, 16, 8, detrend="constant")
    stream.update(data[:23].copy(), 0)
    before = (stream._carry.copy(), stream._sum.copy(), stream.count, stream._next)
    for bad, index in (
        (data[23:25], 24),
        (np.array([[np.nan, 1.0]]), 23),
        (data[23:25], 23.5),
        (data[21:23], 21),
    ):
        try:
            stream.update(bad, index)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid update accepted")
        assert np.array_equal(stream._carry, before[0])
        assert np.array_equal(stream._sum, before[1])
        assert (stream.count, stream._next) == before[2:]
    stream.update(data[23:].copy(), 23)
    for key, expected in enumerate(
        (
            welch(data[:, 0], 64, nperseg=16, noverlap=8, detrend="constant")[1],
            csd(data[:, 0], data[:, 1], 64, nperseg=16, noverlap=8, detrend="constant")[
                1
            ],
            welch(data[:, 1], 64, nperseg=16, noverlap=8, detrend="constant")[1],
        )
    ):
        assert np.allclose(stream.mean()[key], expected)


def test_second_window_overflow_is_atomic_then_replay_succeeds():
    stream = StreamingWelch(8, 8, 8, window="boxcar", detrend=False)
    first = np.ones((8, 2))
    stream.update(first, 0)
    snapshot = (stream._carry.copy(), stream._sum.copy(), stream.count, stream._next)
    invalid = np.ones((16, 2))
    invalid[8:] = 1e155
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="spectral density overflow"):
            stream.update(invalid, 8)
    assert np.array_equal(stream._carry, snapshot[0])
    assert np.array_equal(stream._sum, snapshot[1])
    assert (stream.count, stream._next) == snapshot[2:]
    stream.update(np.ones((16, 2)), 8)
    assert stream.count == 3
    np.testing.assert_array_equal(stream.mean(), snapshot[1])


def test_odd_even_endpoints_and_phase_match_scipy():
    rng = np.random.default_rng(12)
    x, y = rng.normal(size=65), rng.normal(size=65)
    for n in (15, 16):
        stream = StreamingWelch(80, n, n, "boxcar", detrend=False)
        stream.update(np.column_stack((x[: n * 3], y[: n * 3])), 0)
        assert np.allclose(
            stream.mean()[1],
            csd(
                x[: n * 3],
                y[: n * 3],
                80,
                nperseg=n,
                noverlap=0,
                window="boxcar",
                detrend=False,
            )[1],
        )
