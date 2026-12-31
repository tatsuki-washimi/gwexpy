import os
import time
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from unittest.mock import patch

import numpy as np
import pytest
from astropy import units as u
from gwpy.timeseries import TimeSeries, TimeSeriesDict

from gwexpy.analysis.bruco import Bruco, BrucoResult, _ComputePoolState


# モックデータの生成ヘルパー
def create_mock_timeseries(
    name, duration, sample_rate, signal_freq=None, noise_amp=0.1
):
    t = np.linspace(0, duration, int(duration * sample_rate))
    data = np.random.normal(0, noise_amp, size=len(t))
    if signal_freq:
        data += np.sin(2 * np.pi * signal_freq * t)

    return TimeSeries(data, t0=0, sample_rate=sample_rate * u.Hz, name=name)


class TestBruco:
    def test_init(self):
        target = "TARGET"
        aux = ["AUX1", "AUX2", "AUX3"]
        excluded = ["AUX2"]

        bruco = Bruco(target, aux, excluded)

        assert bruco.target == target
        assert len(bruco.channels_to_scan) == 2
        assert "AUX1" in bruco.channels_to_scan
        assert "AUX3" in bruco.channels_to_scan
        assert "AUX2" not in bruco.channels_to_scan
        assert target not in bruco.channels_to_scan

    @patch("gwexpy.analysis.bruco.TimeSeries.get")
    @patch("gwexpy.analysis.bruco.TimeSeriesDict.get")
    def test_compute(self, mock_tsd_get, mock_ts_get):
        # 1. セットアップ
        target_channel = "H1:TARGET"
        aux_channels = ["H1:AUX1", "H1:AUX2"]
        duration = 10
        sample_rate = 256

        # ターゲット: 10Hzの信号を持つ
        mock_target_data = create_mock_timeseries(
            target_channel, duration, sample_rate, signal_freq=10
        )
        mock_ts_get.return_value = mock_target_data

        # AUX1: 10Hzの信号を持つ (高いコヒーレンスが期待される)
        mock_aux1_data = create_mock_timeseries(
            "H1:AUX1", duration, sample_rate, signal_freq=10
        )

        # AUX2: ノイズのみ (低いコヒーレンスが期待される)
        mock_aux2_data = create_mock_timeseries(
            "H1:AUX2", duration, sample_rate, signal_freq=None
        )

        # TimeSeriesDict.get は辞書っぽいものを返す
        mock_tsd_get.return_value = TimeSeriesDict(
            {"H1:AUX1": mock_aux1_data, "H1:AUX2": mock_aux2_data}
        )

        bruco = Bruco(target_channel, aux_channels)

        # 2. 実行
        # macなどでmultiprocessingがエラーになるのを防ぐためnproc=1でテストするか、
        # モックがpicklableでない可能性を考慮してシンプルな実行にする
        # ここではロジックのテストなので nproc=1 推奨
        result = bruco.compute(
            start=0,
            duration=duration,
            fftlength=1.0,
            overlap=0.5,
            parallel=1,
            top_n=2,
        )

        # 3. 検証
        assert isinstance(result, BrucoResult)
        assert result.top_channels.shape[1] == 2

        # AUX1 が上位に来るはず (最大コヒーレンスの周波数ビン)
        max_idx = int(np.argmax(result.top_coherence[:, 0]))
        assert result.top_channels[max_idx, 0] == "H1:AUX1"
        assert (
            result.top_coherence[max_idx, 0] > 0.5
        )  # 信号があるのでコヒーレンスは高いはず

        # 周波数もチェック (10Hz付近)
        assert np.isclose(result.frequencies[max_idx], 10.0, atol=1.0)

        # AUX2 は上位以外か、2番目以内にいる
        assert "H1:AUX2" in result.top_channels[max_idx]

    def test_process_batch_error_handling(self):
        class FakeExecutor:
            def __init__(self, outcomes):
                self.outcomes = iter(outcomes)
                self.shutdown_calls = []

            def submit(self, *args):
                return next(self.outcomes)

            def shutdown(self, wait=True):
                self.shutdown_calls.append(wait)

        def completed(value=None, error=None):
            future = Future()
            if error is not None:
                future.set_exception(error)
            else:
                future.set_result(value)
            return future

        first_good = completed([("A", np.array([0.5]))])
        broken = completed(error=BrokenProcessPool("worker exited"))
        later_good = completed([("B", np.array([0.75]))])
        first_executor = FakeExecutor([first_good, broken])
        second_executor = FakeExecutor([later_good])
        executors = iter([first_executor, second_executor])
        bruco = Bruco("TARGET", [])
        pool_state = _ComputePoolState(2)

        with (
            patch(
                "gwexpy.analysis.bruco.ProcessPoolExecutor",
                side_effect=lambda **_: next(executors),
            ),
            patch(
                "gwexpy.analysis.bruco.as_completed",
                side_effect=lambda futures: futures,
            ),
        ):
            try:
                first = bruco._process_batch(
                    object(),
                    {"A": object(), "B": object()},
                    1,
                    0,
                    2,
                    np.array([0]),
                    pool_state,
                )
                second = bruco._process_batch(
                    object(), {"C": object()}, 1, 0, 2, np.array([0]), pool_state
                )
            finally:
                pool_state.close()

        assert first[0][0] == "A"
        np.testing.assert_array_equal(first[0][1], [0.5])
        assert second[0][0] == "B"
        np.testing.assert_array_equal(second[0][1], [0.75])
        assert first_executor.shutdown_calls == [True]
        assert second_executor.shutdown_calls == [True]

    def test_process_batch_is_lazy_for_empty_and_serial_inputs(self):
        bruco = Bruco("TARGET", [])
        pool_state = _ComputePoolState(2)
        with patch("gwexpy.analysis.bruco.ProcessPoolExecutor") as executor:
            assert (
                bruco._process_batch(object(), {}, 1, 0, 2, np.array([0]), pool_state)
                == []
            )
            with patch.object(
                bruco,
                "_calculate_batch_coherence_fast",
                return_value=[("A", np.array([1]))],
            ) as calculate:
                result = bruco._process_batch(
                    object(), {"A": object()}, 1, 0, 1, np.array([0]), pool_state
                )
            assert result[0][0] == "A"
            calculate.assert_called_once()
            executor.assert_not_called()

    def test_process_batch_runs_on_a_new_pool_after_a_worker_died_between_batches(
        self,
    ):
        target = create_mock_timeseries("T", 4, 256, signal_freq=10)
        aux = {
            name: create_mock_timeseries(name, 4, 256, signal_freq=10)
            for name in ("A", "B")
        }
        frequencies = target.asd(fftlength=1, overlap=0).frequencies.value
        bruco = Bruco("T", [])
        with _ComputePoolState(2) as pool_state:
            broken = pool_state.get_executor()
            death = broken.submit(os._exit, 1).exception(timeout=60)
            assert isinstance(death, BrokenProcessPool)

            results = bruco._process_batch(
                target, aux, 1, 0, 2, frequencies, pool_state
            )

            assert pool_state.executor is not broken
        assert sorted(name for name, _ in results) == ["A", "B"]

    def test_process_batch_second_submit_failure_propagates_and_shuts_down(self):
        class FailingExecutor:
            instances = []

            def __init__(self, **kwargs):
                self.shutdown_calls = []
                self.submit_calls = 0
                type(self).instances.append(self)

            def submit(self, *args):
                self.submit_calls += 1
                if self.submit_calls == 1:
                    return Future()
                raise BrokenProcessPool("submit failed")

            def shutdown(self, wait=True):
                self.shutdown_calls.append(wait)

        bruco = Bruco("TARGET", [])
        pool_state = _ComputePoolState(2)
        with patch("gwexpy.analysis.bruco.ProcessPoolExecutor", FailingExecutor):
            with pytest.raises(BrokenProcessPool, match="submit failed"):
                bruco._process_batch(
                    object(),
                    {"A": object(), "B": object()},
                    1,
                    0,
                    2,
                    np.array([0]),
                    pool_state,
                )
            pool_state.close()
        assert pool_state.executor is None
        assert [item.submit_calls for item in FailingExecutor.instances] == [2, 2]
        assert [item.shutdown_calls for item in FailingExecutor.instances] == [
            [True],
            [True],
        ]

    def test_resampling_logic(self):
        # サンプリングレートが異なる場合のロジックテスト
        target_ts = create_mock_timeseries("T", 10, 512, signal_freq=10)
        aux_ts = create_mock_timeseries("A", 10, 256, signal_freq=10)

        target_freqs = target_ts.asd(fftlength=1, overlap=0).frequencies.value
        res = Bruco._calculate_aligned_coherence(
            target_ts,
            aux_ts,
            fftlength=1,
            overlap=0,
            target_frequencies=target_freqs,
        )
        assert res is not None
        _, coh = res
        assert np.max(coh) > 0.8

    def test_block_size_auto_env(self, monkeypatch):
        monkeypatch.setenv("GWEXPY_BRUCO_BLOCK_SIZE", "auto")
        monkeypatch.setenv("GWEXPY_BRUCO_BLOCK_BYTES", "1048576")
        res = BrucoResult(np.arange(1000), "Target", np.ones(1000), top_n=5)
        expected = max(16, min(1024, int((1048576 // (1000 * 8)) - 5)))
        assert res.block_size == expected

    def test_update_batch_perf_threshold(self):
        n_bins = 2000
        n_channels = 100
        top_n = 5
        rng = np.random.default_rng(0)
        coherences = rng.random((n_channels, n_bins))
        channel_names = [f"CH{i}" for i in range(n_channels)]
        res = BrucoResult(
            np.arange(n_bins), "Target", np.ones(n_bins), top_n=top_n, block_size="auto"
        )

        max_seconds = float(os.getenv("GWEXPY_BRUCO_BENCH_MAX_S", "2.0"))
        start = time.perf_counter()
        res.update_batch(channel_names, coherences)
        elapsed = time.perf_counter() - start
        assert elapsed < max_seconds
