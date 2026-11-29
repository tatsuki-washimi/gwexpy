from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = (
    REPO_ROOT
    / "docs_redesign"
    / "_static"
    / "downloads"
    / "spectral_conventions_examples.py"
)
IMAGES_DIR = REPO_ROOT / "docs_redesign" / "_static" / "images"


def _load_examples_module():
    spec = importlib.util.spec_from_file_location(
        "spectral_conventions_examples", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_spectral_conventions_figures_exist() -> None:
    expected = [
        "spectral_conventions_sine.png",
        "spectral_conventions_noise.png",
        "spectral_conventions_transient.png",
        "spectral_conventions_enbw.png",
    ]
    for name in expected:
        path = IMAGES_DIR / name
        assert path.is_file() and path.stat().st_size > 0, f"Missing figure: {path}"


def test_spectral_conventions_numerical_examples() -> None:
    mod = _load_examples_module()
    res = mod.collect()

    # Sinusoid
    assert res["sine"][2.0]["gwpy_fft_peak"] == pytest.approx(2.0, rel=1e-6)
    assert res["sine"][2.0]["asd_rect_peak"] == pytest.approx(2.0, rel=1e-6)
    assert res["sine"][2.0]["asd_hann_peak"] == pytest.approx(1.63299, rel=1e-4)
    assert res["sine"][8.0]["gwpy_fft_peak"] == pytest.approx(2.0, rel=1e-6)
    assert res["sine"][8.0]["asd_rect_peak"] == pytest.approx(4.0, rel=1e-6)
    assert res["sine"][8.0]["asd_hann_peak"] == pytest.approx(3.26599, rel=1e-4)

    # White noise
    assert res["noise"][2.0]["asd_rms_over_bins"] == pytest.approx(0.0450318, rel=1e-4)
    assert res["noise"][8.0]["asd_rms_over_bins"] == pytest.approx(0.0447835, rel=1e-4)
    assert res["noise"][32.0]["asd_rms_over_bins"] == pytest.approx(0.0442567, rel=1e-4)

    # ENBW vs df
    assert res["enbw"]["hann"]["enbw_bins"] == pytest.approx(1.5, rel=1e-4)
    assert res["enbw"]["flattop"]["enbw_bins"] == pytest.approx(3.77025, rel=1e-4)
    assert res["enbw"]["hann"]["line_power_sum_spectrum"] == pytest.approx(
        3.0, rel=1e-3
    )
    assert res["enbw"]["hann"]["line_power_int_density"] == pytest.approx(2.0, rel=1e-3)

    # Averaging
    avg = res["averaging"]
    assert avg["power_mean_sqrt_over_truth"] == pytest.approx(1.00042, rel=1e-3)
    assert avg["amplitude_mean_over_truth"] == pytest.approx(0.886744, rel=1e-3)
    assert avg["raw_median_over_truth"] == pytest.approx(0.83339, rel=1e-3)

    # Zero padding & Parseval
    assert res["zero_padding"]["sine_gwpy_fft_nfft_peak"] == pytest.approx(
        0.5, rel=1e-6
    )
    assert res["zero_padding"]["sine_asd_peak_padded"] == pytest.approx(2.0, rel=1e-6)
    assert res["parseval"]["rect_nodetrend_integral"] == pytest.approx(
        res["parseval"]["mean_square"], rel=1e-10
    )
    assert res["parseval"]["rect_constant_detrend_integral"] == pytest.approx(
        res["parseval"]["variance"], rel=1e-10
    )

    # Transient mode
    tr = res["transient"]
    assert tr["epoch_independent"] is True
    assert tr["padding"][1.0]["peak_abs"] == pytest.approx(0.099982, rel=1e-4)
    assert tr["padding"][4.0]["peak_abs"] == pytest.approx(0.0249955, rel=1e-4)
    assert tr["padding"][16.0]["peak_abs"] == pytest.approx(0.00624887, rel=1e-4)
    assert tr["padding"][1.0]["max_diff_vs_gwpy_mode_excluding_nyquist"] == 0.0
    assert tr["padding"][1.0]["nyquist_ratio_gwpy_over_transient"] == pytest.approx(2.0)
    assert tr["roundtrip"]["nyquist_amp_transient"] == pytest.approx(1.0)
    assert tr["roundtrip"]["nyquist_amp_gwpy"] == pytest.approx(2.0)
    assert tr["roundtrip"]["nyquist_roundtrip_amp"] == pytest.approx(1.0)
    assert tr["roundtrip"]["nyquist_roundtrip_max_abs_error"] < 1e-12
    assert tr["roundtrip"][1000] < 1e-12
    assert tr["roundtrip"][1001] < 1e-12
    assert tr["roundtrip"]["padded_roundtrip_len"] == [1024, 1024]
    assert tr["roundtrip"]["padded_roundtrip_err"] < 1e-12

    # CSD / Transfer function
    ct = res["csd_transfer"]
    assert ct["csd_xy_phase"] == pytest.approx(-ct["csd_yx_phase"], rel=1e-6)
    assert ct["tf_phase"] == pytest.approx(ct["csd_xy_phase"], rel=1e-6)
