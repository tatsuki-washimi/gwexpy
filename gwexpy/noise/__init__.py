"""gwexpy.noise - Noise generation and modeling.

This module provides tools for generating and modeling noise spectra.

Submodules
----------
asd : Functions that return FrequencySeries (ASD)
wave : Functions that return time-series waveforms (TimeSeries)

Examples
--------
>>> from gwexpy.noise.asd import from_pygwinc
>>> from gwexpy.noise.wave import from_asd

>>> asd = from_pygwinc('aLIGO', fmin=4.0, fmax=1024.0, df=0.01)
>>> noise = from_asd(asd, duration=128, sample_rate=2048, t0=0)

"""

from __future__ import annotations

# Import submodules for direct access
# Import submodules for direct access
from . import asd, colored, field, line_mask, wave

# Re-export key functions for convenience
from .asd import from_obspy, from_pygwinc
from .colored import pink_noise, power_law, red_noise, white_noise
from .line_mask import apply_line_mask, create_line_mask
from .non_gaussian import inject_noise, scatter_light_noise, transient_gaussian_noise
from .wave import from_asd

__all__ = [
    # Submodules
    "asd",
    "colored",
    "field",
    "line_mask",
    "wave",
    "non_gaussian",
    # ASD Functions
    "from_pygwinc",
    "from_obspy",
    # Waveform Functions
    "from_asd",
    "pink_noise",
    "power_law",
    "red_noise",
    "white_noise",
    # Simulators
    "transient_gaussian_noise",
    "scatter_light_noise",
    "inject_noise",
    "apply_line_mask",
    "create_line_mask",
]
