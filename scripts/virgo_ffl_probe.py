"""Probe synthetic Virgo-style FFL reads with GWpy and GWexpy."""

import tempfile
from pathlib import Path

import gwpy
import numpy as np
from gwpy.io.cache import read_cache
from gwpy.timeseries import TimeSeries as GTS
from gwpy.timeseries import TimeSeriesDict as GTD

import gwexpy
from gwexpy.timeseries import TimeSeries as ETS
from gwexpy.timeseries import TimeSeriesDict as ETD

with tempfile.TemporaryDirectory(prefix="virgo-ffl-") as directory:
    p = Path(directory)
    ch = "V1:TEST"
    files = []
    for i in range(2):
        f = p / f"V-TEST-{1000000000 + i * 2}-2.gwf"
        GTS(
            np.arange(i * 8, (i + 1) * 8, dtype=float),
            t0=1000000000 + i * 2,
            sample_rate=4,
            unit="m",
            channel=ch,
            name=ch,
        ).write(str(f), format="gwf")
        files.append(f)
    ffl = p / "test.ffl"
    ffl.write_text(
        "".join(f"{f} {1000000000 + i * 2} 2 0 0\n" for i, f in enumerate(files))
    )
    nested = p / "nested.ffl"
    nested.write_text(f"{ffl} 1000000000 4 0 0\n")
    print("gwpy", gwpy.__version__, "gwexpy", gwexpy.__version__)
    for source in (ffl, nested):
        for cls in (GTS, GTD, ETS, ETD):
            for explicit in (True, False):
                try:
                    result = cls.read(
                        str(source),
                        ch if cls in (GTS, ETS) else [ch],
                        **({"format": "gwf"} if explicit else {}),
                    )
                    s = result if cls in (GTS, ETS) else result[ch]
                    print(
                        source.name,
                        cls.__module__,
                        cls.__name__,
                        explicit,
                        "OK",
                        s.value.tolist(),
                        str(s.t0),
                        str(s.dt),
                        str(s.unit),
                        str(s.channel),
                        str(s.name),
                        str(s.span),
                    )
                except Exception as e:
                    print(
                        source.name,
                        cls.__module__,
                        cls.__name__,
                        explicit,
                        "ERROR",
                        type(e).__name__,
                        str(e)[:300],
                    )
    try:
        paths = read_cache(str(ffl))
        for cls in (GTS, GTD, ETS, ETD):
            result = cls.read(paths, ch if cls in (GTS, ETS) else [ch], format="gwf")
            s = result if cls in (GTS, ETS) else result[ch]
            print(
                "expanded",
                cls.__module__,
                cls.__name__,
                s.value.tolist(),
                str(s.t0),
                str(s.dt),
                str(s.unit),
                str(s.channel),
                str(s.name),
                str(s.span),
            )
    except Exception as e:
        print("cache ERROR", type(e).__name__, str(e))
