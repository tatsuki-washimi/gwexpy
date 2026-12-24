# Bruco

<!-- reference-summary:start -->

**Stability:** Stable

## What it is

Use `Bruco` to scan a target channel against many auxiliary channels, rank coherence peaks, and estimate projected noise contributions.

## Representative Signatures

```python
Bruco(target_channel, aux_channels, excluded_channels=None)
Bruco.compute(
    start=None, duration=None, fftlength=2.0, overlap=1.0,
    parallel=4, batch_size=100, top_n=5, block_size=None,
    target_data=None, aux_data=None, preprocess_batch=None,
)
```

## Minimal Example

```python
from gwexpy.analysis import Bruco

bruco = Bruco("H1:TARGET", ["H1:AUX1", "H1:AUX2"])
result = bruco.compute(start=0, duration=64, fftlength=4.0, overlap=2.0)
```

## Related Theory

- [Physics Models](../user_guide/physics_models.md)
- [Validated Algorithms](../user_guide/validated_algorithms.md)
- [FFT_Conventions](FFT_Conventions.md)

## Related Tutorials

- [Tutorial Index](../user_guide/tutorials/index.rst)
- [Getting Started](../user_guide/getting_started.md)

## API Reference

The detailed generated API continues below on this page.

<!-- reference-summary:end -->


`Bruco` computes **brute force coherence** between a target channel (e.g., a gravitational-wave channel) and a large number of auxiliary channels to identify noise sources.
For a given frequency band and time segment, it ranks auxiliary channels by coherence with the target and estimates their noise contribution (Noise Projection).

The original BruCo implementation is available at:
- https://github.com/mikelovskij/BruCo


## Key Features

1. **Batch Processing for Fast Scanning**: Efficiently processes thousands of channels by fetching and computing data in batches of a specified size.
2. **Top-N Rank Retention**: Retains the top N channels with the highest coherence **per frequency bin**, not just by overall maximum coherence.
3. **Parallel Processing**: Accelerates coherence computation using multiprocessing (`concurrent.futures`).
4. **Noise Projection**: Estimates how much each auxiliary channel contributes to the target channel's noise and displays it as a spectrum.
5. **HTML Report**: Generates an HTML report with images summarizing the analysis results.

---

## Usage

### 1. Initialization

Create a `Bruco` instance by specifying the target channel and a list of auxiliary channels to scan.

```python
from gwexpy.analysis import Bruco

# Target channel name
target = "K1:CAL-CS_PROC_DARM_DISPLACEMENT_DQ"

# Auxiliary channel list (typically obtained from NDS, etc.)
aux_channels = [
    "K1:PEM-ACC_MC_TABLE_SENS_Z_OUT_DQ",
    "K1:PEM-MIC_BS_BOOTH_SENS_Z_OUT_DQ",
    "K1:IMC-MCL_SERVO_SUM_OUT_DQ",
    # ... and many more
]

# Optional: channels to exclude (e.g., calibration signals)
excluded = ["K1:CAL-CS_PROC_DARM_DISPLACEMENT_DQ", "K1:GRD-LSC_LOCK_STATE_N"]

# Create instance
bruco = Bruco(target, aux_channels, excluded_channels=excluded)
```

### 2. Running the Analysis (Compute)

Depending on your data source, you can use one of the following four patterns (Cases).

#### Case 1: Automatic Data Retrieval (Standard)
Simply specify channel names and time to automatically fetch data (via NDS2 or frame files) and run the analysis.

```python
# Analysis settings
start_gps = 1234567890
duration = 64  # seconds

# Run computation
result = bruco.compute(
    start=start_gps,
    duration=duration,
    batch_size=50,     # Number of channels to fetch at once
    parallel=4         # Number of parallel jobs
)
```

#### Case 2: Direct Data Input (Manual)
Analyze using pre-prepared `TimeSeries` objects. Useful for simulation data or data obtained through special methods.
Since timing information (`t0`, `duration`) is taken from the data, the `start` and `duration` arguments can be omitted.

**A. Pass as a dictionary (all data pre-loaded)**
```python
from gwexpy.timeseries import TimeSeries, TimeSeriesDict

aux_dict = TimeSeriesDict.read(..., channels=my_channels)
result = bruco.compute(
    aux_data=aux_dict  # Pass dictionary (start, duration auto-inferred)
)
```

**B. Pass as a generator (memory-efficient)**
When handling a large number of channels, you can pass data using a generator.
Note: When using a generator, specifying `start` and `duration` is recommended since auto-inference is difficult. However, if `target_data` is provided, they are inferred from it.

```python
start = start_gps
end = start + duration

def data_stream(channels):
    for ch in channels:
        yield TimeSeries.get(ch, start, end)

result = bruco.compute(
    start, duration,                   # Recommended when using generator
    aux_data=data_stream(my_channels), # Pass generator
    batch_size=100                     # Process 100 at a time, then release memory
)
```

#### Case 3: Automatic Retrieval + Preprocessing (Hybrid)
When you want `Bruco` to handle data retrieval but need to apply filtering or inter-channel operations before analysis, use a callback function.

```python
def my_preprocessing(batch_data: TimeSeriesDict) -> TimeSeriesDict:
    # Receive batch data, process, and return
    for ch, ts in batch_data.items():
        batch_data[ch] = ts.highpass(10)  # Example: 10 Hz highpass filter
    return batch_data

result = bruco.compute(
    start, duration,
    preprocess_batch=my_preprocessing  # Specify callback
)
```
This combines the convenience of automatic retrieval with the flexibility of custom processing, while still benefiting from parallel computation.

#### Case 4: Mixed Mode (NDS + Manual)
You can analyze channels specified at `Bruco` initialization (automatic retrieval) and data passed to `compute()` via `aux_data` (manual) **simultaneously**.
Both data sources are processed sequentially, and results are merged.

```python
# 1. Initialize with channels for automatic retrieval
bruco = Bruco(target, ["K1:NDS-CHANNEL-1", ...])

# 2. Create manual data dictionary
manual_dict = TimeSeriesDict(...)

# 3. Run with both sources
# Note: manual_dict timing must match start/duration.
result = bruco.compute(
    start, duration,
    aux_data=manual_dict
)
```
**Note**: `start` and `duration` do not crop `target_data` or `aux_data`. Samples are paired by position, counting from the first sample of each series, not by time. Crop every series to the analysis interval before passing it, so that all of them start at the same time.

`compute()` checks the span of `aux_data` only partly (with a 0.1 s tolerance):

- Dictionary: only the first entry is checked. A `ValueError` is raised if it starts after `start` or ends before `start + duration`.
- Generator: a `ValueError` is raised only if a series does not cover the interval **and** is shorter than `fftlength`.

In the other cases these checks raise no error: a series shorter than the target is compared over its own length only, so its coherence is biased high (with a single FFT segment it is 1 at every frequency). A series that starts at a different time gives wrong coherence values. A dictionary entry after the first that is shorter than `fftlength` is left out of the result.

### 3. Viewing and Saving Results

`compute()` returns a `BrucoResult` object. Use this object to visualize results and create reports.

#### Step 3.1: Plotting Coherence
Displays the channels with the highest coherence at each frequency, color-coded.

```python
fig_coh = result.plot_coherence()
fig_coh.show()
```

By default, coherence spectra are shown for the **channels with the highest maximum coherence (Top-K)**.
To display by rank as in the previous behavior, specify `ranks=[0, 1, ...]`.

#### Step 3.2: Plotting Noise Projection
Overlays the target ASD with the noise contribution (Noise Projection) from each auxiliary channel.
Use the `asd` argument (boolean) to switch between ASD (default) and PSD display.

```python
# Display as ASD (default, asd=True)
fig_proj = result.plot_projection()
fig_proj.show()

# Display as PSD
fig_proj_psd = result.plot_projection(asd=False)
fig_proj_psd.show()
```

#### Step 3.3: Generating HTML Report
Creates a directory and outputs an HTML report summarizing the results.

```python
# Output to 'BruCo_report' directory
result.generate_report(output_dir="BruCo_report")
```

---

## Architecture and Notes

- **Data Retrieval**: Uses `TimeSeriesDict.get()` to fetch data. If some channels in a batch fail to load, it automatically switches to individual retrieval mode and analyzes only valid channels.
- **Resampling**: When the target and auxiliary channels have different sampling rates, the data is automatically downsampled to match the slower rate.
- **Internal PSD Basis**: The internal representation is unified as PSD; ASD display is converted only at rendering time. `coherence_threshold` is applied on amplitude coherence basis when `asd=True`.
- **Memory Management**: When handling a very large number of channels, adjust `batch_size` and `block_size` to control memory usage.

### Top-N Update Block Size

`BrucoResult` Top-N updates process channels in blocks.
The block size is determined in the following order:

1. `block_size` argument (`int` or `"auto"`)
2. `GWEXPY_BRUCO_BLOCK_SIZE` environment variable (`int` or `"auto"`)
3. Default `256`

When set to `"auto"`, it uses `GWEXPY_BRUCO_BLOCK_BYTES` to estimate:

```
max_cols = (block_bytes // (n_bins * 8)) - top_n
block_size = clamp(max_cols, 16, 1024)
```

To determine a target `block_size`, use this as a guideline:

```
block_bytes ~= (top_n + block_size) * n_bins * 8
```

Example: `n_bins=20000`, `top_n=5`, `block_size=256`

```bash
export GWEXPY_BRUCO_BLOCK_SIZE=auto
export GWEXPY_BRUCO_BLOCK_BYTES=41760000
```

### Benchmark

Run a simple benchmark of `update_batch` with `scripts/benchmarks/bruco_bench.py`:

```bash
python scripts/benchmarks/bruco_bench.py --n-bins 20000 --n-channels 300 --top-n 5 --block-size auto
```

Reference values (environment-dependent):

```
[gwexpy_native]
  mean_time_s=0.200429  std=0.003525
  peak_rss_mb=623.9
  block_size_resolved=414
```

## API Reference

### `Bruco`

**`__init__(self, target_channel: str, aux_channels: List[str], excluded_channels: List[str] = None)`**
- `target_channel`: The main channel to analyze.
- `aux_channels`: List of auxiliary channel names for comparison.
- `excluded_channels`: List of channel names to exclude from analysis.

**`compute(self, start=None, duration=None, fftlength=2.0, overlap=1.0, parallel=4, batch_size=100, top_n=5, block_size=None, ...) -> BrucoResult`**
- `start`: GPS start time. Can be omitted if inferable from data (`target_data` or `aux_data` dict).
- `duration`: Length of analysis data (seconds). Can be omitted if inferable.
- `fftlength`: FFT length for spectral computation (seconds).
- `overlap`: Overlap length (seconds).
- `parallel`: Number of parallel jobs for reading data and computing coherence.
- `batch_size`: Number of channels to fetch at once.
- `top_n`: Number of top channels to retain per frequency bin.
- `block_size`: Block size for Top-N updates (`int` or `"auto"`).
- `target_data`: (`TimeSeries`) Pre-fetched target data.
- `aux_data`: (`TimeSeriesDict` or `Iterable`) Pre-fetched auxiliary channel data.
- `preprocess_batch`: (`Callable`) Callback function for batch preprocessing.

### `BrucoResult`

**`plot_coherence(self, ranks=None, channels=None, max_channels=3, asd=True, coherence_threshold=0.0, save_path=None)`**
- Plots the coherence spectrum.
- **Default behavior**: When neither `channels` nor `ranks` is specified, automatically selects and plots the channels with the highest maximum coherence.
- `channels`: Specify particular channel names to plot.
- `ranks`: Specify particular ranks (0=highest) to plot (legacy behavior).
- `asd=True`: Display amplitude coherence ($\sqrt{C_{xy}^2}$).
- `asd=False`: Display squared coherence ($C_{xy}^2$).
- `coherence_threshold`: Draws a horizontal line at this value without conversion, so give an amplitude coherence when `asd=True` and a squared coherence when `asd=False`. No line is drawn for `0.0`.

**`plot_projection(self, ranks=None, channels=None, max_channels=3, asd=True, coherence_threshold=0.0, save_path=None)`**
- Plots the target ASD and noise projections.
- **Default behavior**: When neither `channels` nor `ranks` is specified, automatically selects and plots the channels with the highest maximum coherence.
- `channels`: Specify particular channel names to plot.
- `ranks`: Specify particular ranks to plot (legacy behavior).
- `asd=True`: Display as ASD (Amplitude Spectral Density). `False` for PSD.
- `coherence_threshold`: Masks contributions at frequencies with coherence below this value as `NaN` (appears as gaps in the plot). It is an amplitude coherence when `asd=True` and a squared coherence when `asd=False`.

**`generate_report(self, output_dir, max_rows=2000, coherence_threshold=0.5, plot_ranks=3, asd=True) -> str`**
- Generates a report (`index.html`, `projection.png`, `coherence.png`) in the specified directory and returns the path of `index.html`.
- `output_dir`: Output directory (required).
- `max_rows`: Maximum number of rows in the per-frequency table.
- `coherence_threshold`: Coherence threshold for the plots, the projection and the list of significant peaks. It is an amplitude coherence when `asd=True`.
- `plot_ranks`: Number of ranks to plot.
- `asd`: `True` for ASD and amplitude coherence, `False` for PSD and squared coherence.
