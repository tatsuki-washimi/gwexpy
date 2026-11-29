---
myst:
  html_meta:
    description: "Mathematical definitions and normalization conventions for the Fourier transform, amplitude spectra, PSD and ASD, Parseval's theorem, windows, GWexpy's transient-mode FFT, and how NumPy, SciPy, GWpy, GWexpy, LIGO DTT and Virgo dataDisplay name and scale them."
---

# Fourier Transform and Spectral Conventions

Different analysis tools use different names and normalizations for the same mathematical quantities.
LIGO DiagGui/DTT labels its default ASD display "Power Spectrum", and Virgo dataDisplay labels its amplitude-density plot "FFT".
A unit label such as `V/√Hz` or `nT/Hz` does not by itself identify the estimator behind a number.
This page is the shared reference for the definitions, units and normalizations that GWexpy documentation relies on, and for comparing spectra produced by different tools.

:::{note}
**Evidence levels.** Statements are tagged by how they were established.

- **[Math]** a general mathematical result, independent of any tool.
- **[Doc]** stated in the official documentation of the tool (cited in {ref}`spectral-conventions-en-references`).
- **[Source]** read in the source code of a specific version (cited with the commit or version).
- **[Run]** reproduced by the script that accompanies this page ({ref}`spectral-conventions-en-numerics`).
- **[Hypothesis]** an interpretation that is not confirmed by any of the above.

Where a source could not be obtained, the page says so and does not fill the gap from the name of an option.
:::

This page does not change any GWexpy behavior.
Algorithm assumptions stay in [Validated Algorithms](validated_algorithms.md), the short convention checklist stays in [Prerequisites and Conventions](prerequisites_and_conventions.md), and API usage stays in the [API Reference](../reference/index.md).

(spectral-conventions-en-notation)=
## 0. Notation

| Symbol | Meaning |
| --- | --- |
| $U$ | physical unit of the input time series (for example V, Pa, nT) |
| $x_n$, $n=0,\dots,N-1$ | samples, $x_n = x(t_0 + n\,\Delta t)$ |
| $\Delta t$, $f_s=1/\Delta t$ | sample interval and sampling frequency |
| $N$ | number of samples in one transform (FFT length, including any zero padding) |
| $L$ | number of samples of the actual record before padding; $N \ge L$ |
| $T = N\,\Delta t$ | duration covered by one transform |
| $\Delta f = 1/T = f_s/N$ | frequency-bin spacing |
| $w_n$ | window; $\sum w$ and $\sum w^2$ are taken over the $L$ non-padded samples |
| $X_k$ | raw DFT coefficient, $k=0,\dots,N-1$ |

(spectral-conventions-en-fundamentals)=
## 1. Fourier transform fundamentals

### 1.1 Continuous Fourier transform

For a signal $x(t)$ with unit $U$, the continuous transform used throughout this page is

$$
\tilde{x}(f) = \int_{-\infty}^{\infty} x(t)\, e^{-2\pi i f t}\, dt ,
\qquad
x(t) = \int_{-\infty}^{\infty} \tilde{x}(f)\, e^{+2\pi i f t}\, df .
$$

The unit of $\tilde{x}(f)$ is $U\cdot\mathrm{s} = U/\mathrm{Hz}$.
This sign and scaling (the $-$ sign in the forward transform, no $1/\sqrt{2\pi}$, frequency $f$ rather than angular frequency) is a convention.
Physics texts that use $e^{+i\omega t}$ in the forward transform, or angular frequency, produce complex conjugates or factors of $2\pi$ of the same physical content.
**[Math]**

### 1.2 Discrete Fourier transform

For $N$ samples, the DFT in the convention of NumPy, SciPy and FFTW is

$$
X_k = \sum_{n=0}^{N-1} x_n\, e^{-2\pi i\, kn/N},
\qquad
x_n = \frac{1}{N}\sum_{k=0}^{N-1} X_k\, e^{+2\pi i\, kn/N}.
$$

$X_k$ has the same unit $U$ as $x_n$: it is a plain sum, with no $\Delta t$ and no $1/N$.
Bin $k$ corresponds to frequency $f_k = k\,f_s/N$ for $0\le k\le N/2$; bins above $N/2$ represent negative frequencies $f_k - f_s$.
For real input, $X_{N-k} = X_k^{*}$ (Hermitian symmetry), so only $k=0,\dots,\lfloor N/2\rfloor$ carry independent information.
That one-sided half is what `numpy.fft.rfft` returns.
**[Math]**

### 1.3 Relation between the DFT and the continuous transform

If $x(t)$ is nonzero only inside the sampled interval, the Riemann sum $\tilde{x}(f_k)\approx \Delta t\,X_k$ approximates the continuous transform (unit $U/\mathrm{Hz}$) up to sampling effects such as aliasing.
The factor $\Delta t$ is what turns a unit-$U$ DFT sum into a density in $U/\mathrm{Hz}$.
It is the reason that "amplitude spectrum" ($U$) and "spectral density" ($U/\mathrm{Hz}$ or $U/\sqrt{\mathrm{Hz}}$) are different objects.
**[Math]**

### 1.4 The FFT is an algorithm

"FFT" names a family of algorithms that evaluate the DFT in $O(N\log N)$ operations.
It does not specify what is plotted.
After the transform, a tool chooses a scale factor ($1$, $1/N$, $\Delta t$, $\sqrt{\Delta t/N}$, $1/\sum w$, ...), whether to double the one-sided values, whether to apply a window, and whether to take a magnitude.
Two tools that both "compute an FFT" can therefore report numbers that differ by factors of $N$, $\sqrt{N}$, $\sqrt{2}$ or the window's coherent gain, with equally valid labels.
**[Math]**

### 1.5 Complex coefficients and phase

Write $X_k = |X_k|\,e^{i\varphi_k}$.
With the forward sign $e^{-i\cdot}$ above, a cosine $A\cos(2\pi f_k t_n + \phi)$ sampled from $t=0$ at the first sample gives $X_k = \tfrac{N A}{2}\,e^{i\phi}$, so $\varphi_k=\phi$ is the phase of the cosine **at the first sample of the transformed block**.
The phase is therefore defined relative to the time origin of the block, not to GPS time or to $t=0$ of any other clock.
A delay $\tau_d$ of the same waveform multiplies the coefficient by $e^{-2\pi i f \tau_d}$, which decreases the phase for a positive delay.
Opposite sign conventions (for example $e^{+i\omega t}$) flip the sign of every phase.
**[Math]**

### 1.6 Axes and quantities that are tied together

| Quantity | Relation | Remark |
| --- | --- | --- |
| Sample interval | $\Delta t = 1/f_s$ | |
| Observation time of the data | $T_{\mathrm{obs}} = L\,\Delta t$ | physical length of the record |
| Transform duration | $T = N\,\Delta t$ | equals $T_{\mathrm{obs}}$ only without padding |
| Bin spacing | $\Delta f = 1/T = f_s/N$ | set by the transform length, **including padding** |
| Nyquist frequency | $f_s/2$ | the last bin of an even-length one-sided spectrum |
| Number of one-sided bins | $\lfloor N/2\rfloor + 1$ | |

$\Delta f$ is the spacing of the output grid.
It is not the same thing as the frequency resolution (the ability to separate two lines), which is set by $T_{\mathrm{obs}}$ and the window ({ref}`spectral-conventions-en-windows`).

(spectral-conventions-en-quantities)=
## 2. Spectral quantities and units

All formulas below are for a real input of unit $U$ and a **one-sided** spectrum ($0\le f\le f_s/2$).
Let $w_n$ be a window of $L$ samples ($w_n=1$ for the rectangular window) and $\mathrm{rfft}$ the DFT of the windowed, optionally zero-padded block.
Write $S_1=\sum_n w_n$ and $S_2=\sum_n w_n^2$.
Define the interior bins as $0<k<N/2$, and let $m_k=1$ at DC ($k=0$) and at the even-length Nyquist bin ($k=N/2$), and $m_k=2$ at all other (interior) bins.

| Quantity | Definition (bin $k$) | Unit | Notes |
| --- | --- | --- | --- |
| Raw DFT coefficient | $X_k=\sum_n w_n x_n e^{-2\pi i kn/N}$ | $U$ | NumPy `fft`/`rfft`; no scaling at all |
| Complex amplitude spectrum | $C_k = m_k X_k / S_1$ | $U$ | $\lvert C_k\rvert$ is the amplitude of a sinusoid in that bin; keeps the phase |
| Peak amplitude spectrum | $\lvert C_k\rvert$ | $U$ (peak) | for a sinusoid $A\sin(2\pi f_k t)$, $\lvert C_k\rvert = A$ |
| Coherent-gain-normalized RMS amplitude spectrum | $\sqrt{P_k}$ ($\lvert C_k\rvert/\sqrt{2}$ interior; $\lvert C_k\rvert$ at DC/Nyquist) | $U_{\mathrm{rms}}$ | equals $\mathrm{ASD}_k\sqrt{\mathrm{ENBW}}$; distinct from bin RMS ($\mathrm{ASD}_k\sqrt{\Delta f}$) except for an unpadded rectangular window |
| Coherent-gain-normalized power spectrum | $P_k = m_k\lvert X_k\rvert^2 / S_1^{2}$ ($\tfrac12\lvert C_k\rvert^2$ interior; $\lvert C_k\rvert^2$ at DC/Nyquist) | $U^2$ | SciPy `scaling="spectrum"`; sum over bins is **not** the total power for non-rectangular windows |
| Power spectral density | $S_k = m_k\,\Delta t\,\lvert X_k\rvert^2 / S_2$ | $U^2/\mathrm{Hz}$ | SciPy `scaling="density"`, GWpy/GWexpy `psd` |
| Amplitude spectral density | $\sqrt{S_k}$ | $U/\sqrt{\mathrm{Hz}}$ | GWpy/GWexpy `asd` |
| Bin-integrated power | $S_k\,\Delta f$ | $U^2$ | PSD integrated over one bin of width $\Delta f$; its square root $\sqrt{S_k\,\Delta f}=\mathrm{ASD}_k\sqrt{\Delta f}$ is the **bin RMS** |

**[Math]** for the definitions; the tool names in the notes are verified in {ref}`spectral-conventions-en-tools`.

### 2.1 Which conversions are exact

Let $\mathrm{ENBW}$ be the equivalent noise bandwidth of the window and $\mathrm{CG}$ its coherent gain,

$$
\mathrm{ENBW} = \frac{f_s\,S_2}{S_1^{2}} ,\qquad
\mathrm{CG} = \frac{S_1}{L}\ \text{(for an unpadded record, } L=N\text{)} .
$$

For an unpadded record, $\mathrm{ENBW}=\Delta f\cdot N S_2/S_1^2$, which is $\Delta f$ for the rectangular window and $1.5\,\Delta f$ for the Hann window.
The ratio of the power spectrum to the PSD is then exactly this bandwidth:

$$
\frac{P_k}{S_k} = \frac{m_k|X_k|^2/S_1^{2}}{m_k\Delta t\,|X_k|^2/S_2}
= \frac{S_2}{\Delta t\,S_1^{2}} = \mathrm{ENBW}\quad[\mathrm{Hz}] ,
$$

and it does not depend on zero padding, because $S_1$ and $S_2$ are sums over the real samples.
This matches the statement in the SciPy documentation that the ratio of the `spectrum` scaling to the `density` scaling is `sum(abs(window)**2)*fs / abs(sum(window))**2` **[Doc]**.
Consequences, all **[Math]**:

- **Bin RMS versus coherent-gain-normalized RMS amplitude.**
  The **bin RMS** is $\sqrt{S_k\,\Delta f} = \mathrm{ASD}_k\,\sqrt{\Delta f}$ by definition: it is the square root of the physical power integrated over one frequency bin of width $\Delta f$.
  The **coherent-gain-normalized RMS amplitude** is $|C_k|/\sqrt{2} = \mathrm{ASD}_k\,\sqrt{\mathrm{ENBW}}$ (interior bins).
  These two quantities coincide **only for an unpadded rectangular window**, where $\mathrm{ENBW}=\Delta f$.
  For a Hann window without padding, $\mathrm{ENBW}=1.5\,\Delta f$, so the coherent-gain-normalized RMS amplitude is $\sqrt{1.5}$ times the bin RMS, while the bin RMS itself remains $\mathrm{ASD}_k\,\sqrt{\Delta f}$.
- **PSD multiplied by the bin width** ($S_k\Delta f$) is the physically integrated power in the bin.
  **SciPy's `scaling="spectrum"`** ($P_k$) is a different quantity: it is normalized so that a sinusoid centered on a bin reads its correct power, which makes it larger than $S_k\Delta f$ by the factor $\mathrm{ENBW}/\Delta f$ (1.5 for Hann).
  Summing $P_k$ over the bins that a line leaks into overcounts its power by the same factor (Section {ref}`spectral-conventions-en-numerics`, Table 4).
- **Peak versus RMS** is a factor $\sqrt2$ **only for a sinusoid**.
  A broadband noise has no peak amplitude, and the "peak amplitude spectrum" $|C_k|$ of noise is just $\sqrt2$ times its coherent-gain-normalized RMS amplitude with no physical meaning of its own.
- **Complex spectrum versus its magnitude**: the complex spectrum keeps the phase and can be inverted; the magnitude cannot.
  Averaging complex values, averaging magnitudes and averaging powers give different results for non-coherent data ({ref}`spectral-conventions-en-averaging`).
- **A line and noise scale differently.**
  For a sinusoid the peak amplitude spectrum does not depend on $T$, while the ASD of the line grows as $A\sqrt{T/2}$ (rectangular window).
  For stationary noise the peak amplitude level falls as $1/\sqrt{T}$, while the ASD does not depend on $T$.
  Units alone cannot tell which behavior a plot has.

### 2.2 The name "Power Spectrum"

"Power Spectrum" is used for at least three different things.

1. **A mathematical object**: the squared magnitude of the Fourier coefficients, $U^2$ ($P_k$ above, or $|X_k|^2$).
2. **SciPy and similar libraries**: `scaling="spectrum"`, in $U^2$, coherent-gain normalized.
3. **A GUI label**: LIGO DiagGui/DTT's plot called "Power Spectrum" is, in the source examined, an amplitude spectral density in $U/\sqrt{\mathrm{Hz}}$ ({ref}`spectral-conventions-en-tools`).

Always resolve the label to a formula and a unit before comparing two spectra.

(spectral-conventions-en-parseval)=
## 3. Parseval's theorem, RMS and BRMS

### 3.1 Discrete Parseval theorem

For the unwindowed DFT of $N$ real samples **[Math]**,

$$
\sum_{n=0}^{N-1} x_n^2 = \frac{1}{N}\sum_{k=0}^{N-1} |X_k|^2 ,
\qquad\text{so}\qquad
\overline{x^2} \equiv \frac1N\sum_n x_n^2 = \frac{1}{N^2}\sum_{k=0}^{N-1}|X_k|^2 .
$$

Folding the negative-frequency half onto the positive half gives the one-sided form: interior bins carry $2|X_k|^2$, while DC ($k=0$) and the Nyquist bin ($k=N/2$, even $N$ only) are their own mirror images and are counted **once**.
This is why one-sided PSDs double every bin except DC and Nyquist.
With the rectangular window, one segment and no detrending,

$$
\sum_{k=0}^{\lfloor N/2\rfloor} S_k\,\Delta f = \overline{x^2}
\quad\text{(mean square, including the DC offset).}
$$

**[Run]**: for 8 s of seeded white noise plus a 3 V offset at 1024 Hz, $\sum S_k\Delta f = 10.1157\,\mathrm{V^2}$ and $\overline{x^2}=10.1157\,\mathrm{V^2}$.

### 3.2 Mean square, variance and RMS

$\overline{x^2} = \sigma^2 + \bar{x}^2$: the mean square is the variance plus the squared mean.
For a **single segment with a rectangular window**, Parseval's theorem gives an exact algebraic equality: $\sum S_k\,\Delta f = \overline{x^2}$ without detrending, and $\sum S_k\,\Delta f = \sigma^2$ when the segment mean is subtracted (`detrend="constant"`).
For a **general window** $w_n$ on a single detrended segment, the PSD is normalized by $S_2=\sum w_n^2$, so Parseval's theorem gives the **window-weighted** mean square

$$
\sum_{k=0}^{\lfloor N/2\rfloor} S_k\,\Delta f = \frac{1}{S_2}\sum_{n=0}^{L-1} w_n^2\,(x_n - \bar{x})^2,
$$

which differs from the unweighted sample variance $\sigma^2$ of that block.
**Welch's method** averages these window-weighted periodograms across overlapping segments, and SciPy's `welch` (and GWpy/GWexpy `psd`) use `detrend="constant"` by default.
Thus $\sum S_k\,\Delta f \approx \sigma^2$ holds in expectation for stationary data (and approximately for long records), rather than as an exact algebraic identity for a finite realization.
**[Run]**: for the 8 s record above with `detrend="constant"`, a single rectangular segment gives $\sum S_k\Delta f = 1.02699\,\mathrm{V^2}$, matching the sample variance exactly, whereas a Hann/50 %-overlap Welch estimate gives $1.02205\,\mathrm{V^2}$.
A linear detrend removes a trend as well, and any DC or slow drift in the band below the first bin is lost.

### 3.3 RMS and BRMS from a PSD or ASD

The band-limited RMS of the fluctuation part is

$$
x_{\mathrm{rms}}(f_1,f_2) = \sqrt{\int_{f_1}^{f_2} S(f)\,df}
\;\approx\;\sqrt{\sum_{f_k\in[f_1,f_2]} S_k\,\Delta f}
= \sqrt{\sum_{f_k\in[f_1,f_2]} \mathrm{ASD}_k^2\,\Delta f}.
$$

Conditions that must hold for this to equal the true band RMS **[Math]**:

- the PSD is a proper one-sided density normalized by $S_2$ (window-corrected), as for `scaling="density"`; it is **not** valid to sum the `scaling="spectrum"` values for a window other than the rectangular one;
- the signal is stationary over the averaged data, and the band edges are wide compared with $\Delta f$ and the window's main lobe, so that the leakage across the edges is negligible;
- DC and slow trends are handled as in Section 3.2 (the band excludes DC unless the mean is meant to be included).

**[Run]**: for a 100 Hz sinusoid ($A=2$ V, RMS $\sqrt2$ V) plus seeded unit white noise sampled at 1024 Hz, the 90–110 Hz band RMS integrated from a Hann/50 %-overlap Welch PSD is $1.4268\,\mathrm{V}$, against $1.4280\,\mathrm{V}$ expected from $\sqrt{A^2/2 + 20\,\mathrm{Hz}\cdot 2\sigma^2/f_s}$.

Virgo dataDisplay's `rms` curve in the FFT plot is described, in the manual, as the integrated rms computed over the FFT module from the Nyquist frequency down to 0 Hz, whose value at 0 Hz is the rms of the signal **[Doc]**.
That is a cumulative integral from high to low frequency, which is a different presentation from a band-limited $\sqrt{\sum S\Delta f}$ at fixed edges.
Its exact scaling beyond this description was not verified.

(spectral-conventions-en-windows)=
## 4. Windows and spectral density estimation

### 4.1 Window constants

For a window $w_n$ of $N$ samples (periodic form, as used by `scipy.signal.get_window` with its default `fftbins=True`), **[Math]** and **[Run]**:

| Window (no padding) | Coherent gain $\mathrm{CG}=S_1/N$ | $\mathrm{ENBW}/\Delta f$ | $\sqrt{\mathrm{ENBW}/\Delta f}$ |
| --- | --- | --- | --- |
| Rectangular (`boxcar`) | 1 | 1 | 1 |
| Hann | 0.5 | 1.5 | 1.2247 |
| Flat top (SciPy) | 0.2156 | 3.770 | 1.942 |

Applying a window multiplies the data by $w_n$ before the transform.
The **coherent gain** is the factor by which the window lowers the peak of a sinusoid centered on a bin: with a Hann window the uncorrected amplitude reads $A/2$.
The corrected value divides by $\mathrm{CG}$, which is what $C_k=2X_k/S_1$ does.
The **ENBW** is the width of a rectangle of height equal to the window's peak power response that has the same area as the window's power response.
It sets how much broadband noise power the window admits relative to a rectangular window, and therefore how an amplitude-normalized spectrum converts to a density (Section 2.1).

### 4.2 Bin spacing, ENBW and resolving power

Three widths are routinely confused.

- **Bin spacing** $\Delta f=1/T$: the grid of the output, set by the transform length, **including padding**.
- **ENBW** $=f_s S_2/S_1^2$: the noise bandwidth of the window, set by the window and the **non-padded** record length (it equals $\Delta f\cdot N S_2/S_1^2$ without padding).
- **Frequency resolution**: the ability to separate two nearby lines, set by the main-lobe width of the window and the observation time $T_{\mathrm{obs}}$, roughly $\gtrsim 1/T_{\mathrm{obs}}$ (wider for a tapered window).

**Zero padding** (increasing $N$ at fixed $L$) shrinks the bin spacing and interpolates the spectrum of the same finite record.
It **does not improve the resolving power**: the main lobe has the same width and no new information is added.
It also changes the meaning of a $1/N$ normalization: a $1/N$ transform scales the amplitude by $L/N$ ({ref}`spectral-conventions-en-transient`), whereas $S_1$ and $S_2$ are computed over the real samples and are not affected.

**[Run]**, 2 s sinusoid ($A=2$ V, 100 Hz) padded to 8 s:

| Quantity | Result | Interpretation |
| --- | --- | --- |
| `TimeSeries.fft(nfft=8192)` peak (GWpy convention, $1/N$) | 0.5 V | scaled by $L/N=1/4$ |
| $2\lvert X_k\rvert/S_1$ peak with $S_1$ over the real samples | 2.0 V | amplitude preserved |
| ASD peak (SciPy `welch`, `nperseg`=2048, `nfft`=8192) | 2.0 V/√Hz | equals $A\sqrt{L/2}$ with $L=2$ s, **not** $T=8$ s |
| White-noise ASD level, same padding | 0.04504 V/√Hz | equals the unpadded level; expected $\sqrt{2\sigma^2/f_s}=0.04419$ for the infinite-sample mean |

The bin spacing falls from 0.5 Hz to 0.125 Hz in this example while the resolving width stays about $1/L=0.5$ Hz.

### 4.3 Spectral leakage

A finite record is the product of the signal and a rectangular gate, so each line is convolved with the gate's spectrum, a sinc function with slowly decaying sidelobes.
A line that does not sit on a bin center spreads over many bins.
A taper (Hann, flat top) lowers the sidelobes at the price of a wider main lobe and a larger ENBW.
For lines that must be read as amplitudes, a flat-top window keeps the peak reading nearly independent of the offset from a bin center; for broadband noise a Hann window with overlap is the usual compromise.

### 4.4 Welch's method and overlap

Welch's method splits the record into segments of $N$ samples that may overlap, windows each, computes the one-sided PSD of each, and averages the PSDs.
Averaging $K$ independent segments reduces the relative standard deviation of the PSD estimate roughly as $1/\sqrt{K}$.
Overlap recovers some of the data that a taper gives little weight; for a Hann window 50 % overlap is the common choice, and SciPy's documentation describes it as a reasonable trade-off **[Doc]**.
Overlapping segments are correlated, so the effective number of independent averages is smaller than the number of segments.
The frequency resolution is not improved by averaging: it stays set by the segment length $T$.

(spectral-conventions-en-averaging)=
### 4.5 Amplitude averaging, power averaging and the median

Let $a_k^{(m)}=\sqrt{S_k^{(m)}}$ be the single-segment ASD estimate (in $U/\sqrt{\mathrm{Hz}}$) of bin $k$ in segment $m$.
For stationary complex Gaussian noise, $S_k^{(m)}$ is exponentially distributed with mean $\mathrm{PSD}_k$, so $a_k^{(m)}$ follows a Rayleigh distribution.
In the **limit of many independent segments ($K\to\infty$)**, three common estimators of the stationary noise ASD converge to different values **[Math]**:

| Estimator | Definition | Large-$K$ limit for Gaussian white noise |
| --- | --- | --- |
| Power average (Welch) | $\sqrt{\langle (a^{(m)})^2\rangle}$ | the true ASD |
| Amplitude (magnitude) average | $\langle a^{(m)}\rangle$ | $\tfrac{\sqrt\pi}{2}\,\mathrm{ASD}=0.8862\,\mathrm{ASD}$ |
| Median of the amplitude, uncorrected | $\mathrm{median}(a^{(m)})$ | $\sqrt{\ln 2}\,\mathrm{ASD}=0.8326\,\mathrm{ASD}$ |

Because $a_k^{(m)}$ is Rayleigh-distributed, its expectation is below the root-mean-square.
Averaging amplitudes therefore does **not** converge to $\sqrt{\text{averaged power}}$ as $K\to\infty$, and the uncorrected median converges to a lower value still unless a bias correction is applied.
GWpy's `median` average applies a bias correction for Gaussian noise (so that it estimates the same PSD as the mean), and its default PSD method is `median` **[Source]**.
For data with glitches or lines that are not present in every segment, the median is more robust than the mean; for stationary Gaussian noise they agree after correction.

**[Run]**: for 1024 s of seeded white noise at 1024 Hz, Hann window, 1 s segments and 50 % overlap (2047 segments), the ratio to the true ASD is 1.0004 (power mean, equal to `TimeSeries.asd(method="welch")`), 0.8867 (magnitude average; expected 0.8862), 0.8334 (uncorrected median of magnitudes; expected 0.8326), and 1.0008 for `TimeSeries.asd(method="median")`.

(spectral-conventions-en-transient)=
## 5. GWexpy transient-mode FFT

This section is derived from the current source of `TimeSeries.fft(mode="transient")` (`gwexpy/timeseries/_spectral_fourier.py`, `_fft_transient`), its inverse `FrequencySeries.ifft` (`gwexpy/frequencyseries/frequencyseries.py`) and the tests in `tests/timeseries/test_fft.py`.
The name "transient" was not used to infer the specification.

### 5.1 Purpose

The mode provides a one-sided **complex amplitude spectrum with a built-in inverse and padding bookkeeping** for a finite record: it can pad the record (left and right, with zeros or by reflection), choose a convenient transform length, and `FrequencySeries.ifft()` restores the original samples, trimming the padding **[Source]**.
It is intended for analyzing the Fourier content of a single finite segment, such as a transient, and for round trips such as filtering in the frequency domain.
It is not a density estimator and applies no window and no averaging.

### 5.2 Definition

Let $x_0,\dots,x_{L-1}$ be the samples (after any padding, $N$ samples) and $X_k=\sum_{n=0}^{N-1}x_n e^{-2\pi i kn/N}$ the unwindowed DFT of the padded block, computed with `numpy.fft.rfft`.
The returned coefficients are **[Source]**

$$
c_k = m_k\,\frac{X_k}{N},
\qquad
m_k=\begin{cases}
1 & k=0\ \text{(DC)},\\
1 & k=N/2\ \text{with } N \text{ even (Nyquist)},\\
2 & \text{all other } k=1,\dots,\lfloor N/2\rfloor .
\end{cases}
$$

In words: $c_k = \mathrm{rfft}(x)/N$ with every bin doubled except DC and, for even $N$, the Nyquist bin.
The output unit is the unit $U$ of the input (not $U/\mathrm{Hz}$), and the frequency axis is $f_k = k\,f_s/N$ with $N$ the **padded** length (`numpy.fft.rfftfreq`).
The output is complex and its length is $\lfloor N/2\rfloor+1$.

**Relation to GWpy's `mode="gwpy"` default.** GWpy's `fft` computes `rfft(x, n=nfft)/nfft` and doubles **every** bin except DC, including the Nyquist bin **[Source]** (GWpy 4.0.1).
The transient mode differs only in the Nyquist bin of an even-length transform, where GWpy's value is twice the transient one.
**[Run]**: for the padded damped oscillation the maximum difference over all bins except the Nyquist bin is exactly 0, and the Nyquist ratio (GWpy/transient) is 2; the tests assert that the Nyquist bin of an even-length transient transform is not doubled.

### 5.3 What the value means

With $m_k$ defined as above ($m_k=1$ at DC and at the even-$N$ Nyquist bin, and $m_k=2$ at all interior bins), $c_k/m_k = X_k/N$ is the **time average over the transform interval** of $x(t)e^{-2\pi i f_k t}$:

$$
\frac{c_k}{m_k} = \frac{1}{N}\sum_{n=0}^{N-1} x_n\,e^{-2\pi i kn/N}
\simeq \frac{1}{T}\int_0^{T} x(t)\,e^{-2\pi i f_k t}\,dt
\quad(\text{rectangular gate over } [0,T)),
$$

with $T=N\Delta t$ the length of the (padded) transform.
Two readings follow **[Math]**.

- **Stationary sinusoid filling the whole block**: $|c_k|=A$ at a bin-centered interior frequency ($m_k=2$), the peak amplitude in $U$, independent of $T$.
  The phase of $c_k$ is the phase of the cosine at the first sample of the block ({ref}`spectral-conventions-en-fundamentals`, Section 1.5).
  **[Run]**: $1.5\cos(2\pi\cdot 100\,t+0.7)$ gives $|c_{100}|=1.5$ and $\arg c_{100}=0.7$ rad.
- **Finite transient**: the discrete approximation to the continuous Fourier transform ({ref}`spectral-conventions-en-fundamentals`, Section 1.3) and the exact discrete relation to $c_k$ are

  $$
  \tilde{x}(f_k) \simeq \Delta t\,X_k = \frac{T}{m_k}\,c_k \quad [U/\mathrm{Hz}],
  $$

  where $T=N\Delta t$ and $m_k=1$ at DC and Nyquist (even $N$), $m_k=2$ at interior bins.
  Here $\tilde{x}(f_k)\simeq \Delta t\,X_k$ is a sampling approximation (up to aliasing), whereas $\Delta t\,X_k = (T/m_k)\,c_k$ is an **exact discrete identity** for the transform output.
  Because padding with zeros adds $x_n=0$ terms to the DFT sum $X_k$, $\Delta t\,X_k = (T/m_k)\,c_k$ is invariant under zero padding **provided it is evaluated at the same physical frequency $f$** (for example at matching bin frequencies across grids, as samples of the same underlying DTFT) **and with the same time origin** (right-side padding `pad_right` keeps the first sample $t=0$ fixed; left-side padding `pad_left` shifts the time origin by $\mathrm{pad\_left}\,\Delta t$ and multiplies the complex spectrum by $e^{-2\pi i f\,\mathrm{pad\_left}\,\Delta t}$).
  Its squared magnitude integrates to the energy $\sum x_n^2\Delta t$ of the transient (Parseval).
  $|c_k|$ itself is **not** invariant under zero padding: it scales as $1/T$.

### 5.4 Stationary signals versus finite transients

| | Stationary signal (line or noise) | Finite transient |
| --- | --- | --- |
| What grows with more data | the record becomes more informative; the line amplitude and the noise density are unchanged | nothing: all the energy is already in the record |
| Natural quantity | $\lvert C_k\rvert$ for lines ($U$), ASD for noise ($U/\sqrt{\mathrm{Hz}}$) | $\tilde x(f)$ ($U/\mathrm{Hz}$), or the energy spectral density $\lvert \tilde x\rvert^2$ ($U^2/\mathrm{Hz}^2$) |
| Effect of zero padding the transform | the bin spacing shrinks; the $1/N$ amplitude is diluted by $L/N$ unless $S_1$ is used | the bin spacing shrinks; $\lvert c_k\rvert\propto 1/T$ while $(T/m_k)c_k$ is unchanged (at fixed $f$ and time origin) |
| Averaging | segments are averaged (Welch) | a single block, no averaging |

The transient mode applies a $1/N$ amplitude normalization suited to reading a line's peak amplitude.
For a transient the physically stable quantity is $\tilde x(f_k) \simeq (T/m_k)\,c_k$ ($(T/2)\,c_k$ at interior bins).

### 5.5 Zero-padding the analysis interval versus lengthening the signal

These are different operations and have different effects.

- **Extending the analysis interval with zeros** (`pad_right`, `pad_left`, or `nfft` larger than the record): the signal is unchanged and $T$ grows.
  $|c_k|\propto 1/T$ because the same transient is averaged over a longer interval.
  $(T/m_k)\,c_k$ (at fixed physical frequency $f$ and time origin) and the energy are unchanged.
- **Lengthening the signal itself** (the oscillation really lasts longer, for example a larger decay time $\tau$ at fixed $T$): more of the interval is occupied and $|c_k|$ increases.

For the damped oscillation $x(t)=A\,e^{-t/\tau}\sin(2\pi f_0 t)$ and $f_0\tau\gg1$, the peak of the continuous transform is $|\tilde x(f_0)|\approx A\tau/2$, so $|c_{\mathrm{peak}}|\approx A\tau/T$.

**[Run]**, $A=1$ V, $f_0=50$ Hz, $\tau=0.1$ s, 1 s record sampled at 1024 Hz (Figure 3 and Table 3):

| Transform length $T$ | $\Delta f$ | peak $\lvert c_k\rvert$ at 50 Hz | $A\tau/T$ | $(T/2)\,\lvert c_k\rvert$ | reconstruction of $\tilde x$ from the DFT, max relative error | energy: $\int\lvert x\rvert^2dt$ versus $\sum\lvert \tilde x\rvert^2\Delta f$ |
| --- | --- | --- | --- | --- | --- | --- |
| 1 s (no padding) | 1 Hz | 0.09998 | 0.1 | 0.04999 | $4.5\times10^{-14}$ | 0.0249747 and 0.0249747 |
| 4 s (zero-padded) | 0.25 Hz | 0.02500 | 0.025 | 0.04999 | $9.0\times10^{-14}$ | 0.0249747 and 0.0249747 |
| 16 s (zero-padded) | 0.0625 Hz | 0.006249 | 0.00625 | 0.04999 | $9.0\times10^{-14}$ | 0.0249747 and 0.0249747 |

On a fixed 16 s interval with a physically longer decay, the peak $|c_k|$ is 0.006249, 0.01250 and 0.02500 for $\tau=0.1,\,0.2,\,0.4$ s, against $A\tau/T=0.00625,\,0.0125,\,0.025$.

### 5.6 DC and Nyquist components

- DC ($k=0$): $c_0=X_0/N$, the mean of the block, **not** doubled.
  A constant signal of 1 gives $c_0=1$ (test `test_fft_transient_nyquist_even`).
- Nyquist ($k=N/2$, even $N$): not doubled; its mirror image coincides with itself.
  The same test shows that a constant signal has Nyquist coefficient 0 and that the DC value is unchanged.
- Odd $N$: there is no Nyquist bin, and every bin except DC is doubled (test `test_fft_transient_nyquist_odd`).

### 5.7 Time origin and metadata

The phase of $c_k$ is referred to the **first sample of the transformed block**, including any left padding.
`epoch` and `time_reference` are carried as metadata of the output and do not enter the values **[Source]**; **[Run]**: a series with `t0=0` and one with `t0=1000000000` give identical coefficients.
**[Run]**: delaying the damped oscillation by 16 samples changes the phase of its largest coefficient by 1.37445 rad, equal to $\arg e^{-2\pi i f\,16\Delta t}$ at 50 Hz.
To refer the phase to another instant $t_r$ (for example a merger time), multiply by $e^{+2\pi i f (t_r-t_{\text{first}})}$ explicitly; the transient mode does not do it.

### 5.8 Windows, padding and options

- The transient mode has **no window argument**: the data are transformed with a rectangular window.
  A window applied beforehand changes the amplitude by the coherent gain, which the caller must correct ({ref}`spectral-conventions-en-windows`; this is the assumption stated in [Validated Algorithms](validated_algorithms.md)).
- `pad_left` and `pad_right` are in samples when given as integers and in seconds when given as a float or a `Quantity`; `pad_mode` is `"zero"` or `"reflect"`.
  Reflection is a different signal, not a zero extension, and it changes the content.
- `nfft` must be at least the padded length; a smaller value raises `ValueError`.
  Without `nfft`, the length is the padded length, optionally extended by `other_length` (for linear convolution) and rounded up with `nfft_mode="next_fast_len"`.
- GWpy's default mode, by contrast, calls `rfft(x, n=nfft)`, so an `nfft` smaller than the record truncates it without error.

### 5.9 Inverse transform

`FrequencySeries.ifft()` uses the transient inverse automatically for spectra created by the transient mode (`mode="auto"`).
It divides every bin except DC by 2, multiplies by $N$, applies `numpy.fft.irfft`, and trims the padding using the stored padding and original length **[Source]**.
This restores the original samples exactly for odd $N$ and for even $N$ when the Nyquist coefficient is zero.
For even $N$ the inverse also halves the Nyquist bin, which the forward transform did not double, so a nonzero Nyquist component comes back at half its amplitude; the docstring of `FrequencySeries.ifft` describes this as existing behavior.
**[Run]**: the round-trip maximum error for random data is $1.4\times10^{-15}$ at $N=1001$ and $1.4\times10^{-2}$ at $N=1000$; a pure Nyquist tone of amplitude 1 returns with amplitude 0.5; the padded damped oscillation (4024-point transform) returns to its original length of 1024 samples with a maximum error of $9.6\times10^{-6}$ V, which is consistent with the halved Nyquist bin of that even-length transform (not isolated separately).
This page documents the behavior and does not change it.

(spectral-conventions-en-tools)=
## 6. Names and normalizations in each tool

### 6.1 Frequency-domain outputs

| Tool | GUI/API name | Mathematical quantity | Unit | Normalization and settings that matter |
| --- | --- | --- | --- | --- |
| NumPy 2.5 | `numpy.fft.fft`, `rfft` | raw DFT $X_k$ **[Doc]** | $U$ | default `norm="backward"`: forward unscaled, inverse $1/N$; no window, no one-sided doubling |
| SciPy 1.18 | `signal.periodogram`, `welch` | PSD (`scaling="density"`, default) or coherent-gain-normalized power spectrum (`scaling="spectrum"`) **[Doc]** | $U^2/\mathrm{Hz}$ (PSD) or $U^2$ (power spectrum) | one-sided for real data; `welch` default window Hann, `detrend="constant"`, `average="mean"` (`"median"` available), default overlap half a segment; `periodogram` default window rectangular |
| SciPy 1.18 | `signal.csd` | CSD (`scaling="density"`, default) or cross spectrum (`scaling="spectrum"`) **[Doc]** | $U_xU_y/\mathrm{Hz}$ (CSD) or $U_xU_y$ (cross spectrum) | same window, detrend and averaging conventions as `welch`; computes $\langle X^* Y\rangle$ **[Doc]** |
| SciPy 1.18 | `signal.stft` | complex STFT | $U$ (`scaling="spectrum"`, default) | divided by $\sum w$; `scaling="psd"` gives a density scaling **[Doc]** |
| GWpy 4.0.1 | `TimeSeries.fft()` | complex peak amplitude spectrum | $U$ | `rfft(x, n=nfft)/nfft`, every bin but DC doubled (the Nyquist bin too); no window **[Source]** |
| GWpy 4.0.1 | `psd()` | PSD | $U^2/\mathrm{Hz}$ | `welch`/`median` through SciPy; default method `median`, default window Hann, `fftlength=None` uses the whole series **[Source]** |
| GWpy 4.0.1 | `asd()` | $\sqrt{\mathrm{PSD}}$ | $U/\sqrt{\mathrm{Hz}}$ | same estimator as `psd` **[Source]** |
| GWexpy | `TimeSeries.fft()` (default `mode="gwpy"`) | as GWpy | $U$ | identical to GWpy **[Source]** |
| GWexpy | `TimeSeries.fft(mode="transient")` | complex amplitude spectrum with inverse | $U$ | $\mathrm{rfft}/N$, interior bins doubled, Nyquist not doubled, padding options; see Section 5 |
| GWexpy | `psd()`, `asd()`, `csd()`, `coherence()` | as GWpy | as GWpy | thin wrappers around GWpy that keep metadata **[Source]** |
| LIGO DiagGui/DTT | "Power Spectrum" | ASD in the source examined | amplitude per $\sqrt{\mathrm{Hz}}$ | see the detailed rows below |
| Virgo dataDisplay | "FFT" | "module of the Fourier transform (amplitude spectral density of the noise)" **[Doc]** | $U/\sqrt{\mathrm{Hz}}$ by default; $U/\mathrm{Hz}$ with the `1/Hz` option | Hanning window; average of FFT **modules**; see Section 8 |

**LIGO DiagGui/DTT** (source: `cds/software/dtt` commit `6d35e62a` and `cds/software/gds-sigp` commit `6c85f215`, both public; the LIGO DCC manual is behind a login and was not read) **[Source]**:

- The plot type internally named `kPTPowerSpectrum` is saved with the calibration kind `kCalDensityAmpPerRtHz`, an amplitude density per $\sqrt{\mathrm{Hz}}$.
- The window is normalized to unit mean square, $\tilde w=w/\sqrt{S_2/N}$.
  The transform is scaled by $\sqrt{\Delta t/N}$, so $\tilde X_k=\sqrt{\Delta t/N}\,\mathrm{DFT}(\tilde w x)_k$.
  The spectrum is $\sqrt2|\tilde X_k|$ for bins above DC and $|\tilde X_0|$ for DC, which is $\sqrt{S_k}$ of Section 2 (the one-sided ASD).
- Averaging is a root-mean-square over spectra (`AVG_LINEAR_SQUARE`) or its exponential variant, that is a power average followed by a square root; this is the same estimator family as Welch, not a magnitude average.
- The "bandwidth" stored in the result header is $\Delta f/\overline{\tilde w}^{\,2}$, which equals the ENBW because $\tilde w$ has unit mean square.
  This is derived from reading the code; it was not run.
- Cross spectra are computed by a routine returning $2X_A\overline{X_B}$ for the argument order passed (A, B) and the transfer function is formed from the cross spectrum divided by the square of the A-channel "Power Spectrum" trace.
  I did not trace the display-level sign of the phase, so the sign of DTT's transfer-function phase should be checked against a known delay before comparing it with the GWpy convention in Section 7.
- No spectrogram plot type was found in the source examined; DTT's results are the time series, power spectrum, cross spectrum ("cross-correlation" in the code), coherence and transfer function.

**Virgo dataDisplay** (manual VIR-0047C-21, 3 June 2022; the maintainers' local copy was read, and the document is hosted on the Virgo TDS and may require access) **[Doc]**:

- FFT: "the module of the Fourier Transform of the channel (amplitude spectral density of the noise in this channel)"; each data stretch is multiplied by a Hanning window; "Number of FFTs to average" is described as the number of **modules** of the FFT averaged; the `median` option computes a median FFT module; `1/Hz` shows "the FFT module in 1/Hz units instead of 1/sqrt(Hz) units"; `noDC` subtracts the mean of the last FFT.
- The manual does not give a formula for the scale factor, and the Frv source that performs the computation was not available.
  The amplitude-versus-power averaging is therefore stated as documented wording, and the bias of averaging magnitudes in Section 4.5 is a mathematical consequence **if** modules are averaged without correction, not a statement about the implementation **[Hypothesis]**.

### 6.2 Time-frequency outputs

| Tool | Name | Quantity | Unit | Normalization |
| --- | --- | --- | --- | --- |
| SciPy | `signal.spectrogram` | PSD per segment (`mode="psd"`, `scaling="density"`) | $U^2/\mathrm{Hz}$ | default window is Tukey (0.25), unlike `welch` **[Doc]** |
| SciPy | `signal.stft` | complex coefficients per segment | $U$ | $1/\sum w$ ("spectrum") |
| GWpy | `spectrogram(stride, fftlength=...)` | average PSD per stride | $U^2/\mathrm{Hz}$ | `psd` averaging within each stride **[Source]** |
| GWpy | `spectrogram2(fftlength, ...)` | non-averaged PSD per segment | $U^2/\mathrm{Hz}$ (`scaling="density"`) or $U^2$ ("spectrum") | **[Source]** |
| GWpy | `fftgram(fftlength, ...)` | complex STFT from `scipy.signal.spectrogram(mode="complex")` | see below | SciPy's default density scaling, no one-sided doubling **[Source]** |
| GWexpy | the same methods | as GWpy | as GWpy | wrappers keep metadata |
| Virgo dataDisplay | "FFTTIME" | "module of the Fourier Transform" versus UTC time **[Doc]** | $U/\sqrt{\mathrm{Hz}}$ label always, even with the `1/Hz` option | "Time resolution" sets how many FFTs are averaged per time bin; Hanning window and `median`, `decay` options |
| LIGO DTT | none found | | | |

For GWpy `fftgram` in 4.0.1 **[Run]**: under the same window, segment length, detrending and density normalization, the squared magnitude satisfies $|\mathrm{STFT}_k|^2 = S_k / 2$ for **interior frequency bins**, and $|\mathrm{STFT}_k|^2 = S_k$ at **DC and the even-length Nyquist bin** (confirmed at 1.0, 0.5 and 1.0 respectively).
Thus the values are in $U/\sqrt{\mathrm{Hz}}$ while the `Spectrogram` unit label is $U$.
Do not read `fftgram` values as peak amplitudes in $U$.

### 6.3 Practical consequences

The same label and unit can hide different numbers, because the window, the averaging estimator, the one-sided convention and the detrending differ.
For example, a quantity in $U/\sqrt{\mathrm{Hz}}$ computed with a magnitude average is lower than the Welch ASD by 0.886 for Gaussian noise ({ref}`spectral-conventions-en-averaging`); a Hann spectrum divided by $\sqrt{\Delta f}$ instead of $\sqrt{\mathrm{ENBW}}$ is wrong by 1.2247.
Compare two spectra only after matching the estimator, the window, the averaging and the unit.

(spectral-conventions-en-related)=
## 7. Related spectral quantities

Short definitions in the one-sided density convention of SciPy, GWpy and GWexpy.
For algorithms and API usage see the [Time Series API](../reference/api/timeseries), [Frequency Series API](../reference/api/frequencyseries) and [Validated Algorithms](validated_algorithms.md).

**Cross spectral density (CSD) and cross spectrum.**
SciPy states that $P_{xy}$ is computed with "the conjugate FFT of $X$ multiplied by the FFT of $Y$" **[Doc]**:

$$
S_{xy}(f_k) = \frac{m_k\,\Delta t}{S_2}\left\langle X_k^*\,Y_k\right\rangle
\quad[U_xU_y/\mathrm{Hz}],
$$

where $m_k$ is as defined in Section 2 ($m_k=1$ at DC and even-length Nyquist, $m_k=2$ at interior bins), and GWpy's `csd` follows the same order, with the first series conjugated.
Swapping the arguments conjugates the result ($S_{yx}=S_{xy}^*$), flipping the sign of the phase.
The CSD of a series with itself is its PSD.
**[Run]**: for white noise $x$ and $y=0.5\,x(t-8\Delta t)$ (circular delay of 8 samples at 1024 Hz), at 100 Hz the phase of `x.csd(y)` is $+1.3744$ rad, that of `y.csd(x)` is $-1.3744$ rad, and the expected $\arg e^{-2\pi i f\tau_d}$ is $1.3745$ rad (the value $-4.909$ wrapped by $2\pi$).
The "cross spectrum" (`scaling="spectrum"`) has the window-dependent factor of Section 2.1 instead of the density.

**Magnitude-squared coherence.**

$$
\gamma^2_{xy}(f)=\frac{|S_{xy}(f)|^2}{S_{xx}(f)\,S_{yy}(f)}\in[0,1] ,
$$

dimensionless; the density normalization cancels.
It requires averaging over several segments: a single segment gives exactly 1.

**Transfer function.**
With $x$ the input (reference, denominator) and $y$ the output (numerator), the estimator used by GWpy is
$H_{xy}(f)=S_{xy}(f)/S_{xx}(f)=\langle X^*Y\rangle/\langle|X|^2\rangle$, which tends to $Y/X$ for a linear system without noise **[Source]**.
**[Run]**: for the same pair, `x.transfer_function(y)` has magnitude 0.5006 and phase $+1.3744$ rad at 100 Hz, that is $y/x$ with $x$ as input; the delay appears as $-2\pi f\tau_d$ wrapped into $(-\pi,\pi]$.
The first series (`self`) is the input and the series passed as `other` is the output.
The unit is $U_y/U_x$, and a delay of the output relative to the input gives a negative phase $-2\pi f\tau_d$.
GWexpy's steady mode is the same estimator; its `mode="transient"` is the single-shot ratio $\mathrm{FFT}_B/\mathrm{FFT}_A$ of two transient FFTs, whose normalization cancels **[Source]**.

**Short-time Fourier transform (STFT) and spectrogram.**
The STFT is the sequence of windowed DFTs of overlapping segments, complex-valued and phase-preserving.
A spectrogram is usually the squared magnitude of the STFT, scaled as a PSD per segment, or an average of PSDs per stride.
Time and frequency resolution trade off: the bin spacing is $1/T_{\mathrm{seg}}$.

**BRMS.**
The band-limited RMS of Section 3.3, computed per time interval from the integrated PSD.

(spectral-conventions-en-numerics)=
## 8. Reproducible numerical examples

Every number and figure on this page comes from one script, {download}`spectral_conventions_examples.py <../_static/downloads/spectral_conventions_examples.py>`.
Run it in a working folder where GWexpy is installed:

```bash
python spectral_conventions_examples.py --figures out
```

Fixed inputs: sampling frequency 1024 Hz; sinusoid $A=2$ V at 100 Hz (an exact bin for all record lengths used); white noise from `numpy.random.default_rng(953)` with $\sigma=1$ V; damped oscillation $A=1$ V, $f_0=50$ Hz, $\tau=0.1$ s for $t\ge0$.
APIs: `TimeSeries.fft` in both modes, `TimeSeries.asd`, `scipy.signal.welch` and `numpy.fft.rfft`.
The test `tests/docs/test_spectral_conventions_examples.py` fails if the numbers quoted here change.
Software versions of the committed figures: NumPy 2.5.5, SciPy 1.18.1, GWpy 4.0.1, Matplotlib 3.11.2.

### 8.1 Sinusoid

```{figure} ../_static/images/spectral_conventions_sine.png
:alt: Peak amplitude spectrum and ASD of a 100 Hz, 2 V sinusoid for 2 s and 8 s records.
:width: 100%

Figure 1. Left: peak amplitude spectrum in V of a 2 V, 100 Hz sinusoid for $T=2$ s and 8 s (rectangular window, $C_k=2X_k/S_1$); both peak at 2 V. Right: ASD in V/√Hz of the same records; the peak is $A\sqrt{T/2}$. Computed by the script.
```

| $T$ | $\Delta f$ | peak amplitude, `TimeSeries.fft()` | ASD peak (rectangular) | $A\sqrt{T/2}$ | ASD peak (Hann) |
| --- | --- | --- | --- | --- | --- |
| 2 s | 0.5 Hz | 2.000 V | 2.000 V/√Hz | 2.000 | 1.633 V/√Hz |
| 8 s | 0.125 Hz | 2.000 V | 4.000 V/√Hz | 4.000 | 3.266 V/√Hz |

The Hann ASD peak is $A/\sqrt{2\,\mathrm{ENBW}}$ with $\mathrm{ENBW}=1.5\Delta f$; the Hann peak amplitude with $S_1$ correction is 2.000 V, and 1.000 V without it (the coherent gain 0.5).

### 8.2 White noise

```{figure} ../_static/images/spectral_conventions_noise.png
:alt: Peak amplitude spectrum and ASD of seeded white noise for 2 s, 8 s and 32 s records.
:width: 100%

Figure 2. Left: peak amplitude spectrum in V of seeded white noise ($\sigma=1$ V) for three record lengths; the level falls as $1/\sqrt{T}$. Right: ASD in V/√Hz; the level is independent of $T$ and tends to $\sqrt{2\sigma^2/f_s}=0.04419$ V/√Hz (dashed). Computed by the script.
```

| $T$ | sample std | RMS over bins of the peak amplitude spectrum | $2\sigma/\sqrt{N}$ | RMS over bins of the ASD | $\sqrt{2\sigma^2/f_s}$ | ASD$\times\sqrt{\Delta f}$ |
| --- | --- | --- | --- | --- | --- | --- |
| 2 s | 1.019 | 0.04503 V | 0.04419 V | 0.04503 V/√Hz | 0.04419 | 0.03184 V |
| 8 s | 1.013 | 0.02239 V | 0.02210 V | 0.04478 V/√Hz | 0.04419 | 0.01583 V |
| 32 s | 1.001 | 0.01106 V | 0.01105 V | 0.04426 V/√Hz | 0.04419 | 0.007824 V |

The ASD level is stable, and the deviations from $0.04419$ reflect the sample standard deviation of a finite record.
The bin RMS amplitude, ASD$\times\sqrt{\Delta f}$, falls as $1/\sqrt{T}$.

### 8.3 Transient: zero padding versus a longer signal

```{figure} ../_static/images/spectral_conventions_transient.png
:alt: Damped oscillation and the transient-mode FFT for zero padding to 1 s, 4 s and 16 s.
:width: 100%

Figure 3. Left: damped oscillation ($A=1$ V, $f_0=50$ Hz, $\tau=0.1$ s) in a 1 s record. Center: $|c_k|$ in V from `TimeSeries.fft(mode="transient", pad_right=...)` for transform lengths 1, 4 and 16 s; the peak falls as $1/T$. Right: $(T/2)|c_k|$ in V/Hz; the three curves coincide. Computed by the script.
```

The numbers for Figure 3 are in the table of Section 5.5.
Zero padding changes $|c_k|$ and the bin spacing but not $(T/2)|c_k|$; lengthening the signal (larger $\tau$) increases $|c_k|$.

### 8.4 Bin spacing and ENBW

```{figure} ../_static/images/spectral_conventions_enbw.png
:alt: Ratio of the SciPy power-spectrum amplitude to the ASD in units of the square root of the bin spacing, and recovery of a line's RMS from the ASD with the bin spacing and with the ENBW.
:width: 100%

Figure 4. Left: $\sqrt{P_k/S_k}$ (square root of SciPy's `spectrum` over `density` scaling), in units of $\sqrt{\Delta f}$, for white noise (dots) compared with $1$ and $\sqrt{\mathrm{ENBW}/\Delta f}$. Right: RMS of a 2 V line recovered from the ASD peak by multiplying with $\sqrt{\Delta f}$ (blue) or $\sqrt{\mathrm{ENBW}}$ (orange); the dashed line is the true $A/\sqrt2$. Computed by the script (4 s segments, 50 % overlap, 256 s of data).
```

| Window | $\mathrm{ENBW}/\Delta f$ | measured $\sqrt{P/S}/\sqrt{\Delta f}$ (noise) | line: ASD$\times\sqrt{\mathrm{ENBW}}$ | line: ASD$\times\sqrt{\Delta f}$ | $\sum P_k$ over the line vs $\sum S_k\Delta f$ |
| --- | --- | --- | --- | --- | --- |
| Rectangular | 1 | 1.0000 | 1.4142 V | 1.4142 V | 2.000 and 2.000 V² |
| Hann | 1.5 | 1.2247 | 1.4142 V | 1.1547 V | 3.000 and 2.000 V² |
| Flat top | 3.770 | 1.9417 | 1.4142 V | 0.7283 V | 7.540 and 2.000 V² |

The true power of the line is $A^2/2=2\,\mathrm{V^2}$.
Only the PSD integral recovers it for every window; the sum of `spectrum`-scaled bins overcounts by $\mathrm{ENBW}/\Delta f$.

### 8.5 What changes and what is preserved

| Operation | Sinusoid | White noise | Finite transient |
| --- | --- | --- | --- |
| Longer record $T$ (more data) | peak amplitude preserved; ASD peak $\propto\sqrt{T}$; line width $\propto 1/T$ | peak-amplitude level $\propto 1/\sqrt{T}$; ASD preserved | not applicable: the record already contains the whole signal |
| Window (Hann instead of rectangular) | peak amplitude preserved after $/\mathrm{CG}$ (uncorrected: $\times0.5$); ASD peak scaled by $1/\sqrt{1.5}$ | ASD level and bin RMS ($\mathrm{ASD}\sqrt{\Delta f}$) preserved; coherent-gain-normalized RMS amplitude ($\mathrm{ASD}\sqrt{\mathrm{ENBW}}$) scaled by $\sqrt{1.5}$ | the rectangular transient mode has no window; a pre-applied window changes the amplitude |
| Zero padding $L\to N$ | with $S_1$ normalization: peak amplitude and ASD preserved, finer grid; with $1/N$: amplitude $\times L/N$ | ASD level preserved | $\lvert c_k\rvert\propto1/T$; $(T/m_k)c_k$ (at fixed $f$ and time origin) and the energy preserved |
| Physically longer signal | not applicable | not applicable | $\lvert c_k\rvert$ grows; $\tilde x$ grows |

(spectral-conventions-en-datadisplay)=
## 9. Case study: Virgo dataDisplay (PR #952)

The `root.datadisplay` reader added in [PR #952](https://github.com/tatsuki-washimi/gwexpy/pull/952) is an example of the gap between a tool's label and the physical quantity.
The details of the reader are in the [I/O capabilities reference](../reference/io_capabilities.md); this section records what was documented, what was observed and what remains open.
No Virgo source code or sample data is part of this repository.

**What the official documentation says [Doc].**
The dataDisplay manual VIR-0047C-21 describes FFT as the module of the Fourier transform, that is the amplitude spectral density in $U/\sqrt{\mathrm{Hz}}$, with a Hanning window and an option `1/Hz` that shows the module in $1/\mathrm{Hz}$ units instead.
It describes FFTTIME as the same module versus UTC time, with the same `1/Hz` option and "Time resolution" bins that average several FFTs.
The manual gives no normalization formula for the `1/Hz` option.

**What the ROOT 6 sample showed [Run on private data, PR #952].**
For a `Pa/sqrt(Hz)` sample, FFTTIME columns recomputed from the TIME plot of the same file (Hann window, two averaged segments) matched the stored values with a median ratio of 1.01 to 1.04 and a log-spectrum correlation of 0.99; FFT and FFTTIME agreed within about 1 % at different resolutions.
The TIME and FFTTIME intervals only **partly overlap**, so this is not a comparison over an identical interval.

**What the ROOT 5 MAG sample showed [Run on private data, PR #952].**
The sample's FFT was labelled `nT/Hz`.
Compared with the ASD recomputed from the TIME plot at the same resolution ($\Delta f=1/64$ Hz), the stored values were smaller by a factor of 0.123 to 0.128 on the 50 Hz and 100 Hz lines, against $\sqrt{\Delta f}=0.125$.
They are therefore consistent with ASD$\times\sqrt{\Delta f}$, the RMS amplitude per frequency bin, and not with $U/\sqrt{\mathrm{Hz}}$ (so the label is not a simple typo) or a PSD.
By definition, the bin RMS is $\mathrm{ASD}\times\sqrt{\Delta f}$ regardless of the window, whereas the coherent-gain-normalized RMS amplitude is $\mathrm{ASD}\times\sqrt{\mathrm{ENBW}}$ ({ref}`spectral-conventions-en-quantities`), which coincides with $\mathrm{ASD}\times\sqrt{\Delta f}$ only for an unpadded rectangular window.
Because the dataDisplay/Frv `1/Hz` normalization formula could not be checked in source, whether the `nT/Hz` output is bin RMS ($\mathrm{ASD}\times\sqrt{\Delta f}$), a rectangular-window amplitude, or something else remains unconfirmed; this is why the interpretation is a hypothesis.

**Status of that interpretation [Hypothesis].**
The reading rests on **one sample** and is not confirmed by the dataDisplay or Frv source, which could not be obtained.
It is not a verified rule for every `nT/Hz` or `<unit>/Hz` plot.

**How GWexpy handles it.**
By default the reader refuses spectra labelled `<unit>/Hz`.
`allow_unverified_normalization=True` keeps the stored values and label with a warning.
`assume_bin_rms_amplitude=True` is the explicit, mutually exclusive alternative: it divides the values by $\sqrt{\Delta f}$ and labels the result in $U/\sqrt{\mathrm{Hz}}$, and records the original label, the assumption and the factor in the provenance.
It applies to FFT plots only and applies no other correction (window, one-sided factor, averaging).

**FFTTIME.**
dataDisplay writes `<unit>/sqrt(Hz)` on FFTTIME values whatever the `1/Hz` (`hertz`) option was, and the file does not record that option.
Every FFTTIME read warns that the normalization is unverified and returns the stored values unchanged.

**Unresolved: MAG FFTTIME.**
For the ROOT 5 sample the FFTTIME columns that overlap the TIME interval (partially, 48.1 s of 80 s for column 43 and 15.9 s of 80 s for column 44) do not match an ASD recomputed from the overlapping data by one factor: the median ratio is about 0.36 at 1–10 Hz, 1.17 at 10–45 Hz and 0.44 at 55–120 Hz.
The 50 Hz line, steady across the TIME window, is about 450 times lower in the stored column, and the last column is an exact copy of the previous one.
The cause is unresolved and is outside the scope of this page; the values are returned as stored.

(spectral-conventions-en-references)=
## 10. References and verification status

| Source | What was checked | Status |
| --- | --- | --- |
| NumPy 2.5.5 `numpy.fft.fft` docstring (installed version) | DFT definition and `norm` options | read in the installed version |
| SciPy `signal.welch`, `csd`, `periodogram`, `spectrogram`, `stft` documentation and docstrings (SciPy 1.18.1) | defaults; `spectrum` versus `density` ratio; conjugation order of `csd` | read in the installed version |
| GWpy 4.0.1 source: `gwpy/timeseries/timeseries.py`, `gwpy/signal/spectral/_scipy.py` | `fft`, `psd`, `asd`, `csd`, `transfer_function`, `fftgram`, `spectrogram2`, defaults | read in the installed version |
| GWexpy source and tests at `origin/main` (commit `710598740`): `gwexpy/timeseries/_spectral_fourier.py`, `gwexpy/frequencyseries/frequencyseries.py`, `gwexpy/timeseries/_signal.py`, `tests/timeseries/test_fft.py` | transient FFT, inverse, transfer function | read and run |
| LIGO DTT, <https://git.ligo.org/cds/software/dtt> (commit `6d35e62a`), `src/dtt/diag/ffttools.cc`, `src/dtt/gui/dttgui/TLGSave.cc`, `src/dtt/gui/diagplot.cc` | spectrum accumulation, averaging type, units, transfer function | read, not run |
| LIGO gds-sigp, <https://git.ligo.org/cds/software/gds-sigp> (commit `6c85f215`), `src/SignalProcessing/algo/fftmodule.c`, `window.c`, `avgmodule.c` | transform scaling, window normalization, cross power | read, not run |
| LIGO DCC DTT manual | not obtained (login required) | **not read** |
| Virgo dataDisplay Users Manual VIR-0047C-21, 3 June 2022, <https://tds.ego-gw.it/ql/?c=16295> | FFT/FFTTIME descriptions, options | read (maintainers' local copy) |
| Virgo dataDisplay and Frv source | normalization of the `1/Hz` option, averaging implementation | **not obtained** |
| [PR #952](https://github.com/tatsuki-washimi/gwexpy/pull/952) | dataDisplay reader and its sample checks | read; sample data not redistributed |
| Oppenheim and Schafer, *Discrete-Time Signal Processing*, 3rd ed., 2010, Ch. 8 | DFT, Parseval, windows | general reference |
| Harris, F. J., "On the use of windows for harmonic analysis with the discrete Fourier transform," Proc. IEEE 66, 51 (1978) | coherent gain, ENBW | general reference |
| Welch, P. D., IEEE Trans. Audio Electroacoust. 15, 70 (1967) | averaged modified periodograms | general reference |

Related pages: [Validated Algorithms](validated_algorithms.md), [Prerequisites and Conventions](prerequisites_and_conventions.md), [Signal Extraction tutorial](../how-to/case-studies/case_signal_extraction), [File I/O capabilities](../reference/io_capabilities.md) and the [API Reference](../reference/index.md).
