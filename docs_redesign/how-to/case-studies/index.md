# Case studies

Goal-oriented workflows that combine several GWexpy features into a complete,
real-world analysis you can adapt to your own data. For feature-by-feature
lessons, start with the [tutorials](../../tutorials/index.md) and the
[technique recipes](../index.md).

Each case shows its audience, additional dependencies, synthetic-data recipe,
execution duration measured during the documentation build, and the package
version used. A successful execution verifies that the code ran; it does not
replace a physics review or validate the method for your experiment. Optional
integration sections may be skipped when their dependency is unavailable.

## Featured

::::{grid} 1 2 2 3
:gutter: 4

:::{grid-item-card} Noise budget
:img-top: ../../_static/images/case_noise_budget_thumb.png
:link: case_noise_budget
:link-type: doc

Decompose a target spectrum into its measured contributions with a
BrUCo-style budget.
:::

:::{grid-item-card} Transfer function
:img-top: ../../_static/images/case_transfer_function_thumb.png
:link: case_transfer_function
:link-type: doc

Estimate and plot a multi-channel transfer function from coherent excitations.
:::

:::{grid-item-card} Active damping
:img-top: ../../_static/images/case_active_damping_thumb.png
:link: case_active_damping
:link-type: doc

Design and validate a MIMO active-damping loop for a 6-DOF isolation system.
:::
::::

## I. Calibration, response, and control

- {doc}`Active damping: MIMO control for a 6-DOF isolation system <case_active_damping>`
- {doc}`Transfer function measurement: estimation, coherence, and fitting <case_transfer_function>`
- {doc}`Input and output noise in transfer-function estimates: H1, H2, and coherence <case_transfer_input_output_noise>`
- {doc}`Segment averaging and magnitude-squared coherence <case_coherence_segment_averaging>`
- {doc}`Sampling-clock drift and coherence <case_sampling_clock_drift>`
- {doc}`CSD phase delay from a periodic multitone <case_csd_phase_delay>`
- {doc}`Calibration pipeline: counts-to-strain conversion <case_calibration_pipeline>`
- {doc}`DTT XML workflow: loading and reusing measured response data <case_dttxml_calibration>`
- {doc}`Geophone velocity recovery: dividing out a known second-order response in a finite band <case_geophone_velocity_calibration>`

## II. Interoperability, I/O, and reproducibility

- {doc}`Finesse 3 interoperability: simulation vs. measurement <case_finesse_optics>`
- {doc}`ObsPy interoperability: ingesting and analyzing seismic data <case_seismic_obspy>`
- {doc}`GBD format I/O: round-tripping detector data products <case_gbd_format>`
- {doc}`HDF5 provenance: reproducible metadata management <case_hdf5_provenance>`
- {doc}`PyCBC interoperability: from gwexpy preprocessing to search <case_pycbc_search>`

## III. Statistical and ML workflows

- {doc}`Sampling-window alias comparison: uniform and time-dithered schedules <case_sampling_window_alias>`
- {doc}`Bootstrap PSD and GLS fitting <case_bootstrap_gls_fitting>`
- {doc}`ML preprocessing pipeline: feature engineering and comparison <case_ml_preprocessing>`
- {doc}`Event-synchronized analysis: SegmentTable-driven window selection <case_segment_analysis>`
- {doc}`Physical validity checking: units, floors, and sanity tests <case_physics_validation>`
- {doc}`Surface roughness scan: synthetic line-profile metrics <case_surface_roughness>`
- {doc}`ARIMA-based burst detection <case_arima_burst_search>`
- {doc}`Signal extraction: weak signal recovery from colored noise <case_signal_extraction>`

## IV. Noise hunting and detector diagnostics

- {doc}`FFT tone scalloping: amplitude loss between FFT bins <case_fft_tone_scalloping>`
- {doc}`One-sided PSD endpoint weights: even Nyquist and odd highest interior bin <case_psd_onesided_endpoints>`

  Compare the DC and final positive-frequency bin weights for exact even- and odd-length records.
- {doc}`FFT Grid Spacing and Observation Duration <case_fft_zero_padding_observation_span>`
- {doc}`Noise budgeting: identifying dominant noise couplings <case_noise_budget>`
- {doc}`Lock-in detection: recovering weak AM/PM structure <case_lockin_detection>`
- {doc}`Causal vs. forward-backward filtering: magnitude and phase <case_causal_vs_forward_backward_filter>`
- {doc}`Wiener filtering: coherent noise subtraction <case_wiener_filter>`
- {doc}`Witness signal leakage: injection bias from noise subtraction <case_witness_signal_leakage>`
- {doc}`Resampling alias control: protect an in-band line from out-of-band tones <case_resampling_alias_control>`
- {doc}`Coupling analysis: estimating transfer paths between channels <case_coupling_analysis>`
- {doc}`Power sag and a coupled witness: 50 Hz ASD ratios <case_power_sag_witness>`
- {doc}`Bruco and ICA noise reduction: witness selection to subtraction <case_bruco_ica_denoising>`
- {doc}`Bruco advanced: bilinear coupling and AM/FM failure modes <case_bruco_advanced>`
- {doc}`Violin mode analysis: fitting and tracking resonance families <case_violin_mode>`
- {doc}`Schumann resonance analysis <case_schumann_resonance>`
- {doc}`Glitch analysis: Q-transform and Omega-scan <case_glitch_analysis>`
- {doc}`Environmental spectral statistics: PSD percentiles by wind condition <case_environmental_spectral_statistics>`
- {doc}`Welch mean and median: one transient among nine segments <case_welch_mean_median_transient>`
- {doc}`Welch detrending: offset, drift, and a centered tone <case_welch_detrend_projection>`
- {doc}`RT60 from a synthetic impulse response: backward squared-pressure integration <case_acoustic_rt60>`
- {doc}`Infrasound arrival window: is the pulse where propagation predicts it? <case_infrasound_arrival_window>`
- {doc}`Infrasound array direction: fitting apparent slowness from relative delays <case_infrasound_array_direction>`
- {doc}`Pump shaft orders: aligning spectral lines by shaft speed <case_pump_shaft_orders>`
- {doc}`Gamma count-rate difference: exposure- and bin-width-normalized subtraction <case_gamma_count_rate_difference>`
- {doc}`Wave height and microseism bands with observing state <case_wave_microseism_status>`
- {doc}`Weather station comparison on irregular grids <case_weather_station_irregular>`
- {doc}`Notch detuning tradeoff: width versus witness retention <case_notch_detuning_tradeoff>`
- {doc}`Finite line-mass gravity: signed cancellation and the infinite-line limit <case_finite_line_mass_gravity>`
- {doc}`Triaxial ground motion: per-axis PSD changes under rotation, trace invariance <case_triaxial_ground_motion>`
- {doc}`Window leakage: a weak on-bin tone beside a strong off-bin tone <case_window_leakage_weak_tone>`

:::{note}
Thumbnails are shown for the featured case studies above; the remaining
galleries are listed as links until executed-notebook thumbnails are generated
in CI.
:::

```{toctree}
:hidden:

case_active_damping
case_transfer_function
case_transfer_input_output_noise
case_coherence_segment_averaging
case_sampling_clock_drift
case_csd_phase_delay
case_sampling_window_alias
case_calibration_pipeline
case_dttxml_calibration
case_finesse_optics
case_seismic_obspy
case_gbd_format
case_hdf5_provenance
case_pycbc_search
case_bootstrap_gls_fitting
case_ml_preprocessing
case_segment_analysis
case_physics_validation
case_arima_burst_search
case_signal_extraction
case_surface_roughness
case_noise_budget
case_lockin_detection
case_causal_vs_forward_backward_filter
case_wiener_filter
case_witness_signal_leakage
case_coupling_analysis
case_power_sag_witness
case_bruco_ica_denoising
case_bruco_advanced
case_violin_mode
case_schumann_resonance
case_glitch_analysis
case_environmental_spectral_statistics
case_welch_mean_median_transient
case_welch_detrend_projection
case_acoustic_rt60
case_infrasound_arrival_window
case_infrasound_array_direction
case_pump_shaft_orders
case_gamma_count_rate_difference
case_wave_microseism_status
case_weather_station_irregular
case_notch_detuning_tradeoff
case_finite_line_mass_gravity
case_triaxial_ground_motion
case_geophone_velocity_calibration
case_resampling_alias_control
case_fft_tone_scalloping
case_psd_onesided_endpoints
case_fft_zero_padding_observation_span
case_window_leakage_weak_tone
```
