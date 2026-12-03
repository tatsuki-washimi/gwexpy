# GW150914 L1 strain fixture

These are LIGO Livingston (L1) strain samples for GW150914, from the LIGO
Scientific Collaboration and the Virgo Collaboration. The Gravitational Wave
Open Science Center (GWOSC) provides them; see its
[GW150914 event page](https://gwosc.org/events/GW150914/). The file covers GPS seconds
`[1126259460, 1126259464)` at 4096 Hz and contains 16,384 float64 samples.

GWpy 4.0.2 retrieved the four-second cut with
`TimeSeries.get("L1", 1126259460, 1126259464, sample_rate=4096)`.
The cut was then saved as a NumPy `.npy` array without changing the samples.
Which GWOSC data release GWpy read was not recorded.

The data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [GWOSC acknowledgement page](https://gwosc.org/acknowledgement/)
for attribution and acknowledgements.

SHA-256 of the sample bytes (`value.tobytes()` in little-endian float64 order)
is `7c8bd8aa5a284f9b39c7a095dfb4dd35d492ccaeaa2535b9700f3898997c0c13`.
