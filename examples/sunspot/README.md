# Worked example: the seasons of the solar cycle

seasonprism, unchanged, applied to 270 years of sunspot records. Nobody tells it that the
Sun has an 11-year cycle, or where each cycle starts.

## What it finds

**The period comes from the data.** An FFT of the monthly sunspot number since 1749 gives
133.4 months (11.1 years).

**The cycles are not all the same length.** Smoothed minima, found automatically, give
cycles from **9.0 to 13.6 years** long (mean 11.0). 23 of the 25 minima fall in exactly the
month of the official [SILSO](https://www.sidc.be/SILSO/cyclesminmax) minima. Because the
cycles vary, each one is cut at its own minima instead of every 11 years. A fixed cut drifts:
it puts the 1996 minimum 21 months off.

**Four phases, found from eight solar variables.** Each cycle is spread over the same 365
slots, and `climatology` + `discover` run exactly as they do for a calendar year:

| years after minimum | sunspots | geomagnetic ap | solar wind (km/s) | reading |
|---|---|---|---|---|
| 10.5 – 1.9 (wraps round) | 28 | 8.7 | 404 | quiet minimum |
| 1.9 – 5.6 | 147 | 12.1 | 426 | rise and maximum |
| 5.6 – 7.0 | 111 | **16.2** | **469** | early decline, geomagnetic peak |
| 7.0 – 10.5 | 39 | 12.2 | 456 | late decline |

Geomagnetic activity peaking *after* the sunspot maximum is known solar physics. Here it was
recovered without being given.

The package's tests also plant seasons inside synthetic cycles of known, irregular length and
check that they are found again. On this record they check the same period and minima
(`tests/test_cycles.py`).

## Run it

```bash
pip install "seasonprism[plots]"
python seasons_sunspot.py      # writes results/: fft, minima, seasons, phase profile, figures
```

`data/daily.csv` and `data/monthly.csv` are included. To rebuild them from the raw downloads,
put the source files in `data/raw/` and run `python build_data.py`.

## Data and credits

- **Sunspot number:** WDC-SILSO, Royal Observatory of Belgium, Brussels.
  Total sunspot number v2.0, daily and monthly (`SN_d_tot_V2.0.csv`, `SN_m_tot_V2.0.csv`) from
  https://www.sidc.be/SILSO/datafiles. Cycle minima (`data/silso_minima.csv`) are from
  https://www.sidc.be/SILSO/cyclesminmax. SILSO data are released under
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). They are not covered by
  this repository's MIT licence.
- **Solar wind, magnetic field, geomagnetic indices and F10.7:** NASA/GSFC Space Physics Data
  Facility, OMNIWeb (OMNI2 hourly, `omni2_all_years.dat` and `omni2_format.txt`) from
  https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/
