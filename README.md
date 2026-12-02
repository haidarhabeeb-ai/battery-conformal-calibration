# Cell-level calibration of conformal prediction intervals for battery capacity-fade forecasting

Code and result files for the manuscript *"Cell-Level Calibration of Conformal Prediction Intervals for Data-Driven Battery Capacity-Fade Forecasting: Evidence from Two Open Lithium-Ion Datasets"* (Haidar Abdulwahhab Habib).

The study forecasts the state of health (SOH) of lithium-ion cells on two open datasets (CALCE CS2_35–38 and NASA B0005/6/7/18) and compares ways of calibrating 90% conformal prediction intervals on a held-out cell: pooled split calibration, cell-grouped CV+, a worst-cell quantile, and cell-grouped CV+ with adaptive conformal inference driven by delayed feedback from the forecasted cell's own outcomes.

## What is and is not in this repository
- Included: all scripts, the result files that the manuscript's numbers come from (`results/`), and the figures (`figures/`).
- Not included: the raw data. Download them from the original sources below. CALCE asks users to cite the CALCE database and its articles; NASA asks for the citation below.
- Python 3.10+ (developed with 3.13, scikit-learn 1.9, pandas 3.0, numpy 2.5, scipy 1.18, matplotlib 3.11). Seeds are fixed.

```
pip install -r requirements.txt
```

## Reproduce
**CALCE** (https://web.calce.umd.edu/batteries/data/)
1. `python download_calce.py`, then unzip each archive into `data/CS2_35/CS2_35/*.xlsx` (same for 36, 37, 38).
2. `python load.py data raw`
3. `python cycles.py`
4. `python clean.py 0.95 cycles_clean.csv`
5. `python analysis.py cycles_clean.csv res`
6. `python conformal_new.py cycles_clean.csv res`

**NASA** (https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/, item 5, battery data set)
1. Unzip the archive that holds `B0005.mat`, `B0006.mat`, `B0007.mat`, `B0018.mat`.
2. `python load_nasa.py <folder with the .mat files>`
3. `python clean_nasa.py nasa_cycles_raw.csv nasa_clean.csv`
4. `DS=nasa python analysis.py nasa_clean.csv res_nasa`
5. `DS=nasa python conformal_new.py nasa_clean.csv res_nasa`

**Figures:** `mkdir fig; python figs.py; python figs_nasa.py; python figs_conf.py` (saved at 300 dpi)

Figure files and their numbers in the manuscript:

| File in `figures/` | Script output | Manuscript |
|---|---|---|
| `fig1.png` | `fig/fig1.png` (`figs.py`) | Figure 1 |
| `fig2.png` | `fig/fig2.png` (`figs.py`) | not used in the final manuscript (same numbers as Table 3) |
| `fig3.png` | `fig/fig3.png` (`figs.py`) | Figure 2 |
| `fig4.png` | `fig/fig4.png` (`figs.py`) | Figure 3 |
| `fig5.png` | `fig/fig5.png` (`figs.py`) | Figure 4 |
| `fig6.png` | `fig/fig6.png` (`figs_nasa.py`) | Figure 5 |
| `fig7.png` | `fig/fig7_conformal_fix.png` (`figs_conf.py`) | Figure 6 |

The NASA pipeline from `nasa_clean.csv` was re-run in a clean directory on 24 November 2026 and reproduced `results/nasa/summary.json` and `results/nasa/conformal_new.json` exactly. The CALCE pipeline uses the same code but was not re-run in a clean directory.

## Files
| File | Purpose |
|---|---|
| `load.py`, `cycles.py`, `clean.py` | CALCE spreadsheets to per-discharge capacity and state of health |
| `load_nasa.py`, `clean_nasa.py` | NASA `.mat` files to per-discharge capacity and state of health |
| `analysis.py` | forecasting, validation schemes, pooled and regime-wise conformal calibration, RUL |
| `conformal_new.py` | cell-grouped CV+, worst-cell quantile, delayed-feedback ACI, normalised scores |
| `figs*.py` | figures |
| `results/` | `summary.json`, `info.json`, `conformal_new.json`, `conformal_new_rows.csv` for each dataset |

## Limitations (see the manuscript)
Eight cells in two datasets; four folds per dataset, so per-cell coverage is noisy; the delayed-feedback correction uses the held-out cell's own measured capacity; its step size was examined on the same cells; with ridge regression one NASA cell stayed far below nominal coverage.

## Data citations
- CALCE Battery Research Group, University of Maryland: https://web.calce.umd.edu/batteries/data/ and the CALCE articles listed there.
- Saha B, Goebel K (2007). "Battery Data Set", NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.

## Use of AI tools
The scripts were written with the assistance of Claude (Anthropic) under the author's direction. See the declaration in the manuscript.

## License
MIT (see `LICENSE`). The data are not covered by this license.
