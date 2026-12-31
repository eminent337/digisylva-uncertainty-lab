# digisylva-uncertainty-lab

Calibrated predictive uncertainty, point-density sensitivity, temporal-lag error propagation, and geolocation-misalignment stress-testing benchmark for airborne LiDAR (ALS) forest aboveground biomass (AGB) estimation on the open **DigiSylva** dataset (**Wei, Hayes et al., 2026**, Harvard Dataverse [`doi:10.7910/DVN/A3EUOQ`](https://doi.org/10.7910/DVN/A3EUOQ)).

All metrics below are computed directly on real **DigiSylva** observations (**308 fixed-radius 250 m² plots**, **6,137 field-measured trees**, **1,408 plot-level `.las` point clouds** across **13 ALS campaigns from 2010 to 2026**, `NAD83 / UTM zone 19N / EPSG:26919`). Verified biomass units in `DigiSylva_Plot_Data.csv` are **`kg/m²`** (`1 kg/m² = 10 Mg/ha`; `Volume_*_W` is `m³/ha`).

## Research Motivation

This benchmark reproduces the Random Forest baseline workflow of **Wei & Hayes (2026)** (*Scientific Data*) and directly investigates open limitations noted in recent Wheatland Geospatial Lab literature:

1. **Missing calibrated per-plot / per-grid uncertainty** — Uncalibrated Quantile Regression Forests (QRF) are compared against **Split Conformal Prediction (SCP)**, **Conformalized Quantile Regression (CQR)**, and **Site-Stratified Mondrian CQR**.
2. **Point-density sensitivity vs. sensor/epoch confounding** — Multi-sensor natural density bins (`0.59–152.8 pts/m²`) are contrasted with controlled **PDAL pulse thinning** on 120 real high-density `DigiSylva` `.las` clouds (`25.2 → 1.26 pts/m²`).
3. **Geolocation misalignment error** — Extending the 2026 *Forestry* study (`doi:10.1093/forestry/cpag089`), all **304** plots with positive biomass (`2,432` plot × direction evaluations) are shifted `0.5–10.0 m` across 8 compass directions using measured tree `(Azimuth, Distance)` coordinates.
4. **Temporal-lag error propagation & allometric spread** — Error vs. `|ALS year - field year|` (`0` to `11+ yr`) and disagreement across the four provided allometric equations (`J, Y, C, W`).

## Key Results

### 1. Baseline Random Forest Reproduction (1,000 trees, 7 ALS predictors)

| Validation Scheme | n | R² | RMSE (kg/m²) | rRMSE (%) | MAE (kg/m²) | Bias (kg/m²) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plot-Grouped 5-Fold CV | 1,408 | **0.551** | 2.50 | **35.3%** | 1.87 | +0.02 |
| Leave-One-Site-Out (LOSO) CV | 1,408 | **0.460** | 2.74 | **38.7%** | 2.10 | -0.03 |

*Domain-shift diagnostic:* Under LOSO transfer, site **`SD`** (`n=90`) drops to **`R² = 0.043`**, `rRMSE = 54.6%`, `bias = -2.10 kg/m²`. Stratified by dominant forest type (plot-grouped CQR-90): **Conifer** `R² = 0.478` (`31.1%` rRMSE), **Mixed** `R² = 0.542` (`37.2%`), **Hardwood** `R² = -0.105` (`56.2%`), while CQR still preserves **`88.9%–89.3%`** nominal coverage across all three types.

### 2. Predictive Uncertainty Calibration & Residual Spatial Structure

| Scheme | Method | 80% PICP | 90% PICP | 95% PICP | 90% MPIW (kg/m²) | 90% Winkler | 95% Winkler | CRPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plot-Grouped | QRF (uncalibrated) | 69.5% | 80.4% | 85.3% | 6.12 | 12.43 | 16.58 | 1.41 |
| Plot-Grouped | SCP | 80.5% | 88.7% | 95.2% | 7.68 | 11.58 | 14.30 | 1.41 |
| Plot-Grouped | **CQR** | **79.9%** | **88.6%** | **94.9%** | 8.03 | **11.58** | **14.08** | 1.41 |
| Plot-Grouped | **CQR (Mondrian)** | **80.9%** | **91.4%** | **94.6%** | 8.92 | 11.90 | 14.29 | 1.41 |
| LOSO | QRF (uncalibrated) | 66.6% | 76.1% | 82.2% | 6.40 | 13.91 | 18.34 | 1.61 |
| LOSO | SCP | 73.3% | 86.2% | 93.6% | 7.76 | 12.30 | 14.11 | 1.61 |
| LOSO | **CQR** | **76.8%** | **86.7%** | **94.7%** | 8.38 | **12.28** | **13.58** | 1.61 |

* **Uncalibrated QRF** undercovers by **9.6–10.5 percentage points** (plot-grouped) and **12.8–13.9 pp** (LOSO).
* **Conformal calibration** restores near-nominal coverage with substantially lower Winkler scores across every regime.
* **Global Moran's I** on plot-averaged residuals (`n=308`, `k=8`) doubles from **`+0.073` (`p = 0.006`)** in plot-grouped CV to **`+0.144` (`p = 0.002`)** in LOSO transfer, proving that missing site-level structure drives spatially autocorrelated residual errors.

### 3. Point-Density Sensitivity vs. Controlled PDAL Pulse Thinning

* **Natural multi-sensor campaigns:** `rRMSE` improves from **`41.8%–42.6%`** (`0–10 pts/m²`) to **`31.9%`** (`40–200 pts/m²`).
* **Controlled PDAL thinning** (`120` high-density `DigiSylva` `.las` clouds, plot-grouped 5-fold CV): Removing **95% of returns** (`25.2 → 1.26 pts/m²`) leaves `rRMSE` virtually flat at **`27.5%–28.0%`** (`R² = 0.435–0.455`).
* **Takeaway:** In `DigiSylva`, the ~10 pp `rRMSE` difference across natural density bins is dominated by **sensor/campaign and temporal-lag effects** rather than pulse density alone.

### 4. Geolocation Misalignment Stress Test (304 plots, live trees, 8 directions)

| Shift (m) | Median \|Error\| (%) | P90 \|Error\| (%) | RMSE Error (kg/m²) | Trees Excluded (%) |
| ---: | ---: | ---: | ---: | ---: |
| 0.0 | 0.0% | 0.0% | 0.00 | 0.0% |
| 0.5 | 0.0% | 10.7% | 0.70 | 3.0% |
| 1.0 | 2.6% | 18.8% | 0.98 | 6.2% |
| **3.0** | **17.3%** | **40.9%** | **2.19** | **19.7%** |
| 5.0 | 33.7% | 57.5% | 3.39 | 34.2% |
| 10.0 | 68.1% | 89.9% | 5.96 | 66.9% |

At **3.0 m** (typical consumer GNSS error under forest canopy), plot-boundary misalignment error (`RMSE = 2.19 kg/m²`) approaches the entire RF model error (`2.50 kg/m²`).

### 5. Temporal-Lag Error & Allometric Disagreement

* **Temporal lag (`|ALS year - field year|`):** `rRMSE` rises from **`26.0%`** (`1–2 yr`) to **`34.0%–35.2%`** (`3–10 yr`) and **`43.0%`** (`11+ yr`, `bias = +0.64 kg/m²`).
* **Allometric equation spread (`J, Y, C, W`, `1,272` plot-years):** median CV **`8.3%`** (`P90 = 14.3%`; Hardwood `P90 = 19.2%`), mean range **`1.48 kg/m²`**.

## Figures

Generated at `300 dpi` PNG and vector PDF under `outputs/figures/`:

* `fig1_baseline_obs_vs_pred` — Plot-grouped vs. LOSO observed vs. predicted AGB (`kg/m²`)
* `fig2_uncertainty_calibration` — Reliability curves for QRF, SCP, CQR, and Mondrian CQR
* `fig3_interval_sharpness_winkler` — 90% MPIW and Winkler scores
* `fig4_point_density_and_thinning` — Natural multi-sensor density bins vs. PDAL pulse thinning
* `fig5_geolocation_misalignment` — Biomass error and tree exclusion vs. GNSS shift (`0–10 m`)
* `fig6_temporal_lag_and_allometry` — Temporal-lag error propagation and allometric spread

## Spatial Exports (Aerynel / QGIS Ready)

* `outputs/spatial/digisylva_plot_uncertainty_cqr_90.geojson` (`EPSG:4326`)
* `outputs/spatial/digisylva_plot_uncertainty_cqr_90.gpkg` (`EPSG:26919`)

Load directly into **Aerynel**'s MapLibre GL JS viewer or QGIS to inspect per-plot RMSE, CQR-90 interval width, empirical coverage, CRPS, and residual clustering.

## Reproducibility

```bash
# 1. Place DigiSylva files in data/raw/ (from doi:10.7910/DVN/A3EUOQ)
#    DigiSylva_Plot_Data.csv, DigiSylva_Tree_Data.csv, ALS_Data/ALS_Data/*.las
# 2. Install & run
python3 -m pip install -e ".[dev]"
digisylva-uq run-all --config configs/default.yaml
# 3. Verify tests
pytest -v
```

## Architecture

```text
digisylva-uncertainty-lab/
├── configs/default.yaml
├── src/digisylva_uq/
│   ├── config.py          # YAML loader & path resolution
│   ├── data.py            # Long-format loader, forest type, lag, zero-leakage CV
│   ├── baseline.py        # 1,000-tree RF reproduction & forestry metrics
│   ├── uncertainty.py     # QRF, SCP, CQR, Mondrian CQR, CRPS, Winkler, Moran's I
│   ├── sensitivity.py     # Density bins, PDAL thinning, GNSS shift, lag, allometry
│   ├── spatial_export.py  # GeoJSON (EPSG:4326) & GPKG (EPSG:26919) exports
│   ├── plots.py           # 6 publication-grade PNG/PDF figures
│   └── cli.py             # Single-command reproducible pipeline
├── tests/                 # Unit & invariant tests (CV leakage, conformal, CRPS, shift)
├── outputs/
│   ├── figures/
│   ├── spatial/
│   └── tables/
└── .github/workflows/ci.yml
```

## Known Limitations & Honest Notes

* GNSS shift stress test uses live trees (`Snag == 0`, matching `data.py`) and each plot's `Radus_m` column, short-circuiting `r = 0.0 m` to exact zero error (`0.00%` exclusion). Because trees outside the plot circle are not recorded in `DigiSylva`, shift errors represent a strict exclusion lower bound.
* Controlled PDAL thinning uses a 2nd-percentile local ground proxy on plot `.las` clouds; absolute magnitudes differ slightly from pre-normalized campaign rasters, which is why thinning is analyzed relative to its own full-density baseline (`n = 120` clouds).
* Raw `DigiSylva` data files (`data/raw/*.csv`, `ALS_Data.zip`, `.las`) are gitignored; `data/raw/data_manifest.json` preserves exact SHA-256 checksums and schema audit metadata.
* `CQR_Mondrian` falls back to the global conformal quantile on unseen LOSO test sites where no site-specific calibration plots exist.

## Data & Literature Citations

### DigiSylva Data & Forest LiDAR Literature
* Wei, X., Hayes, D. J., Ma, L., Daniels, G., Owen, A., Zhao, J., et al. (2026). *DigiSylva*. Harvard Dataverse. `https://doi.org/10.7910/DVN/A3EUOQ`
* Wei, X., Hayes, D. J., Ma, L., Zhao, J., Daniels, G., White, J. C., et al. (2026). *DigiSylva: a plot-level dataset of forest attributes integrating field and airborne laser scanning measurements across the boreal-temperate ecotone of the northeastern United States*. Earth System Science Data Discussions. `https://doi.org/10.5194/essd-2026-773`
* Wei, X., & Hayes, D. J. (2026). *Annual airborne laser scanning-based forest aboveground biomass and stem volume maps for Maine, USA*. Scientific Data. `https://doi.org/10.1038/s41597-026-09118-7`
* Wei, X., Hayes, D. J., McHale, G., & Weiskittel, A. (2026). *Influence of geolocation misalignment on airborne laser scanning-based forest biomass model calibration in structurally complex mixed forests*. Forestry: An International Journal of Forest Research, cpag089. `https://doi.org/10.1093/forestry/cpag089`

### Statistical & Spatial Methodology
* Meinshausen, N. (2006). *Quantile Regression Forests*. Journal of Machine Learning Research, 7, 983–999.
* Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). *Distribution-Free Predictive Inference for Regression*. Journal of the American Statistical Association, 113(523), 1094–1111. `https://doi.org/10.1080/01621459.2017.1307116`
* Romano, Y., Patterson, E., & Candès, E. (2019). *Conformalized Quantile Regression*. Advances in Neural Information Processing Systems (NeurIPS), 32.
* Gneiting, T., & Raftery, A. E. (2007). *Strictly Proper Scoring Rules, Prediction, and Estimation*. Journal of the American Statistical Association, 102(477), 359–378. `https://doi.org/10.1198/016214506000001437`
* Moran, P. A. P. (1950). *Notes on Continuous Stochastic Phenomena*. Biometrika, 37(1/2), 17–23. `https://doi.org/10.1093/biomet/37.1-2.17`

## Author

**Peter Aryee** (`paryee.geospatial@gmail.com` · `github.com/eminent337`) — MIT License.
