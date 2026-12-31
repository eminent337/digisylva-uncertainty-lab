"""Sensitivity and stress tests: density, PDAL thinning, geolocation shift, lag, allometry."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

from .baseline import regression_metrics


def density_bin_sensitivity(
    oof_df: pd.DataFrame,
    bins: list[float],
    target: str = "agb_mean",
) -> pd.DataFrame:
    """Evaluate baseline RF error and CQR metrics across natural ALS point-density bins."""
    d = oof_df.copy()
    labels = [f"{bins[i]:g}-{bins[i + 1]:g}" for i in range(len(bins) - 1)]
    d["density_bin"] = pd.cut(d["point_density_m2"], bins=bins, labels=labels, include_lowest=True)
    rows = []
    for lbl, grp in d.groupby("density_bin", observed=True):
        if len(grp) < 5:
            continue
        m = regression_metrics(grp[target].to_numpy(), grp["y_pred"].to_numpy())
        m["density_bin"] = str(lbl)
        m["median_density"] = float(grp["point_density_m2"].median())
        if "covered" in grp.columns:
            m["empirical_coverage"] = float(grp["covered"].mean())
            m["mpiw"] = float(grp["width"].mean())
        rows.append(m)
    return pd.DataFrame(rows)


def temporal_lag_sensitivity(
    oof_df: pd.DataFrame,
    target: str = "agb_mean",
) -> pd.DataFrame:
    """Quantify error and interval width vs |ALS year - field inventory year|."""
    d = oof_df.dropna(subset=["abs_lag_years"]).copy()
    edges = [-0.1, 0.5, 2.5, 5.5, 10.5, 20.0]
    labels = ["0 yr", "1-2 yr", "3-5 yr", "6-10 yr", "11+ yr"]
    d["lag_bin"] = pd.cut(d["abs_lag_years"], bins=edges, labels=labels)
    rows = []
    for lbl, grp in d.groupby("lag_bin", observed=True):
        if len(grp) < 5:
            continue
        m = regression_metrics(grp[target].to_numpy(), grp["y_pred"].to_numpy())
        m["lag_bin"] = str(lbl)
        m["mean_abs_lag"] = float(grp["abs_lag_years"].mean())
        if "covered" in grp.columns:
            m["empirical_coverage"] = float(grp["covered"].mean())
            m["mpiw"] = float(grp["width"].mean())
        rows.append(m)
    return pd.DataFrame(rows)


def forest_type_breakdown(
    oof_df: pd.DataFrame,
    target: str = "agb_mean",
) -> pd.DataFrame:
    """Stratify model performance and uncertainty calibration by dominant forest type."""
    rows = []
    for ft, grp in oof_df.groupby("forest_type", sort=True):
        if len(grp) < 10:
            continue
        m = regression_metrics(grp[target].to_numpy(), grp["y_pred"].to_numpy())
        m["forest_type"] = str(ft)
        if "covered" in grp.columns:
            m["empirical_coverage"] = float(grp["covered"].mean())
            m["mpiw"] = float(grp["width"].mean())
        if "agb_allo_cv" in grp.columns:
            m["mean_allo_cv_pct"] = float(100.0 * grp["agb_allo_cv"].mean())
        rows.append(m)
    return pd.DataFrame(rows)


def allometric_uncertainty_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Quantify disagreement across the 4 DigiSylva allometric equations (J, Y, C, W)."""
    req = ["agb_J", "agb_Y", "agb_C", "agb_W", "agb_mean", "agb_allo_std", "agb_allo_cv"]
    if not all(c in df.columns for c in req):
        return pd.DataFrame()
    d = df.drop_duplicates(subset=["Plot", "als_year"]).dropna(subset=req).copy()
    rows = []
    for ft, grp in [("ALL_PLOTS", d), *sorted(d.groupby("forest_type"))]:
        rows.append(
            {
                "forest_type": str(ft),
                "n_plot_years": int(len(grp)),
                "mean_agb": float(grp["agb_mean"].mean()),
                "mean_allo_std": float(grp["agb_allo_std"].mean()),
                "median_allo_cv_pct": float(100.0 * grp["agb_allo_cv"].median()),
                "p90_allo_cv_pct": float(100.0 * grp["agb_allo_cv"].quantile(0.90)),
                "mean_allo_range": float(grp["agb_allo_range"].mean()),
            }
        )
    return pd.DataFrame(rows)


def geolocation_shift_stress_test(
    tree_csv: str | Path,
    plot_csv: str | Path,
    shift_radii_m: list[float] = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0),
    n_directions: int = 8,
    plot_radius_m: float = 8.92,
    exclude_snags: bool = True,
) -> pd.DataFrame:
    """Stress-test plot-level AGB sensitivity to GNSS geolocation misalignment.

    Directly uses the real DigiSylva tree polar coordinates (Azimuth, Distance)
    inside each plot's true radius (``Radus_m`` column, fallback ``plot_radius_m``).
    Shifting the plot center by (r, theta) changes which measured trees fall
    inside the plot footprint (edge-inclusion/exclusion error), quantifying the
    lower-bound AGB error caused by GNSS drift. Live trees only when
    ``exclude_snags=True`` (matching ``data.py``).
    """
    trees = pd.read_csv(tree_csv, sep="\t")
    plots_raw = pd.read_csv(plot_csv, sep="\t")
    plot_cols = ["Plot", "Area_m2"] + (["Radus_m"] if "Radus_m" in plots_raw.columns else [])
    plots = plots_raw[plot_cols].copy()
    if exclude_snags and "Snag" in trees.columns:
        live_mask = trees["Snag"].fillna(0).astype(str).isin(["0", "0.0", "False", "false", "N", "n"])
        trees = trees.loc[live_mask].copy()
    trees["Plot"] = trees["Tree_ID"].astype(str).str.rsplit("_", n=1).str[0]
    trees["az_rad"] = np.deg2rad(pd.to_numeric(trees["Azimuth"], errors="coerce"))
    trees["dist_m"] = pd.to_numeric(trees["Distance"], errors="coerce")
    trees["biomass_kg"] = pd.to_numeric(trees["Biomass_mean"], errors="coerce")
    trees = trees.dropna(subset=["az_rad", "dist_m", "biomass_kg"]).copy()
    # Convert tree biomass (kg) per plot area (m2) to kg/m2 (matching DigiSylva_Plot_Data.csv).
    trees["x_m"] = trees["dist_m"] * np.sin(trees["az_rad"])
    trees["y_m"] = trees["dist_m"] * np.cos(trees["az_rad"])
    trees = trees.merge(plots, on="Plot", how="left")
    trees["area_m2"] = pd.to_numeric(trees["Area_m2"], errors="coerce").fillna(250.0)
    if "Radus_m" in trees.columns:
        trees["radius_m"] = pd.to_numeric(trees["Radus_m"], errors="coerce").fillna(plot_radius_m)
    else:
        trees["radius_m"] = float(plot_radius_m)

    # Precompute baseline AGB (kg/m2) strictly from trees within each plot's radius.
    plot_groups = list(trees.groupby("Plot"))
    base_agb = []
    for _, grp in plot_groups:
        rad = float(grp["radius_m"].iloc[0])
        in_base = grp["dist_m"].to_numpy() <= rad
        area = float(grp["area_m2"].iloc[0])
        base_agb.append(float(grp["biomass_kg"].to_numpy()[in_base].sum() / area))
    base_arr = np.asarray(base_agb, dtype=float)
    valid = base_arr > 0
    base_arr = base_arr[valid]
    valid_groups = [plot_groups[i][1] for i, ok in enumerate(valid) if ok]

    angles = np.linspace(0.0, 2.0 * np.pi, n_directions, endpoint=False)
    rows = []
    for r in shift_radii_m:
        rel_errs = []
        abs_errs = []
        bias_errs = []
        lost_fracs = []
        for idx, grp in enumerate(valid_groups):
            tx = grp["x_m"].to_numpy()
            ty = grp["y_m"].to_numpy()
            tb = grp["biomass_kg"].to_numpy()
            area = float(grp["area_m2"].iloc[0])
            rad = float(grp["radius_m"].iloc[0])
            in_base = grp["dist_m"].to_numpy() <= rad
            n_base = max(1, int(in_base.sum()))
            for theta in (angles if r > 0 else [0.0]):
                if r == 0.0:
                    in_shift = in_base
                else:
                    sx = r * np.sin(theta)
                    sy = r * np.cos(theta)
                    in_shift = np.hypot(tx - sx, ty - sy) <= rad
                shifted_agb = float(tb[in_shift].sum() / area)
                diff = shifted_agb - base_arr[idx]
                abs_errs.append(abs(diff))
                bias_errs.append(diff)
                rel_errs.append(100.0 * abs(diff) / base_arr[idx])
                lost_fracs.append(1.0 - float((in_base & in_shift).sum()) / n_base)
        abs_a = np.asarray(abs_errs)
        rel_a = np.asarray(rel_errs)
        bias_a = np.asarray(bias_errs)
        rows.append(
            {
                "shift_m": float(r),
                "n_eval": int(len(abs_a)),
                "rmse_agb_loss": float(np.sqrt(np.mean(bias_a**2))),
                "mae_agb_loss": float(np.mean(abs_a)),
                "mean_bias": float(np.mean(bias_a)),
                "median_abs_pct_err": float(np.median(rel_a)),
                "p90_abs_pct_err": float(np.quantile(rel_a, 0.90)),
                "mean_tree_exclusion_pct": float(100.0 * np.mean(lost_fracs)),
            }
        )
    return pd.DataFrame(rows)


def _extract_las_metrics(las_path: Path, area_m2: float = 250.0) -> dict[str, float] | None:
    """Read normalized Z heights directly from a .las file using PDAL JSON export."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_json = Path(tf.name)
    try:
        pipeline = {
            "pipeline": [
                str(las_path),
                {
                    "type": "writers.text",
                    "filename": str(out_json),
                    "format": "csv",
                    "order": "Z",
                    "keep_unspecified": "false",
                    "write_header": "false",
                },
            ]
        }
        proc = subprocess.run(
            ["pdal", "pipeline", "--stdin"],
            input=json.dumps(pipeline),
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode != 0 or not out_json.exists():
            return None
        raw = out_json.read_text(encoding="utf-8").strip()
        if not raw:
            return None
        z = np.fromstring(raw.replace("\n", ","), sep=",", dtype=float)
        if len(z) < 20:
            return None
        # Compute height above local ground proxy (2nd percentile matches normalized ALS).
        gnd = float(np.percentile(z, 2))
        h = np.maximum(0.0, z - gnd)
        return {
            "n_points": float(len(h)),
            "point_density_m2": float(len(h) / area_m2),
            "mean_height": float(np.mean(h)),
            "max_height": float(np.max(h)),
            "p25": float(np.percentile(h, 25)),
            "p50": float(np.percentile(h, 50)),
            "p75": float(np.percentile(h, 75)),
            "p90": float(np.percentile(h, 90)),
            "_heights_ref": h,
        }
    finally:
        out_json.unlink(missing_ok=True)


def pdal_pulse_thinning_experiment(
    als_dir: str | Path,
    long_df: pd.DataFrame,
    predictors: list[str] | tuple[str, ...],
    thin_fractions: list[float] = (1.0, 0.75, 0.50, 0.25, 0.10, 0.05),
    max_plots: int = 120,
    seed: int = 42,
) -> pd.DataFrame:
    """Real pulse-thinning experiment on high-density DigiSylva .las point clouds via PDAL.

    Reads real multi-return .las files from the 2025/2026 DigiSylva campaigns,
    subsamples returns across thin_fractions, recomputes all 7 ALS predictors,
    and evaluates prediction drift of a trained full-density RF model.
    """
    als_path = Path(als_dir)
    if not als_path.exists():
        return pd.DataFrame()

    # Prefer 2025_DigiSylva / 2026_DigiSylva high-density plot clouds.
    candidates = sorted(als_path.glob("*DigiSylva*.las"))
    if len(candidates) < 20:
        candidates = sorted(als_path.glob("*.las"))
    rng = np.random.default_rng(seed)
    if len(candidates) > max_plots:
        pick = rng.choice(len(candidates), size=max_plots, replace=False)
        candidates = [candidates[i] for i in sorted(pick)]

    # Lookup plot AGB in the matching year from long_df.
    agb_lookup = (
        long_df.groupby(["Plot", "als_year"])["agb_mean"].mean().to_dict()
    )

    loaded = []
    pat = re.compile(r"^([A-Z]+)_(\d{4})\.\d+\.\d+_[^_]+_(\d+)\.las$")
    for f in candidates:
        m = pat.match(f.name)
        if not m:
            continue
        site, yr_str, num = m.groups()
        plot_id = f"{site}_{num}"
        yr = int(yr_str)
        agb = agb_lookup.get((plot_id, yr))
        if agb is None:
            continue
        feats = _extract_las_metrics(f, area_m2=250.0)
        if feats is None:
            continue
        h_arr = feats.pop("_heights_ref")
        if len(h_arr) < 100:
            continue
        loaded.append({"Plot": plot_id, "als_year": yr, "agb_mean": float(agb), "heights": h_arr})

    if len(loaded) < 30:
        return pd.DataFrame()

    # Fit RF on full-density heights for these plots (5-fold plot-safe evaluation).
    def feats_from_h(h: np.ndarray) -> list[float]:
        return [
            float(np.percentile(h, 25)),
            float(np.percentile(h, 50)),
            float(np.percentile(h, 75)),
            float(np.percentile(h, 90)),
            float(np.max(h)),
            float(np.mean(h)),
            float(len(h) / 250.0),
        ]

    X_full = np.asarray([feats_from_h(r["heights"]) for r in loaded], dtype=float)
    y_true = np.asarray([r["agb_mean"] for r in loaded], dtype=float)
    n = len(loaded)
    unique_plots = sorted({r["Plot"] for r in loaded})
    shuffled = rng.permutation(unique_plots)
    rank_map = {p: i for i, p in enumerate(shuffled)}
    groups = np.asarray([rank_map[r["Plot"]] for r in loaded], dtype=int)
    k_folds = min(5, len(unique_plots))
    gkf = GroupKFold(n_splits=k_folds)
    fold_ids = np.zeros(n, dtype=int)
    for k, (_, te_idx) in enumerate(gkf.split(X_full, y_true, groups=groups)):
        fold_ids[te_idx] = k

    # Train 5 fold models on full density.
    models = []
    for k in range(k_folds):
        tr = fold_ids != k
        rf = RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=seed + k, n_jobs=-1)
        rf.fit(X_full[tr], y_true[tr])
        models.append(rf)

    rows = []
    for frac in thin_fractions:
        preds = np.empty(n, dtype=float)
        densities = np.empty(n, dtype=float)
        for k in range(k_folds):
            te_idx = np.flatnonzero(fold_ids == k)
            X_te = []
            for i in te_idx:
                h = loaded[i]["heights"]
                if frac >= 1.0:
                    hs = h
                else:
                    n_keep = max(10, int(round(len(h) * frac)))
                    sel = rng.choice(len(h), size=n_keep, replace=False)
                    hs = h[sel]
                densities[i] = len(hs) / 250.0
                X_te.append(feats_from_h(hs))
            preds[te_idx] = models[k].predict(np.asarray(X_te, dtype=float))
        m = regression_metrics(y_true, preds)
        m["thin_fraction"] = float(frac)
        m["kept_pct"] = float(100.0 * frac)
        m["median_density_m2"] = float(np.median(densities))
        m["n_clouds"] = int(n)
        rows.append(m)
    return pd.DataFrame(rows)
