"""Command-line entrypoint for digisylva-uncertainty-lab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .baseline import run_rf_cv
from .config import load_config, resolve_path
from .data import load_digisylva_long, make_loso_splits, make_plot_grouped_splits
from .plots import (
    plot_baseline_obs_vs_pred,
    plot_geolocation_shift,
    plot_interval_sharpness,
    plot_point_density_sensitivity,
    plot_temporal_lag_and_allometry,
    plot_uncertainty_calibration,
)
from .sensitivity import (
    allometric_uncertainty_summary,
    density_bin_sensitivity,
    forest_type_breakdown,
    geolocation_shift_stress_test,
    pdal_pulse_thinning_experiment,
    temporal_lag_sensitivity,
)
from .spatial_export import export_uncertainty_layers
from .uncertainty import run_uncertainty_benchmark


def run_all(config_path: str) -> None:
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    predictors = list(cfg["predictors"])
    target = str(cfg["target"])

    tables_dir = resolve_path(cfg, cfg["outputs"]["tables_dir"])
    figs_dir = resolve_path(cfg, cfg["outputs"]["figures_dir"])
    spatial_dir = resolve_path(cfg, cfg["outputs"]["spatial_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    plot_csv = resolve_path(cfg, cfg["data"]["plot_csv"])
    tree_csv = resolve_path(cfg, cfg["data"]["tree_csv"])
    als_dir = resolve_path(cfg, cfg["data"]["als_dir"])

    print("[1/6] Loading DigiSylva long-format table...")
    df = load_digisylva_long(plot_csv, tree_csv, predictors=predictors)
    print(f"      Loaded {len(df)} plot-campaign observations across {df['Plot'].nunique()} plots and {df['Site'].nunique()} sites.")
    df.to_csv(tables_dir / "digisylva_long_summary.csv", index=False)

    print("[2/6] Running Wei & Hayes (2026) RF baseline (1,000 trees)...")
    grouped_splits = make_plot_grouped_splits(df, n_splits=int(cfg["cv"]["n_splits"]), seed=seed)
    loso_splits = make_loso_splits(df)

    oof_grouped, metrics_grouped = run_rf_cv(
        df,
        predictors,
        grouped_splits,
        target=target,
        n_estimators=int(cfg["model"]["n_estimators"]),
        min_samples_leaf=int(cfg["model"]["min_samples_leaf"]),
        seed=seed,
        n_jobs=int(cfg["model"]["n_jobs"]),
    )
    oof_loso, metrics_loso = run_rf_cv(
        df,
        predictors,
        loso_splits,
        target=target,
        n_estimators=int(cfg["model"]["n_estimators"]),
        min_samples_leaf=int(cfg["model"]["min_samples_leaf"]),
        seed=seed,
        n_jobs=int(cfg["model"]["n_jobs"]),
    )
    metrics_grouped.to_csv(tables_dir / "baseline_rf_plot_grouped_metrics.csv", index=False)
    metrics_loso.to_csv(tables_dir / "baseline_rf_loso_metrics.csv", index=False)

    print("[3/6] Running uncertainty benchmark (QRF, SCP, CQR, Mondrian CQR)...")
    alphas = list(cfg["uncertainty"]["alphas"])
    u_sum_g, u_pred_g, mor_g = run_uncertainty_benchmark(
        df,
        predictors,
        grouped_splits,
        target=target,
        alphas=alphas,
        cal_fraction=float(cfg["cv"]["calibration_fraction"]),
        n_estimators=int(cfg["uncertainty"]["qrf_n_estimators"]),
        min_samples_leaf=int(cfg["uncertainty"]["qrf_min_samples_leaf"]),
        seed=seed,
        split_name="plot_grouped",
    )
    u_sum_l, u_pred_l, mor_l = run_uncertainty_benchmark(
        df,
        predictors,
        loso_splits,
        target=target,
        alphas=alphas,
        cal_fraction=float(cfg["cv"]["calibration_fraction"]),
        n_estimators=int(cfg["uncertainty"]["qrf_n_estimators"]),
        min_samples_leaf=int(cfg["uncertainty"]["qrf_min_samples_leaf"]),
        seed=seed,
        split_name="loso",
    )
    u_summary = pd.concat([u_sum_g, u_sum_l], ignore_index=True)
    morans_all = pd.concat([mor_g, mor_l], ignore_index=True)
    u_summary.to_csv(tables_dir / "uncertainty_summary.csv", index=False)
    morans_all.to_csv(tables_dir / "residual_morans_i.csv", index=False)

    print("[4/6] Running sensitivity and geolocation stress tests...")
    cqr90_g = u_pred_g[(u_pred_g["method"] == "CQR") & (u_pred_g["alpha"].sub(0.10).abs() < 1e-6)].copy()
    cqr90_g = cqr90_g.rename(columns={"y_true": target})
    dens_df = density_bin_sensitivity(cqr90_g, cfg["sensitivity"]["density_bins"], target=target)
    lag_df = temporal_lag_sensitivity(cqr90_g, target=target)
    ft_df = forest_type_breakdown(cqr90_g, target=target)
    allo_df = allometric_uncertainty_summary(df)
    shift_df = geolocation_shift_stress_test(
        tree_csv,
        plot_csv,
        shift_radii_m=cfg["sensitivity"]["shift_radii_m"],
        n_directions=int(cfg["sensitivity"]["shift_directions"]),
    )
    thin_df = pdal_pulse_thinning_experiment(
        als_dir,
        df,
        predictors,
        thin_fractions=cfg["sensitivity"]["thin_fractions"],
        max_plots=int(cfg["sensitivity"]["max_las_plots_thin"]),
        seed=seed,
    )

    dens_df.to_csv(tables_dir / "density_bin_sensitivity.csv", index=False)
    lag_df.to_csv(tables_dir / "temporal_lag_sensitivity.csv", index=False)
    ft_df.to_csv(tables_dir / "forest_type_breakdown.csv", index=False)
    allo_df.to_csv(tables_dir / "allometric_uncertainty.csv", index=False)
    shift_df.to_csv(tables_dir / "geolocation_shift_stress_test.csv", index=False)
    if len(thin_df) > 0:
        thin_df.to_csv(tables_dir / "pdal_pulse_thinning.csv", index=False)

    print("[5/6] Exporting spatial layers for Aerynel/QGIS and generating 6 publication figures...")
    spatial_paths = export_uncertainty_layers(
        u_pred_g, spatial_dir, crs_epsg=int(cfg["crs_epsg"]), method="CQR", alpha=0.10
    )
    plot_baseline_obs_vs_pred(oof_grouped, oof_loso, metrics_grouped, metrics_loso, figs_dir)
    plot_uncertainty_calibration(u_sum_g, u_sum_l, figs_dir)
    plot_interval_sharpness(u_summary, figs_dir)
    plot_point_density_sensitivity(dens_df, thin_df, figs_dir)
    plot_geolocation_shift(shift_df, figs_dir)
    plot_temporal_lag_and_allometry(lag_df, allo_df, figs_dir)

    print("[6/6] Writing key_metrics.json summary...")
    ov_g = metrics_grouped[metrics_grouped["fold"] == "OVERALL"].iloc[0].to_dict()
    ov_l = metrics_loso[metrics_loso["fold"] == "OVERALL"].iloc[0].to_dict()
    key = {
        "n_observations": int(len(df)),
        "n_plots": int(df["Plot"].nunique()),
        "n_sites": int(df["Site"].nunique()),
        "n_campaigns": int(df["campaign"].nunique()),
        "baseline_plot_grouped": ov_g,
        "baseline_loso": ov_l,
        "spatial_exports": spatial_paths,
        "pdal_thinning_clouds": int(thin_df["n_clouds"].iloc[0]) if len(thin_df) > 0 else 0,
    }
    (tables_dir / "key_metrics.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    print("DONE. All tables, figures, and spatial exports written to outputs/.")


def main() -> None:
    parser = argparse.ArgumentParser(description="DigiSylva LiDAR Uncertainty Benchmark CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run-all", help="Run full reproducible benchmark pipeline")
    p_run.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    args = parser.parse_args()
    if args.cmd == "run-all":
        run_all(args.config)


if __name__ == "__main__":
    main()
