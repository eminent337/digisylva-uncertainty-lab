"""Export plot-level uncertainty predictions to GeoJSON (EPSG:4326) and GPKG (EPSG:26919)."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd


def export_uncertainty_layers(
    pred_df: pd.DataFrame,
    out_dir: str | Path,
    crs_epsg: int = 26919,
    method: str = "CQR",
    alpha: float = 0.10,
) -> dict[str, str]:
    """Aggregate plot-level uncertainty metrics and export GeoJSON + GeoPackage."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sub = pred_df[(pred_df["method"] == method) & (pred_df["alpha"].sub(alpha).abs() < 1e-6)].copy()
    plot_summary = (
        sub.groupby(["Plot", "Site", "forest_type"], as_index=False)
        .agg(
            Easting=("Easting", "mean"),
            Northing=("Northing", "mean"),
            n_obs=("y_true", "count"),
            mean_obs_agb=("y_true", "mean"),
            mean_pred_agb=("y_pred", "mean"),
            mean_residual=("residual", "mean"),
            rmse_plot=("residual", lambda s: float((s**2).mean() ** 0.5)),
            mean_interval_width=("width", "mean"),
            empirical_coverage=("covered", "mean"),
            mean_crps=("crps", "mean"),
            mean_point_density=("point_density_m2", "mean"),
            mean_allo_std=("agb_allo_std", "mean"),
        )
    )
    gdf_utm = gpd.GeoDataFrame(
        plot_summary,
        geometry=gpd.points_from_xy(plot_summary["Easting"], plot_summary["Northing"]),
        crs=f"EPSG:{crs_epsg}",
    )
    gpkg_path = out / f"digisylva_plot_uncertainty_{method.lower()}_90.gpkg"
    geojson_path = out / f"digisylva_plot_uncertainty_{method.lower()}_90.geojson"
    gdf_utm.to_file(gpkg_path, driver="GPKG")
    gdf_utm.to_crs("EPSG:4326").to_file(geojson_path, driver="GeoJSON")
    return {"gpkg": str(gpkg_path), "geojson": str(geojson_path)}
