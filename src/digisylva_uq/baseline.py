"""Baseline Random Forest reproduction aligned with Wei & Hayes (2026)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard forestry biomass regression metrics."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mean_y = float(np.mean(y_t))
    rrmse_pct = float(100.0 * rmse / mean_y) if mean_y > 0 else float("nan")
    bias = float(np.mean(y_p - y_t))
    return {
        "n": int(len(y_t)),
        "r2": float(r2_score(y_t, y_p)),
        "rmse": rmse,
        "rrmse_pct": rrmse_pct,
        "mae": float(mean_absolute_error(y_t, y_p)),
        "bias": bias,
        "mean_obs": mean_y,
    }


def run_rf_cv(
    df: pd.DataFrame,
    predictors: list[str] | tuple[str, ...],
    splits: list[tuple[np.ndarray, np.ndarray, str]],
    target: str = "agb_mean",
    n_estimators: int = 1000,
    min_samples_leaf: int = 1,
    seed: int = 42,
    n_jobs: int = -1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run zero-leakage Random Forest cross-validation and return OOF predictions + metrics."""
    X = df[list(predictors)].to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=float)

    oof_rows = []
    fold_metrics = []
    for idx, (tr, te, label) in enumerate(splits):
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=seed + idx,
            n_jobs=n_jobs,
        )
        model.fit(X[tr], y[tr])
        preds = model.predict(X[te])
        m = regression_metrics(y[te], preds)
        m["fold"] = label
        fold_metrics.append(m)

        sub = df.iloc[te][
            [
                "Plot",
                "Site",
                "Easting",
                "Northing",
                "campaign",
                "als_year",
                "sensor",
                "lag_years",
                "abs_lag_years",
                "forest_type",
                "dominant_species",
                "point_density_m2",
                "agb_allo_std",
                "agb_allo_cv",
                target,
            ]
        ].copy()
        sub["fold"] = label
        sub["y_pred"] = preds
        sub["residual"] = preds - y[te]
        oof_rows.append(sub)

    oof_df = pd.concat(oof_rows, ignore_index=True)
    metrics_df = pd.DataFrame(fold_metrics)
    overall = regression_metrics(oof_df[target].to_numpy(), oof_df["y_pred"].to_numpy())
    overall["fold"] = "OVERALL"
    metrics_df = pd.concat([metrics_df, pd.DataFrame([overall])], ignore_index=True)
    return oof_df, metrics_df
