"""Calibrated predictive uncertainty engine: QRF, Split Conformal, CQR, Mondrian CQR."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor

from .data import split_train_cal


def _tree_prediction_matrix(model: RandomForestRegressor, X: np.ndarray) -> np.ndarray:
    """Return shape (n_samples, n_trees) matrix of individual tree predictions."""
    return np.column_stack([est.predict(X) for est in model.estimators_])


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample conformal quantile ceil((n+1)*(1-alpha))/n."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n == 0:
        return 0.0
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(s, level, method="higher"))


def interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> dict[str, float]:
    """Compute PICP coverage, MPIW, NMPIW, and Winkler interval score."""
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    width = hi - lo
    covered = (y >= lo) & (y <= hi)
    y_range = float(np.max(y) - np.min(y)) if len(y) > 0 else 1.0
    winkler = width + (2.0 / alpha) * (
        np.maximum(0.0, lo - y) + np.maximum(0.0, y - hi)
    )
    return {
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "empirical_coverage": float(np.mean(covered)),
        "coverage_error": float(np.mean(covered) - (1.0 - alpha)),
        "mpiw": float(np.mean(width)),
        "median_width": float(np.median(width)),
        "nmpiw_pct": float(100.0 * np.mean(width) / y_range) if y_range > 0 else float("nan"),
        "winkler_score": float(np.mean(winkler)),
    }


def empirical_crps(tree_preds: np.ndarray, y_true: np.ndarray, max_members: int = 100) -> np.ndarray:
    """Compute empirical CRPS for ensemble predictions using subsampled members for speed."""
    ens = np.asarray(tree_preds, dtype=float)
    if ens.shape[1] > max_members:
        idx = np.linspace(0, ens.shape[1] - 1, max_members, dtype=int)
        ens = ens[:, idx]
    y = np.asarray(y_true, dtype=float)[:, None]
    term1 = np.mean(np.abs(ens - y), axis=1)
    # Exact pairwise term via sorted order statistic formula O(M log M).
    s = np.sort(ens, axis=1)
    m = s.shape[1]
    weights = (2 * np.arange(m) - m + 1).astype(float)
    term2 = np.sum(s * weights[None, :], axis=1) / (m * m)
    return term1 - term2


def global_morans_i_knn(
    coords: np.ndarray,
    values: np.ndarray,
    k: int = 8,
    n_perm: int = 499,
    seed: int = 42,
) -> dict[str, float]:
    """Compute Global Moran's I with row-standardized kNN weights and permutation p-value."""
    pts = np.asarray(coords, dtype=float)
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n <= k + 1 or np.std(x) == 0:
        return {"morans_i": float("nan"), "expected_i": float("nan"), "p_value": float("nan"), "n": n}

    # Tiny deterministic jitter prevents identical multi-year plot coordinates from collapsing.
    rng = np.random.default_rng(seed)
    tree = cKDTree(pts + rng.normal(0.0, 1e-6, size=pts.shape))
    _, nbrs = tree.query(pts, k=k + 1)
    nbrs = nbrs[:, 1:]

    z = x - np.mean(x)
    denom = float(np.sum(z * z))
    w_mean = np.mean(z[nbrs], axis=1)
    obs_i = float(np.sum(z * w_mean) / denom)  # Row-standardized sum(W) == n

    ge = 0
    for _ in range(n_perm):
        zp = rng.permutation(z)
        sim_i = float(np.sum(zp * np.mean(zp[nbrs], axis=1)) / denom)
        if abs(sim_i) >= abs(obs_i):
            ge += 1
    return {
        "morans_i": obs_i,
        "expected_i": float(-1.0 / (n - 1)),
        "p_value": float((ge + 1) / (n_perm + 1)),
        "k": int(k),
        "n": int(n),
    }


def run_uncertainty_benchmark(
    df: pd.DataFrame,
    predictors: list[str] | tuple[str, ...],
    splits: list[tuple[np.ndarray, np.ndarray, str]],
    target: str = "agb_mean",
    alphas: tuple[float, ...] | list[float] = (0.20, 0.10, 0.05),
    cal_fraction: float = 0.25,
    n_estimators: int = 500,
    min_samples_leaf: int = 3,
    seed: int = 42,
    n_jobs: int = -1,
    split_name: str = "plot_grouped",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Benchmark QRF, SCP, CQR, and Mondrian CQR under strict train/cal/test separation.

    Returns:
    - summary_df: aggregate metrics per (split_scheme, method, alpha)
    - pred_df: per-observation predictions and intervals at every alpha
    - morans_df: residual Moran's I diagnostics overall and per site
    """
    X = df[list(predictors)].to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=float)
    groups = df["Plot"].astype(str).to_numpy()
    sites = df["Site"].astype(str).to_numpy()

    pred_records = []

    for fold_idx, (tr, te, fold_label) in enumerate(splits):
        prop_tr, cal = split_train_cal(tr, groups, cal_fraction=cal_fraction, seed=seed + fold_idx)

        model = RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=seed + fold_idx,
            n_jobs=n_jobs,
        )
        model.fit(X[prop_tr], y[prop_tr])

        cal_trees = _tree_prediction_matrix(model, X[cal])
        te_trees = _tree_prediction_matrix(model, X[te])
        cal_mean = np.mean(cal_trees, axis=1)
        te_mean = np.mean(te_trees, axis=1)
        te_crps = empirical_crps(te_trees, y[te])

        cal_abs_resid = np.abs(y[cal] - cal_mean)

        for alpha in alphas:
            lo_q = alpha / 2.0
            hi_q = 1.0 - alpha / 2.0

            q_cal_lo = np.quantile(cal_trees, lo_q, axis=1)
            q_cal_hi = np.quantile(cal_trees, hi_q, axis=1)
            q_te_lo = np.quantile(te_trees, lo_q, axis=1)
            q_te_hi = np.quantile(te_trees, hi_q, axis=1)

            # 1) Uncalibrated Quantile Regression Forest
            qrf_lo = np.maximum(0.0, q_te_lo)
            qrf_hi = np.maximum(qrf_lo, q_te_hi)

            # 2) Split Conformal Prediction (homoscedastic)
            q_scp = _conformal_quantile(cal_abs_resid, alpha)
            scp_lo = np.maximum(0.0, te_mean - q_scp)
            scp_hi = np.maximum(scp_lo, te_mean + q_scp)

            # 3) Conformalized Quantile Regression (Romano et al., 2019)
            cqr_scores = np.maximum(q_cal_lo - y[cal], y[cal] - q_cal_hi)
            q_cqr = _conformal_quantile(cqr_scores, alpha)
            cqr_lo = np.maximum(0.0, q_te_lo - q_cqr)
            cqr_hi = np.maximum(cqr_lo, q_te_hi + q_cqr)

            # 4) Mondrian Site-Stratified CQR (falls back to global q_cqr on unseen LOSO sites)
            mond_lo = np.empty_like(q_te_lo)
            mond_hi = np.empty_like(q_te_hi)
            cal_sites = sites[cal]
            for j, st in enumerate(sites[te]):
                mask = cal_sites == st
                q_st = _conformal_quantile(cqr_scores[mask], alpha) if mask.sum() >= 25 else q_cqr
                lo_v = max(0.0, float(q_te_lo[j] - q_st))
                hi_v = max(lo_v, float(q_te_hi[j] + q_st))
                mond_lo[j] = lo_v
                mond_hi[j] = hi_v

            method_map = {
                "QRF": (qrf_lo, qrf_hi),
                "SCP": (scp_lo, scp_hi),
                "CQR": (cqr_lo, cqr_hi),
                "CQR_Mondrian": (mond_lo, mond_hi),
            }
            for method, (lo_arr, hi_arr) in method_map.items():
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
                        "point_density_m2",
                        "agb_allo_std",
                    ]
                ].copy()
                sub["split_scheme"] = split_name
                sub["fold"] = fold_label
                sub["method"] = method
                sub["alpha"] = float(alpha)
                sub["y_true"] = y[te]
                sub["y_pred"] = te_mean
                sub["residual"] = te_mean - y[te]
                sub["lower"] = lo_arr
                sub["upper"] = hi_arr
                sub["width"] = hi_arr - lo_arr
                sub["covered"] = ((y[te] >= lo_arr) & (y[te] <= hi_arr)).astype(int)
                sub["crps"] = te_crps
                pred_records.append(sub)

    pred_df = pd.concat(pred_records, ignore_index=True)

    summary_rows = []
    for (method, alpha), grp in pred_df.groupby(["method", "alpha"], sort=True):
        m = interval_metrics(
            grp["y_true"].to_numpy(),
            grp["lower"].to_numpy(),
            grp["upper"].to_numpy(),
            alpha=float(alpha),
        )
        m["split_scheme"] = split_name
        m["method"] = method
        m["n"] = int(len(grp))
        m["mean_crps"] = float(grp["crps"].mean())
        summary_rows.append(m)
    summary_df = pd.DataFrame(summary_rows)

    # Spatial autocorrelation of plot-averaged residuals (mean per Plot avoids co-located duplicates)
    base_sub = pred_df[(pred_df["method"] == "CQR") & (np.isclose(pred_df["alpha"], alphas[0]))]
    plot_resid = (
        base_sub.groupby(["Plot", "Site"], as_index=False)
        .agg(Easting=("Easting", "mean"), Northing=("Northing", "mean"), residual=("residual", "mean"))
    )
    morans_rows = []
    overall_m = global_morans_i_knn(
        plot_resid[["Easting", "Northing"]].to_numpy(),
        plot_resid["residual"].to_numpy(),
        k=8,
    )
    overall_m.update({"split_scheme": split_name, "scope": "ALL_SITES"})
    morans_rows.append(overall_m)
    for st, grp in plot_resid.groupby("Site"):
        if len(grp) >= 12:
            sm = global_morans_i_knn(
                grp[["Easting", "Northing"]].to_numpy(),
                grp["residual"].to_numpy(),
                k=min(6, len(grp) - 2),
            )
            sm.update({"split_scheme": split_name, "scope": str(st)})
            morans_rows.append(sm)
    morans_df = pd.DataFrame(morans_rows)
    return summary_df, pred_df, morans_df
