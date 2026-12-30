"""Publication-grade figure generation (300 dpi PNG + vector PDF)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Colorblind-safe Okabe-Ito inspired palette
PALETTE = {
    "QRF": "#D55E00",
    "SCP": "#0072B2",
    "CQR": "#009E73",
    "CQR_Mondrian": "#CC79A7",
    "HL": "#0072B2",
    "PN": "#009E73",
    "WM": "#E69F00",
    "DD": "#D55E00",
    "SD": "#CC79A7",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _save_pair(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_baseline_obs_vs_pred(
    oof_grouped: pd.DataFrame,
    oof_loso: pd.DataFrame,
    metrics_grouped: pd.DataFrame,
    metrics_loso: pd.DataFrame,
    out_dir: Path,
) -> None:
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9), sharex=True, sharey=True)
    panels = [
        (axes[0], oof_grouped, metrics_grouped, "Plot-Grouped 5-Fold CV"),
        (axes[1], oof_loso, metrics_loso, "Leave-One-Site-Out (LOSO) CV"),
    ]
    lim = float(max(oof_grouped["agb_mean"].max(), oof_grouped["y_pred"].max())) * 1.05
    for ax, df, mdf, title in panels:
        for site, grp in df.groupby("Site"):
            ax.scatter(
                grp["agb_mean"],
                grp["y_pred"],
                s=14,
                alpha=0.55,
                color=PALETTE.get(site, "#555555"),
                label=site,
                edgecolors="none",
            )
        ax.plot([0, lim], [0, lim], "k--", linewidth=1.1, alpha=0.8)
        ov = mdf[mdf["fold"] == "OVERALL"].iloc[0]
        ax.text(
            0.04,
            0.94,
            f"R² = {ov['r2']:.3f}\nRMSE = {ov['rmse']:.2f} kg/m²\nrRMSE = {ov['rrmse_pct']:.1f}%\nn = {int(ov['n'])}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9.2,
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#cccccc", "alpha": 0.9},
        )
        ax.set_title(title)
        ax.set_xlabel("Observed AGB (kg/m²)")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
    axes[0].set_ylabel("Predicted AGB (kg/m²)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Site", loc="center right", bbox_to_anchor=(1.08, 0.5))
    fig.suptitle("Random Forest (1,000 trees) Baseline Reproduction on DigiSylva", y=1.02, fontweight="bold")
    fig.tight_layout()
    _save_pair(fig, out_dir, "fig1_baseline_obs_vs_pred")


def plot_uncertainty_calibration(
    summary_grouped: pd.DataFrame,
    summary_loso: pd.DataFrame,
    out_dir: Path,
) -> None:
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7), sharey=True)
    for ax, sdf, title in [
        (axes[0], summary_grouped, "Plot-Grouped CV: Reliability"),
        (axes[1], summary_loso, "LOSO Cross-Site CV: Reliability"),
    ]:
        ax.plot([0.78, 0.97], [0.78, 0.97], "k--", linewidth=1.1, label="Ideal calibration")
        for method, grp in sdf.groupby("method"):
            g = grp.sort_values("target_coverage")
            ax.plot(
                g["target_coverage"],
                g["empirical_coverage"],
                marker="o",
                linewidth=2.0,
                markersize=6.5,
                color=PALETTE.get(method, "#333333"),
                label=method,
            )
        ax.set_title(title)
        ax.set_xlabel("Nominal Target Coverage (1 - α)")
        ax.set_xlim(0.78, 0.97)
        ax.set_ylim(0.55, 0.99)
    axes[0].set_ylabel("Empirical Coverage (PICP)")
    axes[1].legend(loc="lower right")
    fig.suptitle("Predictive Uncertainty Calibration Across Conformal Methods", y=1.02, fontweight="bold")
    fig.tight_layout()
    _save_pair(fig, out_dir, "fig2_uncertainty_calibration")


def plot_interval_sharpness(summary_df: pd.DataFrame, out_dir: Path) -> None:
    _apply_style()
    sub = summary_df[np.isclose(summary_df["alpha"], 0.10)].copy()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    methods = list(sub["method"].unique())
    schemes = list(sub["split_scheme"].unique())
    x = np.arange(len(methods))
    w = 0.35

    for idx, sch in enumerate(schemes):
        s = sub[sub["split_scheme"] == sch].set_index("method").reindex(methods)
        axes[0].bar(x + (idx - 0.5) * w, s["mpiw"], width=w, label=sch, alpha=0.88)
        axes[1].bar(x + (idx - 0.5) * w, s["winkler_score"], width=w, label=sch, alpha=0.88)
    for ax, ylabel, title in [
        (axes[0], "Mean Interval Width (kg/m²)", "90% Interval Sharpness (MPIW, lower better)"),
        (axes[1], "Winkler Score (kg/m²)", "90% Winkler Score (lower better)"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=15)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    axes[0].legend()
    fig.tight_layout()
    _save_pair(fig, out_dir, "fig3_interval_sharpness_winkler")


def plot_point_density_sensitivity(
    bin_df: pd.DataFrame,
    thin_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))
    ax = axes[0]
    x = np.arange(len(bin_df))
    ax.bar(x, bin_df["rrmse_pct"], color="#0072B2", alpha=0.85, label="rRMSE (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(bin_df["density_bin"], rotation=20)
    ax.set_xlabel("Natural ALS Point Density Bin (pts/m²)")
    ax.set_ylabel("rRMSE (%)")
    ax.set_title("Natural Multi-Sensor Density Sensitivity")
    for i, r in enumerate(bin_df["rrmse_pct"]):
        ax.text(i, r + 0.6, f"{r:.1f}%", ha="center", va="bottom", fontsize=8.5)

    ax2 = axes[1]
    if len(thin_df) > 0:
        t = thin_df.sort_values("median_density_m2")
        ax2.plot(t["median_density_m2"], t["rrmse_pct"], marker="o", linewidth=2.2, color="#D55E00")
        ax2.set_xscale("log")
        ax2.set_xlabel("Median Thinned Density (pts/m², log scale)")
        ax2.set_ylabel("rRMSE (%)")
        ax2.set_title("Controlled PDAL Pulse Thinning Stress Test")
    else:
        ax2.text(0.5, 0.5, "No .las thinning data", ha="center", va="center", transform=ax2.transAxes)
    fig.tight_layout()
    _save_pair(fig, out_dir, "fig4_point_density_and_thinning")


def plot_geolocation_shift(shift_df: pd.DataFrame, out_dir: Path) -> None:
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    ax = axes[0]
    ax.plot(shift_df["shift_m"], shift_df["median_abs_pct_err"], marker="o", lw=2.2, color="#0072B2", label="Median |error| (%)")
    ax.plot(shift_df["shift_m"], shift_df["p90_abs_pct_err"], marker="s", lw=2.2, color="#D55E00", label="90th pct |error| (%)")
    ax.set_xlabel("Plot-Center Geolocation Error (m)")
    ax.set_ylabel("Relative AGB Error (%)")
    ax.set_title("Biomass Error vs GNSS Shift (6,137 Measured Trees)")
    ax.legend()

    ax2 = axes[1]
    ax2.plot(shift_df["shift_m"], shift_df["mean_tree_exclusion_pct"], marker="^", lw=2.2, color="#009E73")
    ax2.set_xlabel("Plot-Center Geolocation Error (m)")
    ax2.set_ylabel("Original Plot Trees Excluded (%)")
    ax2.set_title("Plot Footprint Overlap Loss (r = 8.92 m)")
    fig.tight_layout()
    _save_pair(fig, out_dir, "fig5_geolocation_misalignment")


def plot_temporal_lag_and_allometry(
    lag_df: pd.DataFrame,
    allo_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    ax = axes[0]
    x = np.arange(len(lag_df))
    ax.bar(x, lag_df["rrmse_pct"], color="#CC79A7", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(lag_df["lag_bin"])
    ax.set_xlabel("|ALS Year − Field Inventory Year|")
    ax.set_ylabel("rRMSE (%)")
    ax.set_title("Temporal-Lag Error Propagation")
    for i, r in enumerate(lag_df["rrmse_pct"]):
        ax.text(i, r + 0.5, f"{r:.1f}%", ha="center", va="bottom", fontsize=8.5)

    ax2 = axes[1]
    if len(allo_df) > 0:
        xa = np.arange(len(allo_df))
        ax2.bar(xa, allo_df["median_allo_cv_pct"], color="#E69F00", alpha=0.88, label="Median CV (%)")
        ax2.plot(xa, allo_df["p90_allo_cv_pct"], color="#000000", marker="o", lw=1.6, label="P90 CV (%)")
        ax2.set_xticks(xa)
        ax2.set_xticklabels(allo_df["forest_type"], rotation=15)
        ax2.set_ylabel("Allometric Disagreement CV (%)")
        ax2.set_title("Allometric Equation Spread (J, Y, C, W)")
        ax2.legend()
    fig.tight_layout()
    _save_pair(fig, out_dir, "fig6_temporal_lag_and_allometry")
