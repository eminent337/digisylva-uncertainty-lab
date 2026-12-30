"""DigiSylva data loading, feature alignment, and zero-leakage CV splitters."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

# Dominant Maine conifer species codes in DigiSylva (FIA/USDA 4-letter codes).
CONIFER_CODES = frozenset(
    {"PIRU", "TSCA", "ABBA", "PIST", "THOC", "PIGL", "PIRE", "PIMA", "LALA", "PIBA", "JUVI"}
)

DEFAULT_PREDICTORS = (
    "p25",
    "p50",
    "p75",
    "p90",
    "max_height",
    "mean_height",
    "point_density_m2",
)

ALLOMETRIC_SUFFIXES = ("J", "Y", "C", "W")


def _extract_campaigns(columns: list[str]) -> list[str]:
    """Identify all ALS campaign suffixes from ``point_density_m2_<campaign>``."""
    return sorted(
        re.sub(r"^point_density_m2_", "", col)
        for col in columns
        if col.startswith("point_density_m2_")
    )


def summarize_plot_trees(tree_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate tree-level species, forest type, and field year to plot level."""
    t = tree_df.copy()
    t["Plot"] = t["Tree_ID"].astype(str).str.rsplit("_", n=1).str[0]
    t["biomass_num"] = pd.to_numeric(t["Biomass_mean"], errors="coerce").fillna(0.0)
    t["is_conifer"] = t["Species"].astype(str).isin(CONIFER_CODES)

    records = []
    for plot_id, grp in t.groupby("Plot", sort=True):
        live = grp[grp["Snag"].fillna(0).astype(str).isin(["0", "0.0", "False", "false", "N", "n"])]
        sub = live if len(live) > 0 else grp
        total_b = float(sub["biomass_num"].sum())
        conifer_b = float(sub.loc[sub["is_conifer"], "biomass_num"].sum())
        conifer_frac = (conifer_b / total_b) if total_b > 0 else float(sub["is_conifer"].mean())
        if conifer_frac >= 0.70:
            forest_type = "Conifer"
        elif conifer_frac <= 0.30:
            forest_type = "Hardwood"
        else:
            forest_type = "Mixed"
        dom_sp = (
            sub.groupby("Species")["biomass_num"].sum().idxmax()
            if sub["Species"].notna().any()
            else "UNK"
        )
        field_year = int(pd.to_numeric(grp["Year"], errors="coerce").median())
        records.append(
            {
                "Plot": plot_id,
                "field_year": field_year,
                "n_trees_field": int(len(grp)),
                "conifer_frac": round(conifer_frac, 4),
                "forest_type": forest_type,
                "dominant_species": str(dom_sp),
            }
        )
    return pd.DataFrame(records)


def load_digisylva_long(
    plot_csv: str | Path,
    tree_csv: str | Path,
    predictors: tuple[str, ...] | list[str] = DEFAULT_PREDICTORS,
) -> pd.DataFrame:
    """Build a plot x ALS-campaign observation table aligned to annual AGB.

    Returns one row per valid (Plot, campaign) observation with:
    - spatial identifiers (Plot, Site, Easting, Northing, Radus_m, Area_m2)
    - ALS campaign metadata (campaign, als_year, sensor, field_year, lag_years, abs_lag_years)
    - 7 core predictors matching Wei & Hayes (2026) plus extra height/density columns
    - AGB targets (agb_mean, agb_J/Y/C/W, agb_allo_std, agb_allo_cv, volume_W)
    - forest structure metadata (forest_type, conifer_frac, dominant_species)
    """
    plots = pd.read_csv(plot_csv, sep="\t")
    trees = pd.read_csv(tree_csv, sep="\t")
    tree_meta = summarize_plot_trees(trees)
    plots = plots.merge(tree_meta, on="Plot", how="left")
    plots["Site"] = plots["Plot"].astype(str).str.split("_").str[0]

    campaigns = _extract_campaigns(list(plots.columns))
    metric_prefixes = (
        "ground_z",
        "n_points",
        "point_density_m2",
        "mean_height",
        "max_height",
        "p10",
        "p20",
        "p25",
        "p30",
        "p40",
        "p50",
        "p60",
        "p70",
        "p75",
        "p80",
        "p90",
        "frac_le_p50",
        "frac_le_p75",
        "frac_le_p90",
    )

    frames = []
    for camp in campaigns:
        year_str, sensor = camp.split("_", 1)
        als_year = int(year_str)
        agb_mean_col = f"AGB_{year_str}_mean"
        if agb_mean_col not in plots.columns:
            continue

        row_df = pd.DataFrame(
            {
                "Plot": plots["Plot"],
                "Site": plots["Site"],
                "Easting": plots["Easting"],
                "Northing": plots["Northing"],
                "radius_m": plots["Radus_m"],
                "area_m2": plots["Area_m2"],
                "n_trees": plots["N_Trees"],
                "tph": plots["TPH"],
                "campaign": camp,
                "als_year": als_year,
                "sensor": sensor,
                "field_year": plots["field_year"],
                "lag_years": als_year - plots["field_year"],
                "abs_lag_years": (als_year - plots["field_year"]).abs(),
                "forest_type": plots["forest_type"].fillna("Unknown"),
                "conifer_frac": plots["conifer_frac"],
                "dominant_species": plots["dominant_species"].fillna("UNK"),
                "agb_mean": pd.to_numeric(plots[agb_mean_col], errors="coerce"),
                "volume_W": pd.to_numeric(plots.get(f"Volume_{year_str}_W"), errors="coerce"),
            }
        )
        allo_cols = []
        for sfx in ALLOMETRIC_SUFFIXES:
            cname = f"AGB_{year_str}_{sfx}"
            if cname in plots.columns:
                out_col = f"agb_{sfx}"
                row_df[out_col] = pd.to_numeric(plots[cname], errors="coerce")
                allo_cols.append(out_col)
        if allo_cols:
            allo_vals = row_df[allo_cols].to_numpy(dtype=float)
            row_df["agb_allo_std"] = np.nanstd(allo_vals, axis=1, ddof=1)
            row_df["agb_allo_range"] = np.nanmax(allo_vals, axis=1) - np.nanmin(allo_vals, axis=1)
            mean_vals = row_df["agb_mean"].to_numpy(dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                row_df["agb_allo_cv"] = np.where(
                    mean_vals > 0, row_df["agb_allo_std"] / mean_vals, np.nan
                )

        for mp in metric_prefixes:
            col = f"{mp}_{camp}"
            if col in plots.columns:
                row_df[mp] = pd.to_numeric(plots[col], errors="coerce")

        frames.append(row_df)

    long_df = pd.concat(frames, ignore_index=True)
    req_cols = list(predictors) + ["agb_mean"]
    long_df = long_df.dropna(subset=req_cols).reset_index(drop=True)
    return long_df


def make_plot_grouped_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Return zero-leakage plot-grouped k-fold splits.

    Shuffles unique plot IDs deterministically before assigning folds so no
    single plot ever appears in both train and test.
    """
    unique_plots = df["Plot"].astype(str).unique()
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_plots)
    rank_map = {p: i for i, p in enumerate(shuffled)}
    groups = df["Plot"].astype(str).map(rank_map).to_numpy()
    gkf = GroupKFold(n_splits=n_splits)
    return [
        (train_idx, test_idx, f"fold_{i + 1}")
        for i, (train_idx, test_idx) in enumerate(gkf.split(df, groups=groups))
    ]


def make_loso_splits(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Return Leave-One-Site-Out splits across all unique forest sites."""
    sites = sorted(df["Site"].astype(str).unique())
    splits = []
    for site in sites:
        test_mask = df["Site"].astype(str).to_numpy() == site
        test_idx = np.flatnonzero(test_mask)
        train_idx = np.flatnonzero(~test_mask)
        if len(test_idx) > 0 and len(train_idx) > 0:
            splits.append((train_idx, test_idx, site))
    return splits


def split_train_cal(
    train_idx: np.ndarray,
    groups: np.ndarray,
    cal_fraction: float = 0.25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Partition training indices into proper-train and calibration sets by group."""
    sub_groups = groups[train_idx]
    gss = GroupShuffleSplit(n_splits=1, test_size=cal_fraction, random_state=seed)
    rel_tr, rel_cal = next(gss.split(train_idx, groups=sub_groups))
    return train_idx[rel_tr], train_idx[rel_cal]
