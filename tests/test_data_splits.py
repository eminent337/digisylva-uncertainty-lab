"""Tests for zero-leakage CV and calibration splitting."""

import numpy as np
import pandas as pd

from digisylva_uq.data import make_loso_splits, make_plot_grouped_splits, split_train_cal


def _synthetic_df() -> pd.DataFrame:
    rows = []
    for site in ["HL", "PN", "WM", "DD", "SD"]:
        for i in range(6):
            for yr in [2015, 2021, 2025]:
                rows.append({"Plot": f"{site}_{i:03d}", "Site": site, "als_year": yr})
    return pd.DataFrame(rows)


def test_plot_grouped_splits_no_plot_leakage() -> None:
    df = _synthetic_df()
    splits = make_plot_grouped_splits(df, n_splits=5, seed=42)
    assert len(splits) == 5
    seen_test = set()
    for tr, te, _ in splits:
        tr_plots = set(df.iloc[tr]["Plot"])
        te_plots = set(df.iloc[te]["Plot"])
        assert tr_plots.isdisjoint(te_plots)
        assert te_plots.isdisjoint(seen_test)
        seen_test |= te_plots
    assert seen_test == set(df["Plot"])


def test_loso_splits_hold_out_full_sites() -> None:
    df = _synthetic_df()
    splits = make_loso_splits(df)
    assert len(splits) == 5
    for tr, te, site in splits:
        assert set(df.iloc[te]["Site"]) == {site}
        assert site not in set(df.iloc[tr]["Site"])


def test_train_cal_split_disjoint_by_plot() -> None:
    df = _synthetic_df()
    groups = df["Plot"].to_numpy()
    train_idx = np.arange(len(df))
    prop_tr, cal = split_train_cal(train_idx, groups, cal_fraction=0.25, seed=7)
    assert set(groups[prop_tr]).isdisjoint(set(groups[cal]))
    assert len(prop_tr) + len(cal) == len(train_idx)
