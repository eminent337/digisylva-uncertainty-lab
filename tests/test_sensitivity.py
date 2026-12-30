"""Tests for regression metrics and geolocation shift sanity checks."""

import numpy as np
import pandas as pd

from digisylva_uq.baseline import regression_metrics
from digisylva_uq.sensitivity import geolocation_shift_stress_test


def test_regression_metrics_exact_fit() -> None:
    y = np.array([5.0, 10.0, 15.0, 20.0])
    m = regression_metrics(y, y)
    assert m["r2"] == 1.0
    assert m["rmse"] == 0.0
    assert m["rrmse_pct"] == 0.0
    assert m["bias"] == 0.0


def test_geolocation_shift_zero_is_zero_error(tmp_path) -> None:
    plot_csv = tmp_path / "plots.csv"
    tree_csv = tmp_path / "trees.csv"
    pd.DataFrame({"Plot": ["HL_001"], "Area_m2": [250.0]}).to_csv(plot_csv, sep="\t", index=False)
    pd.DataFrame(
        {
            "Tree_ID": ["HL_001_01", "HL_001_02", "HL_001_03"],
            "Azimuth": [0.0, 120.0, 240.0],
            "Distance": [2.0, 7.5, 8.6],
            "Biomass_mean": [100.0, 200.0, 150.0],
        }
    ).to_csv(tree_csv, sep="\t", index=False)

    res = geolocation_shift_stress_test(
        tree_csv, plot_csv, shift_radii_m=[0.0, 3.0, 8.0], n_directions=8, plot_radius_m=8.92
    )
    r0 = res[res["shift_m"] == 0.0].iloc[0]
    r8 = res[res["shift_m"] == 8.0].iloc[0]
    assert r0["rmse_agb_loss"] == 0.0
    assert r0["mean_tree_exclusion_pct"] == 0.0
    assert r8["mean_tree_exclusion_pct"] > 0.0
    assert r8["rmse_agb_loss"] > 0.0
