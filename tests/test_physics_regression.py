"""Physics regression tests for turboprofile."""

from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from turboprofile import (
    load_blade_coordinates,
    load_two_column_csv,
    generate_diverse_turbine_blade,
    solve_profile_loss,
)

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "benchmarks", "data"))


def test_t106a_reynolds_lapse_accuracy():
    x, y, geom = load_blade_coordinates(os.path.join(DATA_DIR, "t106a_like.dat"), beta1_deg=37.7)
    pitch = 0.799 * geom["chord"]
    re_pts, y_ref = load_two_column_csv(os.path.join(DATA_DIR, "t106a_loss_re_ref.csv"))
    y_pred = np.array([solve_profile_loss(x, y, geom, pitch, 0.404, Re_c=rv, Tu_pct=4.0)["Y_2d"] for rv in re_pts])
    rel_rmse = float(np.sqrt(np.mean((y_pred - y_ref) ** 2)) / np.mean(y_ref))
    assert rel_rmse < 0.06


def test_ls89_transonic_choking_and_accuracy():
    x, y, geom = load_blade_coordinates(os.path.join(DATA_DIR, "ls89_like.dat"), beta1_deg=0.0)
    pitch = 0.850 * geom["chord"]
    m2_pts, y_ref = load_two_column_csv(os.path.join(DATA_DIR, "ls89_loss_m2_transonic_ref.csv"))
    preds = [solve_profile_loss(x, y, geom, pitch, m2, Re_c=1.0e6, Tu_pct=1.0) for m2 in m2_pts]
    y_pred = np.array([p["Y_2d"] for p in preds])
    rel_rmse = float(np.sqrt(np.mean((y_pred - y_ref) ** 2)) / np.mean(y_ref))
    assert rel_rmse < 0.10
    # Verify inlet Mach freezes once choked (M2 >= 1.0)
    m1_vals = [p["M1"] for p, m2 in zip(preds, m2_pts) if m2 >= 1.0]
    assert max(m1_vals) - min(m1_vals) < 1e-3


def test_semi_inverse_passes_goldstein_singularity_at_low_tu():
    x, y, geom = load_blade_coordinates(os.path.join(DATA_DIR, "t106a_like.dat"), beta1_deg=37.7)
    pitch = 0.799 * geom["chord"]
    res = solve_profile_loss(x, y, geom, pitch, 0.404, Re_c=6.0e4, Tu_pct=0.5)
    assert res["Hk_te"] > 4.2
    assert res["Y_2d"] > 0.04


def test_local_supersonic_pocket_shock_triggers_subsonic_exit():
    x, y, geom = load_blade_coordinates(os.path.join(DATA_DIR, "kiock_rg_like.dat"), beta1_deg=30.0)
    res = solve_profile_loss(x, y, geom, 1.05 * geom["chord"], M2_exit=0.88, Re_c=8.0e5, Tu_pct=2.0)
    assert res["M_peak_ss"] > 1.10
    assert res["Y_pocket_shock"] > 0.002


def test_front_vs_aft_loading_shape_sensitivity():
    x_f, y_f, g_f = generate_diverse_turbine_blade(loading_pos=0.32, x_tmax_frac=0.28)
    x_a, y_a, g_a = generate_diverse_turbine_blade(loading_pos=0.66, x_tmax_frac=0.42)
    r_f = solve_profile_loss(x_f, y_f, g_f, 0.80 * g_f["chord"], 0.45, Re_c=1.6e5, Tu_pct=4.0)
    r_a = solve_profile_loss(x_a, y_a, g_a, 0.80 * g_a["chord"], 0.45, Re_c=1.6e5, Tu_pct=4.0)
    assert r_f["tr_frac"] < r_a["tr_frac"]
    assert r_a["Y_2d"] < 0.75 * r_f["Y_2d"]


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
    for fn in [
        test_t106a_reynolds_lapse_accuracy,
        test_ls89_transonic_choking_and_accuracy,
        test_semi_inverse_passes_goldstein_singularity_at_low_tu,
        test_local_supersonic_pocket_shock_triggers_subsonic_exit,
        test_front_vs_aft_loading_shape_sensitivity,
    ]:
        fn()
        print(f"PASS: {fn.__name__}")
