"""4-Case Cascade Validation Runner (T106A LPT, LS89 HPT, Kiock Rotor, Off-Design Incidence)."""

from __future__ import annotations

import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Allow running directly without pip install -e .
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from turboprofile import (
    load_blade_coordinates,
    load_two_column_csv,
    solve_profile_loss,
    kacker_okapuu_2d_loss,
)


def main():
    parser = argparse.ArgumentParser(description="Validate turboprofile against 4 turbine cascade benchmarks.")
    parser.add_argument("--data-dir", default=os.path.join(REPO_ROOT, "benchmarks", "data"))
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "results"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    fig, axes = plt.subplots(4, 3, figsize=(16.5, 17.2), dpi=150)

    # Case 1: T106A-like LPT Re_c Sweep
    x1, y1, g1 = load_blade_coordinates(os.path.join(args.data_dir, "t106a_like.dat"), beta1_deg=37.7)
    p1 = 0.799 * g1["chord"]
    xcp1, cp_ref1 = load_two_column_csv(os.path.join(args.data_dir, "t106a_cp_ref.csv"))
    re_pts, y_ref1 = load_two_column_csv(os.path.join(args.data_dir, "t106a_loss_re_ref.csv"))
    d1 = solve_profile_loss(x1, y1, g1, p1, 0.404, Re_c=1.6e5, Tu_pct=4.0, return_diagnostics=True)
    cp_rmse1 = float(np.sqrt(np.mean((np.interp(xcp1, d1["x_ss_ax"], d1["Cp_ss"]) - cp_ref1) ** 2)))
    y1_new = [solve_profile_loss(x1, y1, g1, p1, 0.404, Re_c=rv, Tu_pct=4.0)["Y_2d"] for rv in re_pts]
    y1_ko = [kacker_okapuu_2d_loss(g1, p1, 0.404, Re_c=rv)["Y_2d"] for rv in re_pts]
    rmse1 = float(np.sqrt(np.mean((np.array(y1_new) - y_ref1) ** 2)))
    print(f"[Case 1: T106A LPT]     Cp RMSE={cp_rmse1:.4f} | Loss RMSE={rmse1:.5f} ({100*rmse1/np.mean(y_ref1):.1f}%)")

    axes[0, 0].plot(d1["x_ss_ax"], d1["Cp_ss"], "b-", lw=2.0, label="Model SS")
    axes[0, 0].plot(d1["x_ps_ax"], d1["Cp_ps"], "r--", lw=1.4, label="Model PS")
    axes[0, 0].scatter(xcp1, cp_ref1, color="k", s=24, zorder=5, label=f"Ref SS ({cp_rmse1:.3f})")
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_title("1. T106A-like LPT — Stage 1: $C_p$")
    axes[0, 0].legend(loc="lower left", fontsize=8); axes[0, 0].grid(alpha=0.35)

    ax_r = axes[0, 1].twinx()
    axes[0, 1].plot(d1["s_ss_norm"], d1["theta_ss_c_arr"] * 1e3, "b-", lw=2.0, label=r"$	heta/c 	imes 10^3$")
    ax_r.plot(d1["s_ss_norm"], d1["Hk_ss_arr"], "r--", lw=1.8, label="$H_k(s)$")
    axes[0, 1].axvline(d1["tr_frac"], color="g", ls="-.", lw=1.5, label=f"Tr={d1['tr_frac']:.2f} ({d1['tr_mode']})")
    axes[0, 1].set_title(f"1. T106A — Stage 2: 3-Eq BL ($H_{{k,TE}}={d1['Hk_te']:.2f}$)")
    axes[0, 1].legend(loc="upper left", fontsize=7.8); axes[0, 1].grid(alpha=0.35)

    axes[0, 2].scatter(re_pts / 1e5, y_ref1, color="k", s=34, zorder=6, label="Benchmark Ref.")
    axes[0, 2].plot(re_pts / 1e5, y1_new, "D-", color="#d62728", lw=2.1, label=f"turboprofile ({rmse1:.4f})")
    axes[0, 2].plot(re_pts / 1e5, y1_ko, "^:", color="#1f77b4", lw=1.5, label="Kacker-Okapuu")
    axes[0, 2].set_title("1. T106A — Stage 3: $Y_{2D}(Re_c)$")
    axes[0, 2].legend(loc="upper right", fontsize=8); axes[0, 2].grid(alpha=0.35)

    # Case 2: LS89-like HPT NGV M2 Sweep
    x2, y2, g2 = load_blade_coordinates(os.path.join(args.data_dir, "ls89_like.dat"), beta1_deg=0.0)
    p2 = 0.850 * g2["chord"]
    xm2, mis_ref2 = load_two_column_csv(os.path.join(args.data_dir, "ls89_mis_ref.csv"))
    m2_pts, y_ref2 = load_two_column_csv(os.path.join(args.data_dir, "ls89_loss_m2_transonic_ref.csv"))
    d2 = solve_profile_loss(x2, y2, g2, p2, 0.78, Re_c=1.0e6, Tu_pct=1.0, return_diagnostics=True)
    mis_rmse2 = float(np.sqrt(np.mean((np.interp(xm2, d2["x_ss_ax"], d2["Mis_ss"]) - mis_ref2) ** 2)))
    y2_new = [solve_profile_loss(x2, y2, g2, p2, m2, Re_c=1.0e6, Tu_pct=1.0)["Y_2d"] for m2 in m2_pts]
    y2_ko = [kacker_okapuu_2d_loss(g2, p2, m2, Re_c=1.0e6)["Y_2d"] for m2 in m2_pts]
    rmse2 = float(np.sqrt(np.mean((np.array(y2_new) - y_ref2) ** 2)))
    print(f"[Case 2: LS89 HPT]      Mis RMSE={mis_rmse2:.4f} | Loss RMSE={rmse2:.5f} ({100*rmse2/np.mean(y_ref2):.1f}%)")

    axes[1, 0].plot(d2["x_ss_ax"], d2["Mis_ss"], "b-", lw=2.0, label="Model SS")
    axes[1, 0].plot(d2["x_ps_ax"], d2["Mis_ps"], "r--", lw=1.4, label="Model PS")
    axes[1, 0].scatter(xm2, mis_ref2, color="k", s=24, zorder=5, label=f"Ref SS ({mis_rmse2:.3f})")
    axes[1, 0].set_title("2. LS89-like HPT — Stage 1: $M_{is}$")
    axes[1, 0].legend(loc="lower right", fontsize=8); axes[1, 0].grid(alpha=0.35)

    ax_r2 = axes[1, 1].twinx()
    axes[1, 1].plot(d2["s_ss_norm"], d2["theta_ss_c_arr"] * 1e3, "b-", lw=2.0)
    ax_r2.plot(d2["s_ss_norm"], d2["Hk_ss_arr"], "r--", lw=1.8)
    axes[1, 1].axvline(d2["tr_frac"], color="g", ls="-.", lw=1.5, label=f"Tr={d2['tr_frac']:.2f} ({d2['tr_mode']})")
    axes[1, 1].set_title(f"2. LS89 — Stage 2: 3-Eq BL ($H_{{k,TE}}={d2['Hk_te']:.2f}$)")
    axes[1, 1].legend(loc="upper left", fontsize=8); axes[1, 1].grid(alpha=0.35)

    axes[1, 2].scatter(m2_pts, y_ref2, color="k", s=34, zorder=6, label="Benchmark Ref.")
    axes[1, 2].plot(m2_pts, y2_new, "D-", color="#d62728", lw=2.1, label=f"turboprofile ({rmse2:.4f})")
    axes[1, 2].plot(m2_pts, y2_ko, "^:", color="#1f77b4", lw=1.5, label="Kacker-Okapuu")
    axes[1, 2].axvline(1.0, color="k", ls="--", lw=1.0, alpha=0.6)
    axes[1, 2].set_title("2. LS89 — Stage 3: $Y_{2D}(M_2)$")
    axes[1, 2].legend(loc="upper left", fontsize=8); axes[1, 2].grid(alpha=0.35)

    # Case 3: Kiock RG-like Rotor t/c Sweep
    x3, y3, g3 = load_blade_coordinates(os.path.join(args.data_dir, "kiock_rg_like.dat"), beta1_deg=30.0)
    xm3, mis_ref3 = load_two_column_csv(os.path.join(args.data_dir, "kiock_mis_ref.csv"))
    tc_pts, y_ref3 = load_two_column_csv(os.path.join(args.data_dir, "kiock_loss_tc_ref.csv"))
    d3 = solve_profile_loss(x3, y3, g3, 0.75 * g3["chord"], 0.78, Re_c=8.0e5, Tu_pct=2.0, return_diagnostics=True)
    mis_rmse3 = float(np.sqrt(np.mean((np.interp(xm3, d3["x_ss_ax"], d3["Mis_ss"]) - mis_ref3) ** 2)))
    y3_new = [solve_profile_loss(x3, y3, g3, tc * g3["chord"], 0.78, Re_c=8.0e5, Tu_pct=2.0)["Y_2d"] for tc in tc_pts]
    y3_ko = [kacker_okapuu_2d_loss(g3, tc * g3["chord"], 0.78, Re_c=8.0e5)["Y_2d"] for tc in tc_pts]
    rmse3 = float(np.sqrt(np.mean((np.array(y3_new) - y_ref3) ** 2)))
    print(f"[Case 3: Kiock Rotor]   Mis RMSE={mis_rmse3:.4f} | Loss RMSE={rmse3:.5f} ({100*rmse3/np.mean(y_ref3):.1f}%)")

    axes[2, 0].plot(d3["x_ss_ax"], d3["Mis_ss"], "b-", lw=2.0, label="Model SS")
    axes[2, 0].plot(d3["x_ps_ax"], d3["Mis_ps"], "r--", lw=1.4, label="Model PS")
    axes[2, 0].scatter(xm3, mis_ref3, color="k", s=24, zorder=5, label=f"Ref SS ({mis_rmse3:.3f})")
    axes[2, 0].set_title("3. Kiock Rotor — Stage 1: $M_{is}$")
    axes[2, 0].legend(loc="lower right", fontsize=8); axes[2, 0].grid(alpha=0.35)

    ax_r3 = axes[2, 1].twinx()
    axes[2, 1].plot(d3["s_ss_norm"], d3["theta_ss_c_arr"] * 1e3, "b-", lw=2.0)
    ax_r3.plot(d3["s_ss_norm"], d3["Hk_ss_arr"], "r--", lw=1.8)
    axes[2, 1].axvline(d3["tr_frac"], color="g", ls="-.", lw=1.5, label=f"Tr={d3['tr_frac']:.2f} ({d3['tr_mode']})")
    axes[2, 1].set_title(f"3. Kiock — Stage 2: 3-Eq BL ($H_{{k,TE}}={d3['Hk_te']:.2f}$)")
    axes[2, 1].legend(loc="upper left", fontsize=8); axes[2, 1].grid(alpha=0.35)

    axes[2, 2].scatter(tc_pts, y_ref3, color="k", s=34, zorder=6, label="Benchmark Ref.")
    axes[2, 2].plot(tc_pts, y3_new, "D-", color="#d62728", lw=2.1, label=f"turboprofile ({rmse3:.4f})")
    axes[2, 2].plot(tc_pts, y3_ko, "^:", color="#1f77b4", lw=1.5, label="Kacker-Okapuu")
    axes[2, 2].set_title("3. Kiock — Stage 3: $Y_{2D}(t/c)$")
    axes[2, 2].legend(loc="upper right", fontsize=8); axes[2, 2].grid(alpha=0.35)

    # Case 4: Off-Design Incidence Bucket
    inc_pts, y_ref4 = load_two_column_csv(os.path.join(args.data_dir, "t106a_loss_inc_ref.csv"))
    y4_new = []
    for inc in inc_pts:
        g_inc = dict(g1)
        g_inc["beta1_deg"] = 37.7 + float(inc)
        y4_new.append(solve_profile_loss(x1, y1, g_inc, p1, 0.404, Re_c=1.6e5, Tu_pct=4.0)["Y_2d"])
    rmse4 = float(np.sqrt(np.mean((np.array(y4_new) - y_ref4) ** 2)))
    print(f"[Case 4: Off-Design]    Loss RMSE={rmse4:.5f} ({100*rmse4/np.mean(y_ref4):.1f}%)")

    g_p15 = dict(g1); g_p15["beta1_deg"] = 37.7 + 15.0
    d4_p15 = solve_profile_loss(x1, y1, g_p15, p1, 0.404, Re_c=1.6e5, Tu_pct=4.0, return_diagnostics=True)
    axes[3, 0].plot(d1["x_ss_ax"], d1["Cp_ss"], "b-", lw=2.0, label="Design ($i=0^\circ$)")
    axes[3, 0].plot(d4_p15["x_ss_ax"], d4_p15["Cp_ss"], "-.", color="#9467bd", lw=1.8, label="Off-Design ($i=+15^\circ$)")
    axes[3, 0].invert_yaxis(); axes[3, 0].set_title("4. Off-Design — Stage 1: $C_p$")
    axes[3, 0].legend(loc="lower left", fontsize=8); axes[3, 0].grid(alpha=0.35)

    axes[3, 1].plot(d1["s_ss_norm"], d1["theta_ss_c_arr"] * 1e3, "b-", lw=2.0, label="Design")
    axes[3, 1].plot(d4_p15["s_ss_norm"], d4_p15["theta_ss_c_arr"] * 1e3, "-.", color="#9467bd", lw=1.8, label="$i=+15^\circ$")
    axes[3, 1].set_title("4. Off-Design — Stage 2: $\theta/c$")
    axes[3, 1].legend(loc="upper left", fontsize=8); axes[3, 1].grid(alpha=0.35)

    axes[3, 2].scatter(inc_pts, y_ref4, color="k", s=34, zorder=6, label="Benchmark Ref.")
    axes[3, 2].plot(inc_pts, y4_new, "D-", color="#d62728", lw=2.1, label=f"turboprofile ({rmse4:.4f})")
    axes[3, 2].set_title("4. Off-Design — Stage 3: $Y_{2D}(i)$")
    axes[3, 2].legend(loc="upper left", fontsize=8); axes[3, 2].grid(alpha=0.35)

    fig.tight_layout()
    out_png = os.path.join(args.out_dir, "validation_report.png")
    fig.savefig(out_png, dpi=150)
    print(f"Saved validation figure to: {out_png}")


if __name__ == "__main__":
    main()
