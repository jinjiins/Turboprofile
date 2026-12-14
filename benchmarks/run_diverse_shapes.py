"""6-Archetype Diverse Turbine Geometry Benchmark."""

from __future__ import annotations

import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from turboprofile import (
    generate_diverse_turbine_blade,
    compute_throat_width,
    solve_profile_loss,
    kacker_okapuu_2d_loss,
)

BENCHMARKS = [
    {"name": "1. Front-Loaded LPT", "short": "Front-LPT", "chord": 0.100, "beta1": 37.7, "beta2": -63.2, "t_max_c": 0.16, "t_te_c": 0.020, "loading_pos": 0.32, "x_tmax_frac": 0.28, "tc": 0.80, "M2": 0.45, "Re": 1.6e5, "Tu": 4.0},
    {"name": "2. Aft-Loaded LPT", "short": "Aft-LPT", "chord": 0.100, "beta1": 37.7, "beta2": -63.2, "t_max_c": 0.16, "t_te_c": 0.020, "loading_pos": 0.66, "x_tmax_frac": 0.42, "tc": 0.80, "M2": 0.45, "Re": 1.6e5, "Tu": 4.0},
    {"name": "3. Impulse Rotor (105 deg)", "short": "Impulse", "chord": 0.080, "beta1": 50.0, "beta2": -55.0, "t_max_c": 0.22, "t_te_c": 0.024, "loading_pos": 0.48, "x_tmax_frac": 0.36, "tc": 0.72, "M2": 0.55, "Re": 5.0e5, "Tu": 3.0},
    {"name": "4. Cooled Thick-TE HPT", "short": "Cooled-HPT", "chord": 0.068, "beta1": 0.0, "beta2": -72.0, "t_max_c": 0.25, "t_te_c": 0.045, "loading_pos": 0.56, "x_tmax_frac": 0.34, "tc": 0.82, "M2": 0.80, "Re": 1.0e6, "Tu": 5.0},
    {"name": "5. Thin LPT Tip Section", "short": "Thin-Tip", "chord": 0.090, "beta1": -10.0, "beta2": -58.0, "t_max_c": 0.09, "t_te_c": 0.012, "loading_pos": 0.52, "x_tmax_frac": 0.38, "tc": 1.02, "M2": 0.75, "Re": 4.0e5, "Tu": 2.5},
    {"name": "6. Ultra-High-Lift LPT", "short": "UHL-LPT", "chord": 0.100, "beta1": 37.7, "beta2": -63.2, "t_max_c": 0.14, "t_te_c": 0.018, "loading_pos": 0.62, "x_tmax_frac": 0.40, "tc": 1.05, "M2": 0.40, "Re": 1.2e5, "Tu": 2.0},
]


def main():
    parser = argparse.ArgumentParser(description="Run 6-shape diverse turbine geometry benchmark.")
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "results"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    results = []
    print(f"{'Archetype':<25} | {'t/c':>4} | {'t_te/w':>6} | {'Peak':>4} | {'Tr':>4} | {'Hk_TE':>5} | {'Y_2D(Phys)':>10} | {'Y_2D(KO)':>8}")
    print("-" * 86)
    for b in BENCHMARKS:
        x, y, geom = generate_diverse_turbine_blade(
            chord=b["chord"], beta1_deg=b["beta1"], beta2_deg=b["beta2"],
            t_max_c=b["t_max_c"], t_te_c=b["t_te_c"],
            loading_pos=b["loading_pos"], x_tmax_frac=b["x_tmax_frac"],
        )
        pitch = b["tc"] * geom["chord"]
        throat = compute_throat_width(geom, pitch)
        res = solve_profile_loss(x, y, geom, pitch, b["M2"], Re_c=b["Re"], Tu_pct=b["Tu"], return_diagnostics=True)
        ko = kacker_okapuu_2d_loss(geom, pitch, b["M2"], Re_c=b["Re"])["Y_2d"]
        print(f"{b['name']:<25} | {b['tc']:4.2f} | {geom['t_te']/throat:6.3f} | {res['s_peak_frac']:4.2f} | {res['tr_frac']:4.2f} | {res['Hk_te']:5.2f} | {res['Y_2d']:10.4f} | {ko:8.4f}")
        results.append({"cfg": b, "res": res, "ko": ko})

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    x_pos = np.arange(len(results))
    w_b = 0.36
    y_phys = [r["res"]["Y_2d"] for r in results]
    y_ko = [r["ko"] for r in results]
    ax.bar(x_pos - w_b / 2, y_phys, width=w_b, color="#2ca02c", label=r"turboprofile (3-Eq RDT + $C_	au$ + Semi-Inv)")
    ax.bar(x_pos + w_b / 2, y_ko, width=w_b, color="#1f77b4", alpha=0.85, label="1D Kacker-Okapuu (1982)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([r["cfg"]["short"] for r in results])
    ax.set_ylabel(r"2D Total Pressure Loss $Y_{2D}$")
    ax.set_title("Diverse 6-Geometry Turbine Blade Benchmark")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.35)
    fig.tight_layout()
    out_png = os.path.join(args.out_dir, "diverse_shapes_benchmark.png")
    fig.savefig(out_png, dpi=150)
    print(f"Saved figure to: {out_png}")


if __name__ == "__main__":
    main()
