"""Blade coordinate loading, parametric blade generation, and geometric metrics."""

from __future__ import annotations

import re
import numpy as np


def load_blade_coordinates(
    filepath: str,
    beta1_deg: float,
    beta2_metal_deg: float = -60.0,
    t_te_override: float | None = None,
    n_resample: int | None = 135,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Parse external 2D turbine blade coordinates (.dat / .csv) into a CCW panel loop."""
    pts = []
    num_re = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?$")
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith(("#", "%", "//", "TITLE", "VARIABLES", "ZONE")):
                continue
            tokens = [tok for tok in re.split(r"[\s,;]+", s) if tok]
            if len(tokens) >= 2 and num_re.match(tokens[0]) and num_re.match(tokens[1]):
                pts.append(
                    (
                        float(tokens[0].replace("D", "E").replace("d", "e")),
                        float(tokens[1].replace("D", "E").replace("d", "e")),
                    )
                )

    if len(pts) < 20:
        raise ValueError(f"Expected at least 20 coordinate pairs in {filepath}, got {len(pts)}.")

    arr = np.asarray(pts, dtype=float)
    diffs = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
    arr = arr[np.concatenate([[True], diffs > 1e-10])]
    if np.hypot(arr[0, 0] - arr[-1, 0], arr[0, 1] - arr[-1, 1]) < 1e-9:
        arr = arr[:-1]

    x, y = arr[:, 0], arr[:, 1]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if area < 0:
        x, y = x[::-1].copy(), y[::-1].copy()

    le_idx = int(np.argmin(x))
    x = np.roll(x, -le_idx)
    y = np.roll(y, -le_idx)

    if n_resample is not None and (len(x) > 220 or len(x) < 80):
        x_cl, y_cl = np.append(x, x[0]), np.append(y, y[0])
        s_raw = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x_cl), np.diff(y_cl)))])
        s_new = np.linspace(0.0, s_raw[-1], n_resample + 1)[:-1]
        x, y = np.interp(s_new, s_raw, x_cl), np.interp(s_new, s_raw, y_cl)

    N = len(x)
    dist_from_le = np.hypot(x - x[0], y - y[0])
    te_idx = int(np.argmax(dist_from_le))

    x_ps, y_ps = x[: te_idx + 1], y[: te_idx + 1]
    x_ss = np.concatenate([[x[0]], x[N - 1 : te_idx - 1 : -1]])
    y_ss = np.concatenate([[y[0]], y[N - 1 : te_idx - 1 : -1]])

    axial_chord = float(np.max(x) - np.min(x))
    chord = float(dist_from_le[te_idx])

    dx_sp = x_ss[5:-5, None] - x_ps[None, 5:-5]
    dy_sp = y_ss[5:-5, None] - y_ps[None, 5:-5]
    t_max_c = float(np.clip(np.max(np.min(np.hypot(dx_sp, dy_sp), axis=1)) / chord, 0.08, 0.30))

    ds_loop = np.hypot(np.roll(x, -1) - x, np.roll(y, -1) - y)
    target_te_offset = 0.035 * chord

    idx_ps_te, acc = te_idx, 0.0
    while acc < target_te_offset and idx_ps_te > 5:
        idx_ps_te -= 1
        acc += ds_loop[idx_ps_te]

    idx_ss_te, acc = te_idx, 0.0
    while acc < target_te_offset and idx_ss_te < N - 5:
        acc += ds_loop[idx_ss_te]
        idx_ss_te += 1

    if t_te_override is not None:
        t_te = float(t_te_override)
    else:
        ps_rear = slice(max(0, len(x_ps) - 15), len(x_ps))
        t_te_est = float(np.min(np.hypot(x_ps[ps_rear] - x[idx_ss_te], y_ps[ps_rear] - y[idx_ss_te])))
        t_te = float(np.clip(t_te_est, 0.012 * chord, 0.06 * chord))

    return x, y, {
        "chord": chord,
        "axial_chord": axial_chord,
        "beta1_deg": float(beta1_deg),
        "beta2_metal_deg": float(beta2_metal_deg),
        "t_max_c": t_max_c,
        "t_te": t_te,
        "x_ss": x_ss,
        "y_ss": y_ss,
        "x_ps": x_ps,
        "y_ps": y_ps,
        "idx_ps_te": idx_ps_te,
        "idx_ss_te": idx_ss_te,
    }


def load_two_column_csv(filepath: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a two-column numeric CSV/whitespace file (ignoring comment/header lines)."""
    xs, ys = [], []
    num_re = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?$")
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith(("#", "%", "//")):
                continue
            toks = [t for t in re.split(r"[\s,;]+", s) if t]
            if len(toks) >= 2 and num_re.match(toks[0]) and num_re.match(toks[1]):
                xs.append(float(toks[0]))
                ys.append(float(toks[1]))
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def generate_diverse_turbine_blade(
    chord: float = 0.10,
    beta1_deg: float = 35.0,
    beta2_deg: float = -63.0,
    t_max_c: float = 0.16,
    t_te_c: float = 0.020,
    loading_pos: float = 0.50,
    x_tmax_frac: float = 0.35,
    n_side: int = 65,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Generate a smooth closed 2D turbine blade (CCW loop) with controllable loading peak."""
    u = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n_side)))
    b1 = np.deg2rad(beta1_deg)
    b2 = np.deg2rad(beta2_deg)

    p_warp = float(np.clip((loading_pos / 0.50) ** 1.75, 0.48, 2.2))
    s_turn = u**p_warp
    tan_beta = np.tan(b1) + (np.tan(b2) - np.tan(b1)) * (3.0 * s_turn**2 - 2.0 * s_turn**3)

    x_ax = u.copy()
    y_cam = np.zeros_like(x_ax)
    for i in range(1, len(x_ax)):
        y_cam[i] = y_cam[i - 1] + 0.5 * (tan_beta[i - 1] + tan_beta[i]) * (x_ax[i] - x_ax[i - 1])

    raw_chord = float(np.hypot(x_ax[-1] - x_ax[0], y_cam[-1] - y_cam[0]))
    scale = chord / max(raw_chord, 1e-8)
    x_cam = x_ax * scale
    y_cam = y_cam * scale
    axial_chord = float(x_cam[-1] - x_cam[0])

    dx_c = np.gradient(x_cam)
    dy_c = np.gradient(y_cam)
    ds_c = np.hypot(dx_c, dy_c)
    nx_c = -dy_c / np.maximum(ds_c, 1e-12)
    ny_c = +dx_c / np.maximum(ds_c, 1e-12)

    u_pk = float(np.clip(x_tmax_frac, 0.22, 0.52))
    q_exp = max(0.45, 0.5 * (1.0 / u_pk - 1.0))
    raw_prof = np.sqrt(np.maximum(u, 0.0)) * ((1.0 - u) ** q_exp)
    raw_prof /= max(float(np.max(raw_prof)), 1e-8)

    t_te = t_te_c * chord
    t_max = t_max_c * chord
    half_t = 0.5 * ((t_max - 0.5 * t_te) * raw_prof + t_te * (u**0.65))
    half_t[0] = 0.0
    half_t[-1] = 0.5 * t_te

    x_ss = x_cam + half_t * nx_c
    y_ss = y_cam + half_t * ny_c
    x_ps = x_cam - half_t * nx_c
    y_ps = y_cam - half_t * ny_c

    te_cx, te_cy = x_cam[-1], y_cam[-1]
    te_r = 0.5 * t_te
    ang_ps = np.arctan2(y_ps[-1] - te_cy, x_ps[-1] - te_cx)
    ang_ss = np.arctan2(y_ss[-1] - te_cy, x_ss[-1] - te_cx)
    d_ang = (ang_ss - ang_ps) % (2.0 * np.pi)
    if d_ang > np.pi:
        d_ang -= 2.0 * np.pi
    te_angles = ang_ps + np.linspace(0.0, d_ang, 8)[1:-1]
    x_te_arc = te_cx + te_r * np.cos(te_angles)
    y_te_arc = te_cy + te_r * np.sin(te_angles)

    x = np.concatenate([x_ps, x_te_arc, x_ss[::-1][:-1]])
    y = np.concatenate([y_ps, y_te_arc, y_ss[::-1][:-1]])

    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if area < 0:
        x, y = x[::-1].copy(), y[::-1].copy()

    N = len(x)
    idx_ps_te = n_side - 2
    idx_ss_te = n_side + len(x_te_arc) + 1
    if idx_ss_te >= N:
        idx_ss_te = N - 2

    geom_info = {
        "chord": chord,
        "axial_chord": axial_chord,
        "beta1_deg": float(beta1_deg),
        "beta2_metal_deg": float(beta2_deg),
        "t_max_c": float(t_max_c),
        "t_te": float(t_te),
        "x_ss": x_ss,
        "y_ss": y_ss,
        "x_ps": x_ps,
        "y_ps": y_ps,
        "idx_ps_te": idx_ps_te,
        "idx_ss_te": idx_ss_te,
    }
    return x, y, geom_info


def compute_throat_width(geom_info: dict, pitch: float) -> float:
    """Compute geometric throat width w between adjacent blades."""
    x_ss, y_ss = geom_info["x_ss"], geom_info["y_ss"]
    x_ps, y_ps = geom_info["x_ps"], geom_info["y_ps"]
    ss_rear = slice(len(x_ss) // 3, len(x_ss))
    ps_rear = slice(len(x_ps) // 2, len(x_ps))
    dx = x_ss[ss_rear, None] - x_ps[None, ps_rear]
    dy = y_ss[ss_rear, None] - (y_ps[None, ps_rear] + pitch)
    return float(np.min(np.hypot(dx, dy)))


def compute_uncovered_turning_deg(geom_info: dict) -> float:
    """Estimate uncovered suction-side turning angle epsilon [deg] over the rear 25%."""
    x_ss, y_ss = geom_info["x_ss"], geom_info["y_ss"]
    n = len(x_ss)
    i_th = max(2, int(0.72 * (n - 1)))
    i_te = n - 2
    ang_th = np.rad2deg(np.arctan2(y_ss[i_th + 1] - y_ss[i_th - 1], x_ss[i_th + 1] - x_ss[i_th - 1]))
    ang_te = np.rad2deg(np.arctan2(y_ss[i_te] - y_ss[i_te - 2], x_ss[i_te] - x_ss[i_te - 2]))
    return float(np.clip(abs(ang_th - ang_te), 2.0, 28.0))
