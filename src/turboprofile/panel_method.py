"""2D periodic Martensen surface-vorticity panel solver with Lighthill surface blowing."""

from __future__ import annotations

import numpy as np


def solve_periodic_panel_with_blowing(
    x: np.ndarray,
    y: np.ndarray,
    geom_info: dict,
    pitch: float,
    sigma: np.ndarray | None = None,
    V1_mag: float = 1.0,
) -> dict:
    """
    2D periodic Martensen surface-vorticity panel solver with optional Lighthill
    surface transpiration source distribution sigma[j] = v_n[j] (normal blowing).
    """
    N = len(x)
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)

    dx = x_next - x
    dy = y_next - y
    ds = np.hypot(dx, dy)
    tx = dx / ds
    ty = dy / ds

    xm = 0.5 * (x + x_next)
    ym = 0.5 * (y + y_next)

    theta = np.arctan2(dy, dx)
    dtheta = np.angle(np.exp(1j * (np.roll(theta, -1) - np.roll(theta, 1)))) * 0.5

    Xi = (2.0 * np.pi / pitch) * (xm[:, None] - xm[None, :])
    Eta = (2.0 * np.pi / pitch) * (ym[:, None] - ym[None, :])

    abs_Xi = np.abs(Xi)
    denom = np.cosh(np.minimum(abs_Xi, 50.0)) - np.cos(Eta)
    np.fill_diagonal(denom, 1.0)

    u_v = np.where(abs_Xi > 35.0, 0.0, -(1.0 / (2.0 * pitch)) * np.sin(Eta) / denom)
    v_v = np.where(
        abs_Xi > 35.0,
        np.sign(Xi) / (2.0 * pitch),
        +(1.0 / (2.0 * pitch)) * np.sinh(np.clip(Xi, -50.0, 50.0)) / denom,
    )

    K_v = (u_v * tx[:, None] + v_v * ty[:, None]) * ds[None, :]
    np.fill_diagonal(K_v, -dtheta / (4.0 * np.pi))

    A = K_v + (ty[:, None] / (2.0 * pitch)) * ds[None, :]
    np.fill_diagonal(A, np.diag(A) - 0.5)

    b1 = np.deg2rad(geom_info["beta1_deg"])
    V1x = V1_mag * np.cos(b1)
    V1y = V1_mag * np.sin(b1)
    rhs = -(V1x * tx + V1y * ty)

    Q_blow = 0.0
    if sigma is not None and np.any(np.abs(sigma) > 0.0):
        u_s = +v_v
        v_s = -u_v
        K_s = (u_s * tx[:, None] + v_s * ty[:, None]) * ds[None, :]
        np.fill_diagonal(K_s, 0.0)
        K_s_shift = K_s + (tx[:, None] / (2.0 * pitch)) * ds[None, :]
        rhs = rhs - (K_s_shift @ sigma)
        Q_blow = float(np.sum(sigma * ds))

    k_ps = geom_info["idx_ps_te"]
    k_ss = geom_info["idx_ss_te"]

    kutta_row = np.zeros((1, N))
    kutta_row[0, k_ps] = 1.0
    kutta_row[0, k_ss] = 1.0

    A_aug = np.vstack([A, kutta_row * 10.0])
    rhs_aug = np.concatenate([rhs, [0.0]])
    gamma_sol, *_ = np.linalg.lstsq(A_aug, rhs_aug, rcond=None)

    Gamma = float(np.sum(gamma_sol * ds))
    V2x = V1x + Q_blow / pitch
    V2y = V1y + Gamma / pitch
    V2_inc = float(np.hypot(V2x, V2y))
    Ve_inc = np.abs(gamma_sol)

    return {
        "xm": xm,
        "ym": ym,
        "ds": ds,
        "gamma": gamma_sol,
        "Ve_inc": Ve_inc,
        "V2_inc": V2_inc,
        "k_ps": k_ps,
        "k_ss": k_ss,
        "Q_blow": Q_blow,
    }
