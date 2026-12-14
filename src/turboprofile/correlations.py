"""Classical 1D empirical correlations (Kacker-Okapuu 1982) for benchmark comparison."""

from __future__ import annotations

import numpy as np

from .geometry import compute_throat_width


def _ainley_mathieson_yp0(sc: float, alpha2_deg: float) -> float:
    a2 = np.clip(abs(alpha2_deg), 40.0, 80.0)
    sc_opt = 0.90 - 0.004 * (a2 - 50.0)
    yp_min = 0.022 + 0.00055 * (a2 - 50.0) + 1.8e-5 * (a2 - 50.0) ** 2
    curvature = 0.14 + 0.004 * (a2 - 50.0)
    return float(yp_min + curvature * (sc - sc_opt) ** 2)


def _ainley_mathieson_yp_impulse(sc: float, alpha2_deg: float) -> float:
    a2 = np.clip(abs(alpha2_deg), 40.0, 80.0)
    sc_opt = 0.72 - 0.003 * (a2 - 50.0)
    yp_min = 0.055 + 0.0018 * (a2 - 50.0) + 5.5e-5 * (a2 - 50.0) ** 2
    curvature = 0.35 + 0.008 * (a2 - 50.0)
    return float(yp_min + curvature * (sc - sc_opt) ** 2)


def kacker_okapuu_2d_loss(
    geom_info: dict,
    pitch: float,
    M2_exit: float,
    Re_c: float = 5.0e5,
    gamma_gas: float = 1.4,
) -> dict:
    """Kacker & Okapuu (1982) 2D loss model (design incidence): Y_2d = Y_p + Y_te."""
    c = geom_info["chord"]
    sc = pitch / c
    t_max_c = np.clip(geom_info["t_max_c"], 0.15, 0.25)
    throat = compute_throat_width(geom_info, pitch)
    t_te_o = geom_info["t_te"] / throat

    alpha2_deg = float(np.rad2deg(np.arccos(np.clip(throat / pitch, 0.1, 0.99))))
    beta1_deg = abs(geom_info["beta1_deg"])
    angle_ratio = beta1_deg / max(alpha2_deg, 1e-6)

    yp_0 = _ainley_mathieson_yp0(sc, alpha2_deg)
    yp_imp = _ainley_mathieson_yp_impulse(sc, alpha2_deg)
    Y_p_amdc = (yp_0 + (angle_ratio**2) * (yp_imp - yp_0)) * (
        (t_max_c / 0.20) ** (-angle_ratio)
    )

    M1 = M2_exit * (np.cos(np.deg2rad(alpha2_deg)) / np.cos(np.deg2rad(beta1_deg)))

    if M2_exit <= 0.2:
        K1 = 1.0
    elif M2_exit <= 1.0:
        K1 = 1.0 - 1.25 * (M2_exit - 0.2)
    else:
        K1 = 0.0

    K2 = (M1 / max(M2_exit, 1e-6)) ** 2
    K_p = 1.0 - K2 * (1.0 - K1)

    if Re_c <= 2.0e5:
        f_Re = (Re_c / 2.0e5) ** (-0.4)
    elif Re_c <= 1.0e6:
        f_Re = 1.0
    else:
        f_Re = (Re_c / 1.0e6) ** (-0.2)

    Y_p = 0.914 * ((2.0 / 3.0) * Y_p_amdc * K_p) * f_Re

    d_phi2_axial = 0.59563 * t_te_o**2 + 0.12264 * t_te_o - 2.2796e-3
    d_phi2_imp = 0.31066 * t_te_o**2 + 0.065617 * t_te_o - 1.4318e-3
    d_phi2 = max(0.0, d_phi2_axial + (angle_ratio**2) * (d_phi2_imp - d_phi2_axial))

    gm1 = gamma_gas - 1.0
    term = 1.0 - (1.0 / (1.0 - d_phi2)) * (
        1.0 - 1.0 / (1.0 + 0.5 * gm1 * M2_exit**2)
    )
    p2_p02 = (1.0 + 0.5 * gm1 * M2_exit**2) ** (-gamma_gas / gm1)
    p01_p02_te = (max(term, 1e-6) ** (-gamma_gas / gm1)) * p2_p02
    Y_te = (p01_p02_te - 1.0) / max(1.0 - p2_p02, 1e-9)

    return {
        "Y_2d": float(Y_p + Y_te),
        "Y_p": float(Y_p),
        "Y_te": float(Y_te),
        "alpha2_deg": alpha2_deg,
        "throat": throat,
    }
