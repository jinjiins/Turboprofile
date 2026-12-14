"""Physics-based base pressure, choking mass-flux relations, and transonic/pocket shock losses."""

from __future__ import annotations

import numpy as np


def zeta_to_Y(zeta: float, M2_exit: float, gamma_gas: float = 1.4) -> float:
    """Convert kinetic energy / entropy loss coefficient zeta to total pressure loss Y = (p01-p02)/(p02-p2)."""
    gm1 = gamma_gas - 1.0
    ds_over_R = 0.5 * gamma_gas * (M2_exit**2) * zeta
    p2_over_p02 = (1.0 + 0.5 * gm1 * M2_exit**2) ** (-gamma_gas / gm1)
    return float((np.exp(ds_over_R) - 1.0) / max(1.0 - p2_over_p02, 1e-9))


def mass_flux_func(M: float, gamma_gas: float = 1.4) -> float:
    """Isentropic 1D compressible mass-flux function q(M)."""
    gm1 = gamma_gas - 1.0
    return float(M * (1.0 + 0.5 * gm1 * M**2) ** (-(gamma_gas + 1.0) / (2.0 * gm1)))


def solve_subsonic_mach_from_mf(target_mf: float, gamma_gas: float = 1.4) -> float:
    """Invert q(M) = target_mf on the subsonic branch M in (0.01, 0.98]."""
    f_sonic = mass_flux_func(1.0, gamma_gas)
    target = float(np.clip(target_mf, 1e-4, f_sonic * 0.999))
    M = min(0.85, target / f_sonic)
    for _ in range(20):
        fv = mass_flux_func(M, gamma_gas) - target
        eps = 1e-5
        df = (
            mass_flux_func(min(M + eps, 0.999), gamma_gas)
            - mass_flux_func(max(M - eps, 1e-4), gamma_gas)
        ) / (2.0 * eps)
        M = float(np.clip(M - fv / max(df, 1e-7), 0.01, 0.98))
    return M


def physics_base_pressure_cpb(
    M2_exit: float,
    t_te_over_w: float,
    theta_over_tte: float,
    uncovered_turn_deg: float,
) -> float:
    """Sieverding (1980) / Denton & Xu (1990) physics-based base pressure c*_pb."""
    m2_sub = min(M2_exit, 0.90)
    geom_w = float(np.clip(t_te_over_w / 0.07, 0.4, 2.0)) ** 0.30
    turn_factor = float(np.clip(0.85 + 0.15 * (uncovered_turn_deg / 12.0), 0.80, 1.25))
    bl_damping = 1.0 / (1.0 + 1.8 * max(theta_over_tte, 0.0))

    c_sub = -(0.045 + 0.095 * (m2_sub**2)) * geom_w * turn_factor * bl_damping
    if M2_exit <= 0.85:
        return float(c_sub)

    trough = -0.095 * np.exp(-((M2_exit - 1.02) / 0.14) ** 2) * geom_w * turn_factor * bl_damping
    sup_tail = -0.028 * max(0.0, M2_exit - 0.85) * geom_w * bl_damping
    return float(c_sub + trough + sup_tail)


def rankine_hugoniot_te_shock_loss(M2_exit: float, gamma_gas: float = 1.4) -> float:
    """Rankine-Hugoniot trailing-edge fishtail oblique shock + SWBLI loss (M2 > 0.95)."""
    if M2_exit <= 0.95:
        return 0.0
    M_n = 1.0 + 0.72 * (M2_exit - 0.95)
    g = gamma_gas
    gm1 = g - 1.0
    gp1 = g + 1.0
    t1 = ((gp1 * M_n**2) / (gm1 * M_n**2 + 2.0)) ** (g / gm1)
    t2 = (gp1 / (2.0 * g * M_n**2 - gm1)) ** (1.0 / gm1)
    p02_p01 = float(np.clip(t1 * t2, 0.5, 1.0))
    p2_p0 = (1.0 + 0.5 * gm1 * M2_exit**2) ** (-g / gm1)
    return float(1.6 * (1.0 - p02_p01) / max(1.0 - p2_p0, 1e-6))


def local_supersonic_pocket_shock_loss(
    s_ss: np.ndarray,
    Me_ss: np.ndarray,
    throat: float,
    M2_exit: float,
    gamma_gas: float = 1.4,
) -> tuple[float, float, float]:
    """Rankine-Hugoniot recompression shock loss for a local suction-side supersonic pocket."""
    M_peak = float(np.max(Me_ss))
    if M_peak <= 1.01 or M2_exit >= 1.05:
        return 0.0, M_peak, 0.0

    i_pk = int(np.argmax(Me_ss))
    if i_pk >= len(Me_ss) - 2 or float(Me_ss[-1]) >= M_peak - 0.02:
        return 0.0, M_peak, 0.0

    sup_mask = Me_ss > 1.0
    ds_seg = np.diff(s_ss)
    L_pocket = float(np.sum(ds_seg[sup_mask[:-1] | sup_mask[1:]]))
    phi_pocket = float(np.clip((L_pocket / max(throat, 1e-6)) * np.sqrt(max(M_peak**2 - 1.0, 0.0)), 0.0, 0.85))

    M_n = 1.0 + 0.85 * (M_peak - 1.0)
    g = gamma_gas
    gm1 = g - 1.0
    gp1 = g + 1.0
    t1 = ((gp1 * M_n**2) / (gm1 * M_n**2 + 2.0)) ** (g / gm1)
    t2 = (gp1 / (2.0 * g * M_n**2 - gm1)) ** (1.0 / gm1)
    p0b_p0a = float(np.clip(t1 * t2, 0.5, 1.0))

    p2_p0 = (1.0 + 0.5 * gm1 * M2_exit**2) ** (-g / gm1)
    taper = 1.0 if M2_exit <= 0.95 else float(np.clip((1.05 - M2_exit) / 0.10, 0.0, 1.0))
    Y_pocket = float(taper * phi_pocket * (1.0 - p0b_p0a) / max(1.0 - p2_p0, 1e-6))
    return Y_pocket, M_peak, float(L_pocket / max(throat, 1e-6))
