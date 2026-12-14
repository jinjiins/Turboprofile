"""Drela & Giles (1987) compressible IBL closures, e^N, Mayle bypass, and RDT."""

from __future__ import annotations

import numpy as np


def drela_H_from_Hk(Hk: float, Me: float) -> float:
    """Whitfield compressible shape factor H(Hk, Me)."""
    return Hk * (1.0 + 0.113 * Me**2) + 0.290 * Me**2


def drela_Hss(Hk: float, Me: float) -> float:
    """Density shape parameter H** = delta**/theta (Drela & Giles 1987)."""
    return (0.064 / max(Hk - 0.8, 0.2) + 0.251) * Me**2


def drela_laminar_closures(Hk: float, Re_th: float, Me: float) -> tuple[float, float, float, float]:
    """Laminar Falkner-Skan closures: returns (H_star, dHstar_dHk, Cf, Cd)."""
    Hk_c = np.clip(Hk, 1.5, 8.0)
    Re_c = max(Re_th, 15.0)

    if Hk_c < 4.35:
        tmp = 4.0 - Hk_c
        Hsk = 1.515 + 0.076 * (tmp**2) / Hk_c
        dHsk_dHk = 0.076 * (-2.0 * tmp * Hk_c - tmp**2) / (Hk_c**2)
    else:
        tmp = Hk_c - 4.0
        Hsk = 1.515 + 0.040 * (tmp**2) / Hk_c
        dHsk_dHk = 0.040 * (2.0 * tmp * Hk_c - tmp**2) / (Hk_c**2)

    denom_c = 1.0 + 0.014 * Me**2
    H_star = (Hsk + 0.028 * Me**2) / denom_c
    dHstar_dHk = dHsk_dHk / denom_c

    if Hk_c < 5.5:
        cf_re = -0.067 + 0.01977 * ((7.4 - Hk_c) ** 2) / max(Hk_c - 1.0, 0.2)
    else:
        cf_re = -0.067 + 0.022 * (1.0 - 1.4 / max(Hk_c - 6.0, 0.5)) ** 2
    Cf = 2.0 * cf_re / Re_c

    if Hk_c < 4.0:
        cd_term = 0.207 + 0.00205 * ((4.0 - Hk_c) ** 5.5)
    else:
        tmp = Hk_c - 4.0
        cd_term = 0.207 - 0.003 * (tmp**2) / (1.0 + 0.02 * tmp**2)
    Cd = 0.5 * Hsk * cd_term / Re_c

    return float(H_star), float(dHstar_dHk), float(Cf), float(Cd)


def drela_turbulent_closures(Hk: float, Re_th: float, Me: float) -> tuple[float, float, float, float]:
    """Turbulent equilibrium closures: returns (H_star, dHstar_dHk, Cf, Cd_eq)."""
    Hk_c = np.clip(Hk, 1.05, 5.5)
    Re_c = max(Re_th, 150.0)
    H = drela_H_from_Hk(Hk_c, Me)

    H0 = 4.0 if Re_c <= 400.0 else (3.0 + 400.0 / Re_c)
    ln_Re = np.log(Re_c)

    if Hk_c < H0:
        coeff = 0.165 - 1.6 / np.sqrt(Re_c)
        Hsk = 1.505 + 4.0 / Re_c + coeff * ((H0 - Hk_c) ** 1.6) / Hk_c
        eps = 1e-4
        Hk_p = min(Hk_c + eps, H0 - 1e-5)
        Hsk_p = 1.505 + 4.0 / Re_c + coeff * ((H0 - Hk_p) ** 1.6) / Hk_p
        dHsk_dHk = (Hsk_p - Hsk) / max(Hk_p - Hk_c, 1e-7)
    else:
        tmp = Hk_c - H0
        denom_t = tmp + 4.0 / ln_Re
        Hsk = 1.505 + 4.0 / Re_c + (tmp**2) * (0.04 / Hk_c + 0.007 * ln_Re / (denom_t**2))
        eps = 1e-4
        tmp_p = (Hk_c + eps) - H0
        denom_p = tmp_p + 4.0 / ln_Re
        Hsk_p = 1.505 + 4.0 / Re_c + (tmp_p**2) * (0.04 / (Hk_c + eps) + 0.007 * ln_Re / (denom_p**2))
        dHsk_dHk = (Hsk_p - Hsk) / eps

    denom_c = 1.0 + 0.014 * Me**2
    H_star = (Hsk + 0.028 * Me**2) / denom_c
    dHstar_dHk = dHsk_dHk / denom_c

    Fc = np.sqrt(1.0 + 0.2 * Me**2)
    log_arg = max(Re_c / Fc, 10.0)
    Cf = (
        (0.3 * np.exp(-1.33 * Hk_c)) / (np.log10(log_arg) ** (1.74 + 0.31 * Hk_c))
        + 0.00011 * (np.tanh(4.0 - Hk_c / 0.875) - 1.0)
    ) / Fc

    Us = np.clip(0.5 * H_star * (1.0 - (4.0 / 3.0) * (Hk_c - 1.0) / max(H, 1.05)), 0.02, 0.95)
    C_tau_eq = H_star * (0.015 / max(1.0 - Us, 0.05)) * ((Hk_c - 1.0) ** 3) / (Hk_c**2 * max(H, 1.05))
    Cd = max(0.5 * Cf * Us + C_tau_eq * (1.0 - Us), 1e-5)

    return float(H_star), float(dHstar_dHk), float(Cf), float(Cd)


def drela_turbulent_closures_3eq(
    Hk: float, Re_th: float, Me: float, ctau_sqrt: float | None = None
) -> tuple[float, float, float, float, float, float, float]:
    """
    Drela & Giles (1987) 3-Eq turbulent closures returning:
      (H_star, dHstar_dHk, Cf, Cd, ctau_eq_sqrt, delta_over_th, Ux_eq_times_th)
    """
    Hk_c = float(np.clip(Hk, 1.05, 5.5))
    Re_c = max(Re_th, 150.0)
    H = drela_H_from_Hk(Hk_c, Me)

    H_star, dHstar_dHk, Cf, Cd_eq = drela_turbulent_closures(Hk_c, Re_c, Me)

    Us = float(np.clip(0.5 * H_star * (1.0 - (4.0 / 3.0) * (Hk_c - 1.0) / max(H, 1.05)), 0.02, 0.95))
    C_tau_eq = H_star * (0.015 / max(1.0 - Us, 0.05)) * ((Hk_c - 1.0) ** 3) / (Hk_c**2 * max(H, 1.05))
    ctau_eq_sqrt = float(np.sqrt(max(C_tau_eq, 1e-8)))

    if ctau_sqrt is None:
        Cd = Cd_eq
    else:
        Cd = float(max(0.5 * Cf * Us + (ctau_sqrt**2) * (1.0 - Us), 1e-5))

    delta_over_th = float(min(3.15 + 1.72 / max(Hk_c - 1.0, 0.15), 12.0) + H)
    Ux_eq_th = float((4.0 / (3.0 * max(H, 1.05))) * (0.5 * Cf - ((Hk_c - 1.0) / (6.7 * Hk_c)) ** 2))
    return float(H_star), float(dHstar_dHk), float(Cf), float(Cd), ctau_eq_sqrt, delta_over_th, Ux_eq_th


def drela_en_amplification_rate(Hk: float, Re_th: float, theta: float) -> float:
    """Drela & Giles (1987) e^N envelope spatial amplification rate dn/ds."""
    Hk_c = np.clip(Hk, 2.0, 8.0)
    log10_Re0 = (1.415 / (Hk_c - 1.0) - 0.489) * np.tanh(20.0 / (Hk_c - 1.0) - 12.9) + 3.295 / (Hk_c - 1.0) + 0.44
    Re_th0 = 10.0 ** np.clip(log10_Re0, 1.0, 5.0)
    if Re_th <= Re_th0:
        return 0.0

    dn_dRe = 0.01 * np.sqrt((2.4 * Hk_c - 3.7 + 2.5 * np.tanh(1.5 * Hk_c - 4.65)) ** 2 + 0.25)
    m_hk = (0.058 * ((Hk_c - 4.0) ** 2) / max(Hk_c - 1.0, 0.5) - 0.068) / (6.54 * Hk_c - 14.07) * (Hk_c**2)
    l_hk = max((6.54 * Hk_c - 14.07) / (Hk_c**2), 0.15)
    dn_ds = dn_dRe * (0.5 * (1.0 + m_hk) / l_hk) / max(theta, 1e-9)
    return float(max(0.0, dn_ds))


def rdt_local_turbulence(Tu_pct: float, u_local: float, u_in_ref: float) -> float:
    """Batchelor & Proudman (1954) isotropic Rapid Distortion Theory local Tu_loc."""
    c_a = max(u_local / max(u_in_ref, 0.15), 0.55)
    rdt_ratio = np.sqrt((c_a ** (-2.0) + 2.0 * c_a) / 3.0) / c_a
    return float(np.clip(Tu_pct * rdt_ratio, 0.10, 1.40 * Tu_pct))


def mayle_ags_bypass_re_theta(Tu_pct: float, lam_th: float) -> float:
    """Mayle (1991) / Abu-Ghannam & Shaw bypass transition threshold Re_theta_tr."""
    tu = max(Tu_pct, 0.2)
    re_tr_0 = 400.0 * (tu ** (-0.625))
    lam_c = float(np.clip(lam_th, -0.09, 0.08))
    if lam_c >= 0.0:
        pg_factor = 1.0 + 18.0 * lam_c + 120.0 * (lam_c**2)
    else:
        pg_factor = max(0.45, 1.0 + 4.5 * lam_c)
    return float(max(130.0, re_tr_0 * pg_factor))
