"""Top-level 2-Way Carter Semi-Inverse VI-Coupled Unified Turbine Profile Loss Solver."""

from __future__ import annotations

import numpy as np

from .geometry import compute_throat_width, compute_uncovered_turning_deg
from .panel_method import solve_periodic_panel_with_blowing
from .ibl_solver import integrate_drela_3eq_ibl
from .transonic_loss import (
    zeta_to_Y,
    mass_flux_func,
    solve_subsonic_mach_from_mf,
    physics_base_pressure_cpb,
    rankine_hugoniot_te_shock_loss,
    local_supersonic_pocket_shock_loss,
)


def solve_profile_loss(
    x: np.ndarray,
    y: np.ndarray,
    geom_info: dict,
    pitch: float,
    M2_exit: float,
    Re_c: float = 5.0e5,
    Tu_pct: float = 4.0,
    use_damped_cpb: bool = True,
    use_bypass: bool = True,
    use_choking_shock: bool = True,
    use_ctau_lag: bool = True,
    gamma_gas: float = 1.4,
    return_diagnostics: bool = False,
) -> dict:
    """
    Solve 2D turbine cascade profile loss from blade coordinates and operating point.
    Combines:
      - Periodic Martensen Panel + Göthert compressibility + Carter Semi-Inverse VI coupling
      - Drela & Giles (1987) 3-Eq compressible IBL (theta, H*, C_tau^1/2)
      - RDT + Dual (e^N / Mayle) transition + Narasimha intermittency
      - Senior & Miller (2023) Eq. (12) + physics-based c*_pb + choking + TE/pocket shocks & SWBLI
    """
    gm1 = gamma_gas - 1.0
    throat = compute_throat_width(geom_info, pitch)
    cos_b2_throat = float(np.clip(throat / pitch, 0.1, 0.99))
    alpha2_throat_deg = float(np.rad2deg(np.arccos(cos_b2_throat)))
    beta1_rad = np.deg2rad(abs(geom_info["beta1_deg"]))

    is_choked = use_choking_shock and (M2_exit >= 1.0)
    M_passage = min(M2_exit, 0.98) if use_choking_shock else M2_exit

    mf_throat = mass_flux_func(1.0 if is_choked else M_passage, gamma_gas)
    M1 = solve_subsonic_mach_from_mf(mf_throat * (cos_b2_throat / np.cos(beta1_rad)), gamma_gas)

    rho1_over_rho2 = (
        (1.0 + 0.5 * gm1 * M_passage**2) / (1.0 + 0.5 * gm1 * M1**2)
    ) ** (1.0 / gm1)

    M_mean = np.clip(0.5 * (M1 + M_passage), 0.05, 0.80)
    beta_g = np.sqrt(1.0 - M_mean**2)

    x_g = x.copy()
    y_g = y * beta_g
    geom_g = dict(geom_info)
    geom_g["beta1_deg"] = float(
        np.rad2deg(np.arctan(beta_g * np.tan(np.deg2rad(geom_info["beta1_deg"]))))
    )

    N = len(x)
    dx = np.roll(x, -1) - x
    dy = np.roll(y, -1) - y
    ds_phys = np.hypot(dx, dy)
    xm_phys = 0.5 * (x + np.roll(x, -1))
    x_min, x_max = float(np.min(xm_phys)), float(np.max(xm_phys))
    xi_ax = np.clip((xm_phys - x_min) / max(x_max - x_min, 1e-8), 0.0, 1.0)
    rho_local_over_rho2 = rho1_over_rho2 ** (1.0 - xi_ax**1.3)
    V2_over_a0 = M_passage / np.sqrt(1.0 + 0.5 * gm1 * M_passage**2)
    nu_exit = geom_info["chord"] / Re_c

    sigma = np.zeros(N)
    V2_inc_ref = None
    bl_ss = bl_ps = None
    U_ss = U_ps = Me_ss = Me_ps = None
    s_ss = s_ps = None
    ss_indices = ps_indices = None
    dstar_ss_prev = dstar_ps_prev = None

    max_vi_iters = 6
    for it in range(max_vi_iters):
        panel = solve_periodic_panel_with_blowing(
            x=x_g,
            y=y_g,
            geom_info=geom_g,
            pitch=pitch * beta_g,
            sigma=(sigma if it > 0 else None),
        )
        if it == 0:
            V2_inc_ref = max(panel["V2_inc"], 1e-6)

        Ve_corr = panel["Ve_inc"] / V2_inc_ref / rho_local_over_rho2
        V_over_a0 = np.clip(Ve_corr * V2_over_a0, 0.0, 1.35)
        Me_all = np.sqrt(V_over_a0**2 / np.maximum(1.0 - 0.5 * gm1 * V_over_a0**2, 0.15))

        gamma_sol = panel["gamma"]
        le_indices = np.where(xm_phys < (x_min + 0.15 * geom_info["axial_chord"]))[0]
        stag_idx = int(le_indices[np.argmin(np.abs(gamma_sol[le_indices]))])

        ps_indices, ss_indices = [], []
        idx = stag_idx
        while idx != panel["k_ps"] and len(ps_indices) < N:
            ps_indices.append(idx)
            idx = (idx + 1) % N
        ps_indices.append(panel["k_ps"])

        idx = stag_idx
        while idx != panel["k_ss"] and len(ss_indices) < N:
            ss_indices.append(idx)
            idx = (idx - 1) % N
        ss_indices.append(panel["k_ss"])

        def extract_side(indices):
            ds_arr = ds_phys[indices]
            s_arr = np.concatenate([[0.0], np.cumsum(0.5 * (ds_arr[:-1] + ds_arr[1:]))])
            return s_arr, Ve_corr[indices], Me_all[indices]

        s_ss, U_ss, Me_ss = extract_side(ss_indices)
        s_ps, U_ps, Me_ps = extract_side(ps_indices)

        u1_u2_est = float(
            np.clip((cos_b2_throat / max(np.cos(beta1_rad), 0.2)) / max(rho1_over_rho2, 0.5), 0.20, 0.90)
        )
        d_ss_arg = dstar_ss_prev if (dstar_ss_prev is not None and len(dstar_ss_prev) == len(s_ss)) else None
        d_ps_arg = dstar_ps_prev if (dstar_ps_prev is not None and len(dstar_ps_prev) == len(s_ps)) else None

        bl_ss = integrate_drela_3eq_ibl(
            s=s_ss, Ue=U_ss, Me=Me_ss, nu_exit=nu_exit, M2_exit=M_passage,
            Tu_pct=Tu_pct, use_bypass=use_bypass, use_ctau_lag=use_ctau_lag,
            U1_over_U2=u1_u2_est, dstar_prescribed=d_ss_arg, gamma_gas=gamma_gas,
        )
        bl_ps = integrate_drela_3eq_ibl(
            s=s_ps, Ue=U_ps, Me=Me_ps, nu_exit=nu_exit, M2_exit=M_passage,
            Tu_pct=Tu_pct, use_bypass=use_bypass, use_ctau_lag=use_ctau_lag,
            U1_over_U2=u1_u2_est, dstar_prescribed=d_ps_arg, gamma_gas=gamma_gas,
        )

        has_inv = bool(np.any(bl_ss["inv_mask"]) or np.any(bl_ps["inv_mask"]))
        if it == max_vi_iters - 1 or (it >= 3 and not has_inv):
            break

        sigma_new = np.zeros(N)
        for side_id, (indices, s_arr, U_arr, Me_arr, bl) in enumerate([
            (ss_indices, s_ss, U_ss, Me_ss, bl_ss),
            (ps_indices, s_ps, U_ps, Me_ps, bl_ps),
        ]):
            H_arr = bl["Hk_arr"] * (1.0 + 0.113 * Me_arr**2) + 0.290 * Me_arr**2
            dstar_arr = H_arr * bl["theta_arr"]

            inv_m = bl["inv_mask"]
            if np.any(inv_m):
                ratio_u = np.clip(bl["Ue_inv_arr"] / np.maximum(U_arr, 0.05), 0.55, 1.85)
                dstar_arr = np.where(inv_m, dstar_arr * (ratio_u**0.60), dstar_arr)
                if len(dstar_arr) >= 5:
                    dstar_arr[1:-1] = np.convolve(dstar_arr, np.array([0.2, 0.6, 0.2]), mode="same")[1:-1]

            if side_id == 0:
                dstar_ss_prev = dstar_arr.copy()
            else:
                dstar_ps_prev = dstar_arr.copy()

            rho_arr = (1.0 + 0.5 * gm1 * Me_arr**2) ** (-1.0 / gm1)
            dm_ds = np.gradient(rho_arr * U_arr * dstar_arr, np.maximum(s_arr, 1e-9))
            if len(dm_ds) >= 5:
                dm_ds[1:-1] = np.convolve(dm_ds, np.array([0.2, 0.6, 0.2]), mode="same")[1:-1]
            vn_side = np.clip(
                (dm_ds / np.maximum(rho_arr, 1e-6)) * V2_inc_ref,
                -0.06 * V2_inc_ref,
                0.16 * V2_inc_ref,
            )
            for k_local, p_idx in enumerate(indices):
                sigma_new[p_idx] = vn_side[k_local]
        sigma = 0.5 * sigma + 0.5 * sigma_new

    theta_tot = bl_ss["theta_te"] + bl_ps["theta_te"]
    dstar_tot = bl_ss["dstar_te"] + bl_ps["dstar_te"]
    t_te = geom_info["t_te"]

    dstar_throat_est = 0.75 * dstar_tot
    w_eff = max(throat - dstar_throat_est, 0.7 * throat)
    M1_eff = solve_subsonic_mach_from_mf(
        mass_flux_func(1.0 if is_choked else M_passage, gamma_gas) * (w_eff / (pitch * np.cos(beta1_rad))),
        gamma_gas,
    )

    block_eff = np.clip(dstar_tot / max(throat, 1e-6), 0.0, 0.12)
    V_ratio = max(float(U_ss[-1]), 1.0 + 0.35 * block_eff)

    uncov_deg = compute_uncovered_turning_deg(geom_info)
    if use_damped_cpb:
        c_pb_star = physics_base_pressure_cpb(
            M2_exit=M2_exit if use_choking_shock else min(M2_exit, 0.95),
            t_te_over_w=t_te / max(throat, 1e-6),
            theta_over_tte=theta_tot / max(t_te, 1e-6),
            uncovered_turn_deg=uncov_deg,
        )
    else:
        c_pb_star = 0.0

    sm_mom = (2.0 * theta_tot / throat) * (V_ratio**2)
    sm_block = ((t_te + dstar_tot) / throat) * V_ratio * (V_ratio - 1.0)
    sm_base = -c_pb_star * ((t_te + dstar_tot) / throat) * (V_ratio**2)
    omega_visc = max(sm_mom + sm_block + sm_base, 1e-5)

    Y_visc = zeta_to_Y(omega_visc, M2_exit, gamma_gas=gamma_gas)
    Y_te_shock = rankine_hugoniot_te_shock_loss(M2_exit, gamma_gas=gamma_gas) if use_choking_shock else 0.0
    Y_pocket_shock, M_peak_ss, pocket_len_w = (
        local_supersonic_pocket_shock_loss(s_ss, Me_ss, throat, M2_exit, gamma_gas=gamma_gas)
        if use_choking_shock
        else (0.0, float(np.max(Me_ss)), 0.0)
    )
    Y_shock = Y_te_shock + Y_pocket_shock
    Y_tot = Y_visc + Y_shock

    p2_p01 = (1.0 + 0.5 * gm1 * M2_exit**2) ** (-gamma_gas / gm1)
    p02_p01 = 1.0 - Y_tot * (1.0 - p2_p01) / max(1.0 + Y_tot, 1e-6)
    if is_choked:
        cos_b2_sup = (
            cos_b2_throat
            * (1.0 / max(p02_p01, 0.5))
            * (mass_flux_func(1.0, gamma_gas) / max(mass_flux_func(M2_exit, gamma_gas), 1e-4))
            * (w_eff / throat)
        )
        beta2_exit_deg = -float(np.rad2deg(np.arccos(np.clip(cos_b2_sup, 0.1, 0.99))))
    else:
        beta2_exit_deg = -alpha2_throat_deg

    res = {
        "Y_2d": Y_tot,
        "Y_visc": Y_visc,
        "Y_shock": Y_shock,
        "Y_pocket_shock": Y_pocket_shock,
        "M_peak_ss": M_peak_ss,
        "c_pb_star": c_pb_star,
        "theta_over_tte": theta_tot / max(t_te, 1e-6),
        "M1": M1_eff,
        "beta2_exit_deg": beta2_exit_deg,
        "alpha2_throat_deg": -alpha2_throat_deg,
        "tr_frac": bl_ss["tr_frac"],
        "tr_mode": bl_ss["tr_mode"],
        "Hk_te": bl_ss["Hk_te"],
        "sm_mom": sm_mom,
        "sm_block": sm_block,
        "sm_base": sm_base,
    }

    if return_diagnostics:
        p0_p2 = (1.0 + 0.5 * gm1 * M2_exit**2) ** (gamma_gas / gm1)
        Cp_ss = ((1.0 + 0.5 * gm1 * Me_ss**2) ** (-gamma_gas / gm1) * p0_p2 - 1.0) / max(p0_p2 - 1.0, 1e-6)
        Cp_ps = ((1.0 + 0.5 * gm1 * Me_ps**2) ** (-gamma_gas / gm1) * p0_p2 - 1.0) / max(p0_p2 - 1.0, 1e-6)
        x_ss_ax = np.clip((xm_phys[ss_indices] - x_min) / max(x_max - x_min, 1e-8), 0.0, 1.0)
        x_ps_ax = np.clip((xm_phys[ps_indices] - x_min) / max(x_max - x_min, 1e-8), 0.0, 1.0)
        s_ss_norm = s_ss / max(s_ss[-1], 1e-8)
        res.update({
            "x_ss_ax": x_ss_ax,
            "Cp_ss": Cp_ss,
            "Mis_ss": Me_ss,
            "x_ps_ax": x_ps_ax,
            "Cp_ps": Cp_ps,
            "Mis_ps": Me_ps,
            "s_ss_norm": s_ss_norm,
            "s_peak_frac": float(s_ss_norm[int(np.argmax(U_ss))]),
            "theta_ss_c_arr": bl_ss["theta_arr"] / geom_info["chord"],
            "Hk_ss_arr": bl_ss["Hk_arr"],
            "theta_ss_te_c": float(bl_ss["theta_te"] / geom_info["chord"]),
        })

    return res
