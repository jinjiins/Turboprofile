"""Drela 3-Eq compressible IBL integrator with Direct/Inverse mode, Dual Transition, Narasimha gamma_t, and SWBLI."""

from __future__ import annotations

import numpy as np

from .ibl_closures import (
    drela_H_from_Hk,
    drela_Hss,
    drela_laminar_closures,
    drela_turbulent_closures_3eq,
    drela_en_amplification_rate,
    rdt_local_turbulence,
    mayle_ags_bypass_re_theta,
)


def integrate_drela_3eq_ibl(
    s: np.ndarray,
    Ue: np.ndarray,
    Me: np.ndarray,
    nu_exit: float,
    M2_exit: float,
    Tu_pct: float = 4.0,
    use_bypass: bool = True,
    use_ctau_lag: bool = True,
    U1_over_U2: float | None = None,
    dstar_prescribed: np.ndarray | None = None,
    gamma_gas: float = 1.4,
    n_sub: int = 4,
) -> dict:
    """
    Drela & Giles (1987) 3-Eq compressible IBL (theta, H*, C_tau^1/2) with:
      1. Batchelor & Proudman (1954) RDT local turbulence intensity Tu_loc(s)
      2. Dual transition onset: min(e^N envelope, Mayle/AGS bypass with K < 3e-6)
      3. Narasimha (1985) finite-length intermittency gamma_t(s)
      4. Nonsingular Inverse-Mode switching (eliminates Goldstein singularity at Hk=4.0)
      5. Local supersonic pocket SWBLI shock-foot interaction (Delery & Marvin 1986)
    """
    gm1 = gamma_gas - 1.0
    n_pts = len(s)
    U = np.maximum(Ue, 0.04)
    M = np.clip(Me, 0.01, 1.35)

    u_in_ref = (
        float(U1_over_U2)
        if U1_over_U2 is not None
        else float(np.clip(np.percentile(U[: max(4, n_pts // 6)], 70), 0.25, 0.85))
    )

    rho_e_over_rho2 = (
        (1.0 + 0.5 * gm1 * M2_exit**2) / (1.0 + 0.5 * gm1 * M**2)
    ) ** (1.0 / gm1)
    nu_e = nu_exit / np.maximum(rho_e_over_rho2, 0.15)

    theta_arr = np.zeros(n_pts)
    Hk_arr = np.zeros(n_pts)
    Cd_arr = np.zeros(n_pts)
    gamma_t_arr = np.zeros(n_pts)
    ctau_arr = np.zeros(n_pts)
    Ue_inv_arr = U.copy()
    inv_mask = np.zeros(n_pts, dtype=bool)

    ds0 = max(s[1] - s[0], 1e-6)
    dU_ds0 = max((U[1] - U[0]) / ds0, 0.2)
    theta = float(np.sqrt(0.075 * nu_e[0] / dU_ds0))
    Hk = 2.22
    ctau_sqrt = 0.03
    n_amp = 0.0
    tr_started = False
    s_tr = s[-1]
    tr_idx = n_pts - 1
    tr_mode = "laminar"
    n_hat_sigma = 1.5e-10

    theta_arr[0] = theta
    Hk_arr[0] = Hk

    # Detect local supersonic pocket recompression shock foot
    i_pk_m = int(np.argmax(M))
    M_peak_surf = float(M[i_pk_m])
    swbli_idx = -1
    M_sh_loc = 1.0
    if M_peak_surf > 1.02 and i_pk_m < n_pts - 3:
        sub_after = np.where(M[i_pk_m:] <= 1.0)[0]
        if len(sub_after) > 0:
            swbli_idx = int(i_pk_m + sub_after[0])
            M_sh_loc = M_peak_surf
        elif M[-1] < M_peak_surf - 0.03:
            dM_aft = np.diff(M[i_pk_m:])
            swbli_idx = int(i_pk_m + np.argmin(dM_aft) + 1)
            M_sh_loc = M_peak_surf
    swbli_applied = False

    def rhs_direct(th, hk, ct_sq, u_loc, du_ds, m_loc, nu_loc, gam_t, dgam_ds=0.0):
        re_th = max(u_loc * th / max(nu_loc, 1e-12), 15.0)
        H_val = drela_H_from_Hk(hk, m_loc)
        Hss = drela_Hss(hk, m_loc)

        dHs_dgam = 0.0
        dct_ds = 0.0
        if gam_t <= 1e-5:
            Hs, dHs_dHk, Cf, Cd = drela_laminar_closures(hk, re_th, m_loc)
        else:
            ct_arg = ct_sq if use_ctau_lag else None
            Hs_t, dHs_t, Cf_t, Cd_t, ct_eq_sq, delta_th, ux_eq_th = drela_turbulent_closures_3eq(
                hk, re_th, m_loc, ctau_sqrt=ct_arg
            )
            if gam_t >= 1.0 - 1e-5:
                Hs, dHs_dHk, Cf, Cd = Hs_t, dHs_t, Cf_t, Cd_t
            else:
                Hs_l, dHs_l, Cf_l, Cd_l = drela_laminar_closures(hk, re_th, m_loc)
                Hs = (1.0 - gam_t) * Hs_l + gam_t * Hs_t
                dHs_dHk = (1.0 - gam_t) * dHs_l + gam_t * dHs_t
                Cf = (1.0 - gam_t) * Cf_l + gam_t * Cf_t
                Cd = (1.0 - gam_t) * Cd_l + gam_t * Cd_t
                dHs_dgam = Hs_t - Hs_l

            if use_ctau_lag:
                delta_bl = max(delta_th * th, 1e-8)
                ux_eq = ux_eq_th / max(th, 1e-10)
                ux_loc = du_ds / max(u_loc, 1e-4)
                dct_ds = (2.8 * ct_sq / delta_bl) * (ct_eq_sq - ct_sq) + ct_sq * (ux_eq - ux_loc)
                dct_ds = float(np.clip(dct_ds, -8.0, 8.0))

        dth_ds = 0.5 * Cf - (2.0 + H_val - m_loc**2) * (th / max(u_loc, 1e-4)) * du_ds
        dHs_ds = (
            2.0 * Cd - 0.5 * Hs * Cf
            - (2.0 * Hss + Hs * (1.0 - H_val)) * (th / max(u_loc, 1e-4)) * du_ds
        ) / max(th, 1e-10) - dHs_dgam * dgam_ds

        is_t_dom = gam_t > 0.5
        if abs(dHs_dHk) < 0.025:
            dHs_eff = -0.025 if (not is_t_dom and hk < 4.0) or (is_t_dom and hk < 3.5) else 0.025
        else:
            dHs_eff = dHs_dHk
        dHk_ds = float(np.clip(dHs_ds / dHs_eff, -25.0, 25.0))
        return dth_ds, dHk_ds, dct_ds, Cd, re_th

    def rhs_inverse(th, hk, ct_sq, u_inv, ddstar_ds, m_loc, nu_loc, gam_t, dgam_ds=0.0):
        re_th = max(u_inv * th / max(nu_loc, 1e-12), 15.0)
        H_val = drela_H_from_Hk(hk, m_loc)
        Hss = drela_Hss(hk, m_loc)

        dHs_dgam = 0.0
        dct_ds = 0.0
        if gam_t <= 1e-5:
            Hs, dHs_dHk, Cf, Cd = drela_laminar_closures(hk, re_th, m_loc)
        else:
            ct_arg = ct_sq if use_ctau_lag else None
            Hs_t, dHs_t, Cf_t, Cd_t, ct_eq_sq, delta_th, ux_eq_th = drela_turbulent_closures_3eq(
                hk, re_th, m_loc, ctau_sqrt=ct_arg
            )
            if gam_t >= 1.0 - 1e-5:
                Hs, dHs_dHk, Cf, Cd = Hs_t, dHs_t, Cf_t, Cd_t
            else:
                Hs_l, dHs_l, Cf_l, Cd_l = drela_laminar_closures(hk, re_th, m_loc)
                Hs = (1.0 - gam_t) * Hs_l + gam_t * Hs_t
                dHs_dHk = (1.0 - gam_t) * dHs_l + gam_t * dHs_t
                Cf = (1.0 - gam_t) * Cf_l + gam_t * Cf_t
                Cd = (1.0 - gam_t) * Cd_l + gam_t * Cd_t
                dHs_dgam = Hs_t - Hs_l

        alpha_H = dHs_dHk / (1.0 + 0.113 * m_loc**2)
        a12 = 2.0 + H_val - m_loc**2
        r1 = 0.5 * Cf
        a21 = -alpha_H * H_val
        a22 = 2.0 * Hss + Hs * (1.0 - H_val)
        r2 = 2.0 * Cd - 0.5 * Hs * Cf - alpha_H * ddstar_ds - th * dHs_dgam * dgam_ds

        det = a22 - a21 * a12
        if abs(det) < 0.05:
            det = -0.05 if det <= 0.0 else 0.05
        dth_ds = float(np.clip((r1 * a22 - a12 * r2) / det, -0.05, 0.25))
        x_u = float(np.clip((r2 - a21 * r1) / det, -0.35, 0.35))
        ux_inv = float(np.clip(x_u / max(th, 1e-9), -18.0, 18.0))
        du_inv_ds = u_inv * ux_inv

        if gam_t > 1e-5 and use_ctau_lag:
            delta_bl = max(delta_th * th, 1e-8)
            ux_eq = ux_eq_th / max(th, 1e-10)
            dct_ds = (2.8 * ct_sq / delta_bl) * (ct_eq_sq - ct_sq) + ct_sq * (ux_eq - ux_inv)
            dct_ds = float(np.clip(dct_ds, -8.0, 8.0))

        return dth_ds, du_inv_ds, dct_ds, Cd, re_th

    in_inverse = False
    u_inv_cur = U[0]
    dstar_scale = 1.0

    for i in range(n_pts - 1):
        ds_tot = s[i + 1] - s[i]
        if ds_tot <= 1e-10:
            theta_arr[i + 1] = theta
            Hk_arr[i + 1] = Hk
            Cd_arr[i + 1] = Cd_arr[i]
            gamma_t_arr[i + 1] = gamma_t_arr[i]
            ctau_arr[i + 1] = ctau_sqrt**2 if tr_started else 0.0
            Ue_inv_arr[i + 1] = u_inv_cur if in_inverse else U[i + 1]
            inv_mask[i + 1] = in_inverse
            continue

        du_ds = (U[i + 1] - U[i]) / ds_tot
        ds_step = ds_tot / n_sub
        cd_last = 0.002
        gam_t = gamma_t_arr[i]

        for sub in range(n_sub):
            frac = (sub + 0.5) / n_sub
            s_m = s[i] + frac * ds_tot
            u_m = U[i] + frac * (U[i + 1] - U[i])
            m_m = M[i] + frac * (M[i + 1] - M[i])
            nu_m = nu_e[i] + frac * (nu_e[i + 1] - nu_e[i])
            tu_loc = rdt_local_turbulence(Tu_pct, u_m, u_in_ref)

            if tr_started:
                dx_tr = max(s_m - s_tr, 0.0)
                re_dx = max(u_m * dx_tr / max(nu_m, 1e-12), 0.0)
                arg = min(n_hat_sigma * (re_dx**2), 30.0)
                gam_t = float(1.0 - np.exp(-arg))
                dgam_ds = float(2.0 * n_hat_sigma * ((u_m / max(nu_m, 1e-12)) ** 2) * dx_tr * np.exp(-arg))
            else:
                gam_t = 0.0
                dgam_ds = 0.0

            hk_inv_trig = 3.30 if gam_t > 0.5 else 3.55
            hk_inv_exit = 2.80 if gam_t > 0.5 else 3.10
            if dstar_prescribed is not None:
                ds_pres_i = max(float(dstar_prescribed[i] + frac * (dstar_prescribed[i + 1] - dstar_prescribed[i])), 1e-8)
                dds_pres_ds = float((dstar_prescribed[i + 1] - dstar_prescribed[i]) / ds_tot)
                if (not in_inverse) and Hk >= hk_inv_trig and i >= 4:
                    in_inverse = True
                    u_inv_cur = u_m
                    dstar_scale = (drela_H_from_Hk(Hk, m_m) * theta) / ds_pres_i
                elif in_inverse and Hk <= hk_inv_exit:
                    in_inverse = False

            if in_inverse and dstar_prescribed is not None:
                dstar_m = max(dstar_scale * ds_pres_i, 1e-8)
                ddstar_m = dstar_scale * dds_pres_ds
                dth1, du1, dct1, cd1, re1 = rhs_inverse(
                    theta, Hk, ctau_sqrt, u_inv_cur, ddstar_m, m_m, nu_m, gam_t, dgam_ds
                )
                th_mid = max(theta + 0.5 * ds_step * dth1, 1e-8)
                u_inv_mid = max(u_inv_cur + 0.5 * ds_step * du1, 0.05)
                dstar_mid = max(dstar_m + 0.5 * ds_step * ddstar_m, 1e-8)
                H_mid = dstar_mid / th_mid
                hk_hi_inv = 4.8 if gam_t > 0.5 else 7.5
                hk_lo_inv = 1.15 if gam_t > 0.25 else 1.80
                hk_mid = float(np.clip((H_mid - 0.290 * m_m**2) / (1.0 + 0.113 * m_m**2), hk_lo_inv, hk_hi_inv))
                ct_mid = float(np.clip(ctau_sqrt + 0.5 * ds_step * dct1, 1e-3, 0.30))

                dth2, du2, dct2, cd2, _ = rhs_inverse(
                    th_mid, hk_mid, ct_mid, u_inv_mid, ddstar_m, m_m, nu_m, gam_t, dgam_ds
                )
                theta = max(theta + ds_step * dth2, 1e-8)
                u_inv_cur = max(u_inv_cur + ds_step * du2, 0.05)
                dstar_end = max(dstar_m + ds_step * ddstar_m, 1e-8)
                H_end = dstar_end / theta
                Hk = float(np.clip((H_end - 0.290 * m_m**2) / (1.0 + 0.113 * m_m**2), hk_lo_inv, hk_hi_inv))
                if tr_started and use_ctau_lag:
                    ctau_sqrt = float(np.clip(ctau_sqrt + ds_step * dct2, 1e-3, 0.30))
                cd_last = cd2
            else:
                u_inv_cur = u_m
                dth1, dhk1, dct1, cd1, re1 = rhs_direct(theta, Hk, ctau_sqrt, u_m, du_ds, m_m, nu_m, gam_t, dgam_ds)
                hk_lo = 1.15 if gam_t > 0.25 else 1.80
                hk_hi = 3.8 if gam_t > 0.25 else 5.5
                th_mid = max(theta + 0.5 * ds_step * dth1, 1e-8)
                hk_mid = float(np.clip(Hk + 0.5 * ds_step * dhk1, hk_lo, hk_hi))
                ct_mid = float(np.clip(ctau_sqrt + 0.5 * ds_step * dct1, 1e-3, 0.30))

                dth2, dhk2, dct2, cd2, _ = rhs_direct(th_mid, hk_mid, ct_mid, u_m, du_ds, m_m, nu_m, gam_t, dgam_ds)
                theta = max(theta + ds_step * dth2, 1e-8)
                Hk = float(np.clip(Hk + ds_step * dhk2, hk_lo, hk_hi))
                if tr_started and use_ctau_lag:
                    ctau_sqrt = float(np.clip(ctau_sqrt + ds_step * dct2, 1e-3, 0.30))
                cd_last = cd2

            if not tr_started:
                tu_frac_loc = np.clip(tu_loc / 100.0, 0.0005, 0.12)
                N_crit_loc = float(np.clip(-8.43 - 2.4 * np.log(tu_frac_loc), 1.8, 9.0))
                n_amp += ds_step * drela_en_amplification_rate(Hk, re1, theta)

                K_accel = (nu_m / max(u_m**2, 1e-6)) * du_ds
                lam_th = (theta**2 / max(nu_m, 1e-12)) * du_ds
                bypass_allowed = use_bypass and (tu_loc >= 0.8) and (K_accel < 3.0e-6) and (lam_th < 0.05)
                re_tr_bypass = mayle_ags_bypass_re_theta(tu_loc, lam_th) if bypass_allowed else 1e9

                triggered = False
                sep_hk_lim = 6.2 if in_inverse else 3.85
                if n_amp >= N_crit_loc or Hk >= sep_hk_lim:
                    triggered = True
                    tr_mode = "e^N" if n_amp >= N_crit_loc else "sep-tr"
                    apg_mult = float(np.exp(np.clip(-35.0 * lam_th, 0.0, 3.8)))
                    n_hat_sigma = max(2.5e-9, 1.5e-11 * (max(tu_loc, 0.5) ** 1.75) * apg_mult)
                elif re1 >= re_tr_bypass and i >= 4:
                    triggered = True
                    tr_mode = "bypass"
                    apg_mult = float(np.exp(np.clip(-35.0 * lam_th, 0.0, 3.8)))
                    n_hat_sigma = max(1.5e-9, 1.5e-11 * (max(tu_loc, 0.5) ** 1.75) * apg_mult)

                if triggered:
                    tr_started = True
                    s_tr = s_m
                    tr_idx = i + 1
                    _, _, _, _, ct_eq_0, _, _ = drela_turbulent_closures_3eq(Hk, re1, m_m, ctau_sqrt=None)
                    init_factor = float(np.clip(1.8 * np.exp(-3.3 / max(Hk - 1.0, 0.2)), 0.25, 0.90))
                    ctau_sqrt = float(np.clip(ct_eq_0 * init_factor, 1e-3, 0.30))

        if (not swbli_applied) and swbli_idx > 0 and (i + 1) >= swbli_idx:
            swbli_applied = True
            dM_sh = max(M_sh_loc - 1.0, 0.0)
            if not tr_started:
                tr_started = True
                s_tr = s[i + 1]
                tr_idx = i + 1
                tr_mode = "shock-tr"
                n_hat_sigma = 5.0e-8
                re_sh = max(U[i + 1] * theta / max(nu_e[i + 1], 1e-12), 150.0)
                _, _, _, _, ct_eq_sh, _, _ = drela_turbulent_closures_3eq(Hk, re_sh, M[i + 1], ctau_sqrt=None)
                ctau_sqrt = float(np.clip(ct_eq_sh * 0.55, 1e-3, 0.30))
            theta *= 1.0 + 0.85 * (dM_sh**1.5) * (Hk / 1.5)
            Hk = float(np.clip(Hk + 1.6 * (dM_sh**1.2), 1.15, 3.8))

        theta_arr[i + 1] = theta
        Hk_arr[i + 1] = Hk
        Cd_arr[i + 1] = cd_last
        gamma_t_arr[i + 1] = gam_t
        ctau_arr[i + 1] = ctau_sqrt**2 if tr_started else 0.0
        Ue_inv_arr[i + 1] = u_inv_cur if in_inverse else U[i + 1]
        inv_mask[i + 1] = in_inverse

    H_te = drela_H_from_Hk(Hk, M[-1])
    return {
        "theta_te": theta,
        "dstar_te": H_te * theta,
        "H_te": H_te,
        "Hk_te": Hk,
        "tr_frac": float(s[tr_idx] / max(s[-1], 1e-9)),
        "tr_mode": tr_mode,
        "is_turb": tr_started,
        "theta_arr": theta_arr,
        "Hk_arr": Hk_arr,
        "Cd_arr": Cd_arr,
        "gamma_t_arr": gamma_t_arr,
        "Ue_inv_arr": Ue_inv_arr,
        "inv_mask": inv_mask,
    }
