# turboprofile

First-principles 2D subsonic-to-transonic turbine cascade profile loss solver. Predicts 2D total pressure loss $Y_{2D}$, boundary-layer state, and exit flow deviation directly from blade coordinates and operating conditions without empirical regime-blending fits.

## Physical Architecture

1. **2-Way Viscous-Inviscid Panel Coupling (`panel_method.py`, `solver.py`)**
   - Periodic Martensen surface-vorticity panel method with Göthert compressibility scaling.
   - Lighthill equivalent surface transpiration $\sigma = \frac{1}{\rho_e}\frac{d(\rho_e U_e \delta^*)}{ds}$ with Carter (1979) semi-inverse relaxation for separated zones.
2. **Drela & Giles (1987) 3-Equation Compressible IBL (`ibl_closures.py`, `ibl_solver.py`)**
   - Solves momentum ($\theta$), kinetic energy shape factor ($H^*$), and non-equilibrium shear-stress lag ($C_\tau^{1/2}$), with nonsingular inverse-mode switching across the Goldstein separation singularity ($H_k = 4.0$).
   - **Batchelor & Proudman (1954) RDT** local turbulence intensity $Tu_{\text{loc}}(s)$, dual transition onset ($e^N$ + Mayle/AGS bypass with acceleration suppression $K < 3\times 10^{-6}$), and Narasimha finite-length intermittency $\gamma_t(s)$.
3. **Mixing, Base Pressure, Choking & Shocks (`transonic_loss.py`)**
   - Senior & Miller (2023) Eq. (12) profile loss decomposition (momentum, TE blockage, base pressure).
   - $\theta_{\text{TE}}/t_{te}$-damped and uncovered-turning-aware base pressure $c^*_{pb}(M_2)$.
   - Choked-throat inlet Mach freezing ($M_2 \ge 1$), supersonic exit deviation $\beta_2(M_2)$, Rankine–Hugoniot TE fishtail oblique shock, and local supersonic pocket recompression shock + SWBLI.

## Quickstart

```bash
pip install -e ".[dev]"
pytest
python3 benchmarks/run_validation.py
python3 benchmarks/run_diverse_shapes.py
```

## Minimal Python Usage

```python
from turboprofile import load_blade_coordinates, solve_profile_loss

x, y, geom = load_blade_coordinates("benchmarks/data/t106a_like.dat", beta1_deg=37.7)
res = solve_profile_loss(x, y, geom, pitch=0.799 * geom["chord"], M2_exit=0.404, Re_c=1.6e5, Tu_pct=4.0)
print(f"Y_2D = {res['Y_2d']:.4f}, Tr = {res['tr_frac']:.2f} ({res['tr_mode']}), Hk_TE = {res['Hk_te']:.2f}")
```

## Validated Benchmark Accuracy

| Benchmark Case | `turboprofile` RMSE | Kacker–Okapuu (1982) RMSE |
| :--- | :---: | :---: |
| 1. T106A-like LPT ($Re_c$ lapse) | **4.6%** | 35.5% |
| 2. LS89-like HPT NGV ($M_2$ subsonic–transonic) | **9.1%** | 28.0% |
| 3. Kiock-like Rotor ($t/c$ sweep) | 23.6% | 12.8% |
| 4. Off-Design Incidence Bucket ($i = \pm 15^\circ$) | **9.5%** | — |
