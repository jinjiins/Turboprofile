# turboprofile

First-principles 2D subsonic-to-transonic turbine cascade profile loss solver. Predicts 2D total pressure loss $Y_{2D}$, boundary-layer state, and exit flow deviation directly from blade coordinates and operating conditions without empirical regime-blending fits.

## Physical Architecture

1. **2-Way Viscous-Inviscid Panel Coupling (`panel_method.py`, `solver.py`)**

   * Periodic Martensen surface-vorticity panel method with Göthert compressibility scaling.

   * Lighthill equivalent surface transpiration $\sigma = \frac{1}{\rho_e}\frac{d(\rho_e U_e \delta^*)}{ds}$ with Carter (1979) semi-inverse relaxation for separated zones.

2. **Drela & Giles (1987) 3-Equation Compressible IBL (`ibl_closures.py`, `ibl_solver.py`)**

   * Solves momentum ($\theta$), kinetic energy shape factor ($H^*$), and non-equilibrium shear-stress lag ($C_\tau^{1/2}$), with nonsingular inverse-mode switching across the Goldstein separation singularity ($H_k = 4.0$).

   * **Batchelor & Proudman (1954) RDT** local turbulence intensity $Tu_{\text{loc}}(s)$, dual transition onset ($e^N$ + Mayle/AGS bypass with acceleration suppression $K < 3\times 10^{-6}$), and Narasimha finite-length intermittency $\gamma_t(s)$.

3. **Mixing, Base Pressure, Choking & Shocks (`transonic_loss.py`)**

   * Senior & Miller (2023) Eq. (12) profile loss decomposition (momentum, TE blockage, base pressure).

   * $\theta_{\text{TE}}/t_{te}$-damped and uncovered-turning-aware base pressure $c^*_{pb}(M_2)$.

   * Choked-throat inlet Mach freezing ($M_2 \ge 1$), supersonic exit deviation $\beta_2(M_2)$, Rankine–Hugoniot TE fishtail oblique shock, and local supersonic pocket recompression shock + SWBLI.

## Quickstart

```
pip install -e ".[dev]"
pytest
python3 benchmarks/run_validation.py
python3 benchmarks/run_diverse_shapes.py

```

## Minimal Python Usage

```
from turboprofile import load_blade_coordinates, solve_profile_loss

x, y, geom = load_blade_coordinates("benchmarks/data/t106a_like.dat", beta1_deg=37.7)
res = solve_profile_loss(x, y, geom, pitch=0.799 * geom["chord"], M2_exit=0.404, Re_c=1.6e5, Tu_pct=4.0)
print(f"Y_2D = {res['Y_2d']:.4f}, Tr = {res['tr_frac']:.2f} ({res['tr_mode']}), Hk_TE = {res['Hk_te']:.2f}")

```

## Validated Benchmark Accuracy

| Benchmark Case | `turboprofile` RMSE | Kacker–Okapuu (1982) RMSE | 
| ----- | ----- | ----- | 
| 1\. T106A-like LPT ($Re_c$ lapse) | **4.6%** | 35.5% | 
| 2\. LS89-like HPT NGV ($M_2$ subsonic–transonic) | **9.1%** | 28.0% | 
| 3\. Kiock-like Rotor ($t/c$ sweep) | 23.6% | 12.8% | 
| 4\. Off-Design Incidence Bucket ($i = \pm 15^\circ$) | **9.5%** | — |

## References

Batchelor, G. K., & Proudman, I. (1954). The effect of rapid distortion of a fluid in turbulent motion. *The Quarterly Journal of Mechanics and Applied Mathematics*, *7*(1), 83–103. https://doi.org/10.1093/qjmam/7.1.83

Carter, J. E. (1979). A new boundary-layer inviscid iteration technique for separated flow. *12th Fluid and Plasma Dynamics Conference*, AIAA Paper 79-1450. https://doi.org/10.2514/6.1979-1450

Delery, J., Marvin, J. G., & Reshotko, E. (1986). *Shock-wave boundary layer interactions* (AGARDograph No. 280). NATO Advisory Group for Aerospace Research and Development. https://doi.org/10.14339/AGARD-AG-280

Denton, J. D. (1993). Loss mechanisms in turbomachines. *Journal of Turbomachinery*, *115*(4), 621–656.

Drela, M., & Giles, M. B. (1987). Viscous-inviscid analysis of transonic and low Reynolds number airfoils. *AIAA Journal*, *25*(10), 1347–1355. https://doi.org/10.2514/3.9789

Kacker, S. C., & Okapuu, U. (1982). A mean line prediction method for axial flow turbine efficiency. *Journal of Engineering for Power*, *104*(1), 111–119. https://doi.org/10.1115/1.3227240

Mayle, R. E. (1991). The 1991 IGTI Scholar Lecture: The role of laminar-turbulent transition in gas turbine engines. *Journal of Turbomachinery*, *113*(4), 509–536. https://doi.org/10.1115/1.2929110

Narasimha, R. (1985). The laminar-turbulent transition zone in the boundary layer. *Progress in Aerospace Sciences*, *22*(1), 29–80.

Senior, A. C., & Miller, R. J. (2024). A data-centric approach to loss mechanisms. *Journal of Turbomachinery*, *146*(4), 041007. https://doi.org/10.1115/1.4064167

Sieverding, C. H., Stanislas, M., & Snoeck, J. (1980). The base pressure problem in transonic turbine cascades. *Journal of Engineering for Power*, *102*(3), 711–718. https://doi.org/10.1115/1.3230330
