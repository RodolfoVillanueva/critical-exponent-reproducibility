# Preregistered Protocol — MAP Optimizer Initialization Robustness (Supplement Section S25.1)

**Original preregistered protocol SHA-256:** `fec1d5c7f408a86bc2f2fdd5fb797d20546c6a4f3841cf809c5e8014dda56de8` (`10,079` bytes, frozen prior to executing the experimental robustness runs).
**Scope:** Optional standalone reproduction module (`s25/`). Never modifies `reproduccion/`, solver tolerances (`MAX_ITER`, `TOL_FP`, `TOL_HYBR`), `evaluate_admissibility`, inputs, or archived `reference/` outputs.

---

## 1. Objective Function and Secondary Tie-Breaker

For each row `(escenario, verdad, grilla, variante, Tc, ventana)` of the synthetic V3 grid (`2,254` rows) or experimental sweep (`21` $T_c$ nodes $\times$ `2` field windows = `42` rows), let $\Phi(\beta, \gamma) = (\Phi_\beta(\beta, \gamma), \Phi_\gamma(\beta, \gamma))$ be the single-step MAP operator `reproduccion._map._map_single_step` evaluated with `tc_mode="fijo_impreso"` at `Tc`.

1. **Fixed-point residual ($r_{\mathrm{FP}}$):**
   $$r_{\mathrm{FP}}(\beta, \gamma) = \max\!\left(\left|\Phi_\beta(\beta, \gamma) - \beta\right|,\; \left|\Phi_\gamma(\beta, \gamma) - \gamma\right|\right).$$
2. **Normalized log-log residual sum of squares (`rss_norm`):**
   $$\mathrm{rss}_{\mathrm{norm}}(\beta, \gamma) = \frac{1}{2}\left(\frac{\mathrm{RSS}_{M_s}}{n_{\mathrm{below}}} + \frac{\mathrm{RSS}_{\chi}}{n_{\mathrm{above}}}\right),$$
   computed from the ordinary least-squares log-log regressions $\ln M_s$ vs. $\ln(T_c - T)$ and $\ln \chi_0^{-1}$ vs. $\ln(T - T_c)$ identically to `reproduccion._map._fit_power_laws_fixed_tc`.

---

## 2. Deterministic 17-Start Grid

Every row is solved from the same fixed, deterministic set of **17 starting points** $(\beta_0, \gamma_0)$ with zero randomness:

- **Official start (`seed_idx = 0`):** $(\beta_0, \gamma_0) = (0.365, 1.386)$ (`BETA0, GAMMA0`).
- **Cartesian $4 \times 4$ grid (`seed_idx = 1..16`):**
  $$\beta_0 \in \{0.10,\; 0.25,\; 0.40,\; 0.65\} \;\times\; \gamma_0 \in \{0.40,\; 0.90,\; 1.40,\; 2.20\}$$
  in fixed lexicographical order ($\beta_0$ outer, $\gamma_0$ inner).

This grid spans all standard universality classes and reference seeds documented in `reproduccion/_bloques.py`, well inside both the bounded physical domain $[0.05, 1.50] \times [0.20, 3.00]$ and the hard solver bounds `BETA_RANGE = (0.02, 5.0)`, `GAMMA_RANGE = (0.05, 10.0)`.

---

## 3. Convergence Criterion

Each start invokes `reproduccion._map.fit_map_iterativo` with `tc_mode="fijo_impreso"`, `tc_fixed=float(Tc)`, `beta_0=b0`, `gamma_0=g0`, and unmodified official parameters (`MAX_ITER = 100`, `TOL_FP = 1e-4`, `TOL_HYBR = 1e-5`, `DB_MAX = 0.20`, `DG_MAX = 0.40`). A start is converged iff `converged == True` (`residual_fp <= 1e-4`). No additional conditioning or $R^2$ filters are introduced.

---

## 4. Order-Independent Fixed-Point Clustering

All converged starts for a row are partitioned into distinct fixed points via connected components (union-find) under the Chebyshev ($L_\infty$) threshold:
$$d_\infty\!\big((\beta_1, \gamma_1), (\beta_2, \gamma_2)\big) = \max\!\left(|\beta_1 - \beta_2|,\; |\gamma_1 - \gamma_2|\right) \le \varepsilon_{\mathrm{cluster}} = 10^{-3},$$
matching `EPS_RAIZ = 1e-3` in `reproduccion/_bloques.py`.

---

## 5. Selection and Tie-Breaking Rules (P1 Preregistered; P2 Post-Hoc Sensitivity)

- **P1 (preregistered rule):** among distinct fixed-point clusters, select the representative minimizing the strict lexicographical tuple $(r_{\mathrm{FP}}, \mathrm{rss}_{\mathrm{norm}}, \mathrm{min\_seed\_idx})$.
- **P2 (post-hoc sensitivity rule):** select the representative minimizing $(\mathrm{rss}_{\mathrm{norm}}, r_{\mathrm{FP}}, \mathrm{min\_seed\_idx})$. Declared explicitly as a post-hoc sensitivity check conducted after inspecting P1 results (resolving tie-breaking defect D1 on 7 of 2,254 rows).
- **Strict prohibition:** neither P1 nor P2 consults `evaluate_admissibility`, companion-window admissibility, or generating truths during selection.
- **No converged start:** retain the official `seed_idx = 0` record (`converged = False`, `admisible = False`).

---

## 6. Post-Selection Admissibility and Mandatory Control Checks

1. `reproduccion._map.evaluate_admissibility` is evaluated strictly **after** selection.
2. **Control checks:**
   - `contrafactual_1975.py --control-only` must reproduce all 6 derived V3 CSVs byte-for-byte against `reference/datos/v3/`.
   - `multiarranque_experimental.py --only-official` must reproduce `reference/datos/v3/perfil_D_exp.csv` byte-for-byte.
   - `multiarranque_sintetico.py --only-official` must reproduce `reference/datos/v3/admisibilidad.csv` (and all 6 derived V3 CSVs) byte-for-byte in the reference environment.
