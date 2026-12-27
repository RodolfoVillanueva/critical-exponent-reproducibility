# Optional Standalone Reproduction Module — Supplement Section S25.1

**Scope:** Initialization sensitivity and multi-start robustness of the fixed-$T_c$ Modified Arrott Plot (MAP) operator (Supplement Section S25.1, Table S48, row-1975 counterfactual, branch characterization, synthetic truth recovery, claims C1–C6, and exact adversarial envelope).

This directory (`s25/`) is an **optional, self-contained add-on** to the standalone reproducibility package (`v1.0`). It runs **completely offline** without Git or any external research repository, using only Python and the dependencies already listed in the package's `requirements.txt` (`numpy`, `scipy`, `matplotlib`, `pytest`). It never modifies `reproduccion/`, solver tolerances (`MAX_ITER`, `TOL_FP`, `TOL_HYBR`), `evaluate_admissibility`, `inputs/`, or `reference/`.

---

## 1. Directory Contents

| File | Role |
|---|---|
| `PROTOCOL_S25_1.md` | Self-contained specification of the preregistered 17-start protocol (original frozen SHA-256 `fec1d5c7f408a86bc2f2fdd5fb797d20546c6a4f3841cf809c5e8014dda56de8`, 10,079 bytes), clustering, and P1/P2 tie-breaking rules. |
| `reference_s25_1.json` | Archived numerical targets from the frozen reference environment used strictly for post-run verification by `compare_s25_reference.py` (never read during computation). |
| `run_s25.py` | Unified cross-platform CLI entry point (`--controls-only`, `--fast`, `--full`, `--post-only`, `--compare-only`). |
| `_common.py` | Shared V3 isotherm reconstruction, downstream derivation, CSV/JSON I/O, and external output-directory guard. |
| `contrafactual_1975.py` | Row-1975 (`S2a/V-C/G-exp/kappa_0.05`, $T_c = 21.75\text{ K}$, `20–40` kOe) counterfactual, Figure S2 comparison, and `--control-only` byte-exact control. |
| `multiarranque_sintetico.py` | Deterministic 17-start sweep over all 2,254 synthetic V3 rows (plus `--only-official` control mode). |
| `multiarranque_experimental.py` | Deterministic 17-start sweep over all 42 experimental fits (21 $T_c$ nodes $\times$ 2 field windows, P1 and P2, plus `--only-official` control mode). |
| `caracterizar_ramas.py` | Direct evaluation (no re-optimization), central-difference Jacobians ($\mathrm{cond}(J_F)$, $\rho(J_\Phi)$), $T_c$-grid continuity, and physical-box descriptors for all multiplicity rows. |
| `recuperacion_verdad.py` | Post-selection synthetic truth-recovery metrics comparing Official (A), Multi-start P1 (B), and Multi-start P2 (C). |
| `matriz_s19_c1_c6.py` | Table S19 / Table S48 comparison (Ref, CF1975, P1, P2) and Claims Matrix C1–C6 across all four variants. |
| `envolvente_robustez.py` | Exact exhaustive adversarial envelope of $K_{\mathrm{global}}$ and the C2 margin over all coherent root selections ($2,254 + 42 = 2,296$ rows). |
| `compare_s25_reference.py` | Numerical contrast of newly computed outputs against `reference_s25_1.json`. |
| `tests/test_s25.py` | Fast `pytest` verification suite (hygiene, protocol invariants, clustering, envelope math, fast live controls/counterfactual/experimental checks, and comparator negative tests). |

---

## 2. Prerequisites and External Output Directory

Activate the same Python 3.14 virtual environment created for the main package (`requirements.txt`). Never invoke Python with `-O`.

All commands **require an external output directory** via `--out-dir <path>`. For safety, every script refuses to write inside `s25/`, `inputs/`, `reproduccion/`, `reference/`, `tools/`, or `tests/`, or into the package root itself.

By default, scripts read inputs from `<package_root>/inputs/` and baseline V3 tables from `<package_root>/reference/`. To compare against your own freshly computed `--full` output instead of `reference/`, pass `--ref-dir <path/to/output>`.

---

## 3. Unified CLI Usage (`s25/run_s25.py`)

Run from the root of the standalone package (replace `<external_out>` with any writable directory outside the read-only package folders, e.g., `../s25_output` or `output_s25`):

### 3.1 Fast Verification (~15 seconds)

Runs mandatory byte-exact controls (`contrafactual_1975 --control-only`, `multiarranque_experimental --only-official`), the row-1975 counterfactual (including Figure S2 comparison), the 17-start experimental sweep (42 fits), and fast numerical contrast against `reference_s25_1.json`:

```bash
python -B s25/run_s25.py --fast --out-dir output_s25
```

### 3.2 Controls Only (~3 seconds; ~20–30 seconds with `--include-synthetic-control`)

```bash
python -B s25/run_s25.py --controls-only --out-dir output_s25
python -B s25/run_s25.py --controls-only --include-synthetic-control --workers 8 --out-dir output_s25
```

### 3.3 Full S25.1 End-to-End Reproduction (~5–8 minutes with 8 workers; ~30 minutes on 1 core)

Runs all controls, the row-1975 counterfactual, the 17-start experimental sweep (42 fits), the 17-start synthetic sweep (2,254 rows), branch characterization, truth recovery, Table S19 / C1–C6 matrices, exact adversarial envelope, and full numerical contrast against `reference_s25_1.json`:

```bash
python -B s25/run_s25.py --full --workers 8 --out-dir output_s25
```

### 3.4 Downstream Re-Analysis or Comparison Only

```bash
python -B s25/run_s25.py --post-only --out-dir output_s25
python -B s25/run_s25.py --compare-only --out-dir output_s25
```

Pass `--strict-compare` to tighten floating-point verification from default cross-platform numerical equivalence (`rtol=1e-4, atol=1e-5`) to `rtol=1e-9, atol=1e-12` (reference environment).

---

## 4. Running the `pytest` Suite (~15 seconds)

The test suite verifies module hygiene, protocol/clustering invariants, exact envelope algebra, live byte-exact controls, row-1975 counterfactual, experimental 42-fit 17-start sweep, and comparator negative tests (without running the heavy 2,254-row 17-start sweep):

```bash
pytest -q s25/tests/test_s25.py
```

---

## 5. Direct Invocation of Individual Scripts

Each stage can also be executed directly:

```bash
python -B s25/contrafactual_1975.py --control-only --out-dir output_s25/contrafactual_control
python -B s25/contrafactual_1975.py --out-dir output_s25/contrafactual
python -B s25/multiarranque_experimental.py --only-official --out-dir output_s25/exp_control
python -B s25/multiarranque_experimental.py --out-dir output_s25/exp
python -B s25/multiarranque_sintetico.py --only-official --workers 8 --out-dir output_s25/multiarranque_control
python -B s25/multiarranque_sintetico.py --workers 8 --out-dir output_s25/multiarranque
python -B s25/caracterizar_ramas.py --ms-dir output_s25/multiarranque --exp-dir output_s25/exp --out-dir output_s25/caracterizacion
python -B s25/recuperacion_verdad.py --ms-dir output_s25/multiarranque --out-dir output_s25/caracterizacion
python -B s25/matriz_s19_c1_c6.py --cf-dir output_s25/contrafactual --ms-dir output_s25/multiarranque --exp-dir output_s25/exp --out-dir output_s25/caracterizacion
python -B s25/envolvente_robustez.py --ms-dir output_s25/multiarranque --exp-dir output_s25/exp --out-dir output_s25/caracterizacion
python -B s25/compare_s25_reference.py --out-dir output_s25 --scope full
```

---

## 6. Cross-Platform Numerical Equivalence Note

As documented in Supplement Section S25.2 and the main package `README.md`, byte-for-byte identity of every solver trajectory is tied to the frozen Windows 11 / Python 3.14 reference environment. On Linux, macOS, or other CPU/SIMD architectures, `compare_s25_reference.py` verifies exact integer counts, $K_{\mathrm{global}}$, support-size distributions, C1–C6 classifications, and all floating-point quantities within numerical equivalence tolerances (`rtol=1e-4, atol=1e-5` by default).
