# Standalone Reproducibility Package

**Article:** *Nominal precision, stability, and predictive transfer in critical-exponent analysis of layered magnets*
**Package version:** `v1.0` (scientific baseline `v0.21` / `bd49c9b2edbbeff4a421bad84bde3de541a5be08`)

---

## 1. Overview

This standalone package reproduces **all 17 canonical scientific computation blocks**, **all 6 main figures (PDF + PNG)**, **all 5 supplemental figures (PDF + PNG)**, **all publication and supplemental tables (I, II.A, II.B, S6–S13, S22)**, and the **scientific `pytest` test suite** completely **offline**, without modifying any algorithms, numerical parameters, random seeds, replica counts, tolerances, or scientific output formats from `v0.21`.

Manuscript prose and REVTeX/LaTeX compilation (`MANUSCRIPT.*`, `SUPPLEMENT.*`, `references.bib`, `render.py`) remain in the private editorial repository.

### Package Layout

- `inputs/` — All 8 required input datasets:
  - `isotermas_fig1.csv` — $\text{EuIn}_2\text{P}_2$ magnetization isotherms ($H \parallel c$ and $H \parallel ab$) extracted from Zenodo `10.5281/zenodo.19040387` (CC BY 4.0; see `THIRD_PARTY.md`).
  - `rho_euin2p2.json` — Crystallographic parameters ($a$, $c$, $Z$), physical constants (SI 2019 / CODATA 2022), standard atomic weights (IUPAC 2021), and density for $\text{EuIn}_2\text{P}_2$.
  - `tabla1_4bloques_cotejo.csv`, `widom_barras_4bloques.csv` — Compiled published critical exponents and uncertainty bars for $\text{EuIn}_2 X_2$ (block `V2`).
  - `widom_entradas_12_unidades_consolidadas_v0.2.csv`, `c2_primary_audit_recount_v0.2.csv`, `correspondencia_semantica_v0.11.csv` — Documentary census inputs (blocks `V1`, `GEOMETRIA`, `DOCUMENTAL`).
  - `cond03_1_sintetico.csv` — Synthetic reference table used by `reproduccion/verificar.py` and `tests/test_v3_v4_map_completos.py`.
- `reproduccion/` — Deterministic scientific computation modules (`ejecutar.py`, `verificar.py`), figure/table generators (`figuras_tablas.py`, `figuras_suplementarias.py`, `tabla_s15.py`), and internal engines.
- `tests/` — Scientific `pytest` suite (`conftest.py` + 29 test modules: 10 quick, 19 full).
- `tools/` — Cross-platform standard-library utilities:
  - `tools/reproduce.py` — Unified cross-platform entry point (`--quick`, `--figures-from-reference`, `--full`, `--tests {quick,full}`).
  - `tools/run.py` — Offline audited computation runner (`python -I -B`, network blocked, filesystem audit hook).
  - `tools/compare_reference.py` — Data reference comparator against `reference/datos/` with `--equivalence {strict,numeric}`, declarative family tolerances (`tools/tolerances.json`), and field-by-field provenance diff classification.
  - `tools/compare_outputs.py` — Comparator for regenerated figures and tables with `--equivalence {strict,numeric}` (PNG pixel decoding via stdlib `zlib`/`struct`; PDF metadata-stripped identity in `strict` and PyMuPDF render verification in `numeric`).
  - `tools/render_pdf_compare.py` — Render-based PDF figure comparator using optional PyMuPDF (`fitz`, installed via `requirements-verify.txt`).
  - `tools/tolerances.json` — Declarative cross-platform numerical equivalence tolerances by family.
  - `tools/extract_fig1.py` — Optional deterministic extractor reconstructing `isotermas_fig1.csv` from the primary Zenodo XLSX workbook.
- `reference/` — Archived `v0.21` reference outputs (`reference/datos/`, `reference/figuras/`, `reference/figuras_suplementarias/`, `reference/tablas/`, `reference/verificacion/procedencia.json`) used strictly for post-run verification (or `--figures-from-reference`), never read during computation.
- `requirements.txt` — Pinned reference Python dependencies for scientific reproduction.
- `requirements-verify.txt` — Optional verification-only dependency (`PyMuPDF`) for render-based PDF figure comparison in `--equivalence numeric` mode (not required for scientific computation).
- `LICENSE`, `DATA_LICENSE.md`, `THIRD_PARTY.md`, `PATCHES.md`, `MANIFEST.sha256`.

---

## 2. Installation and Environment Setup

### Required Python Version and Pinned Dependencies

**Python 3.14 is required.** The pinned dependency versions in `requirements.txt` (in particular `numpy==2.5.1`) do **not** have prebuilt binary wheels for Python 3.15, and building them from source fails on Windows/PowerShell.

Pinned reference versions in `requirements.txt`:

- `numpy==2.5.1`
- `scipy==1.18.0`
- `matplotlib==3.11.0`
- `pytest==9.2.0`

Network access is only needed once to install dependencies; all reproduction commands run completely **offline**.

> **Platform verification status:** **Windows (PowerShell) with Python 3.14** is the byte-for-byte reference environment (`--equivalence strict`). Cross-platform verification on **Linux and macOS** uses `--equivalence numeric` (see Section 4.1 below) with optional `requirements-verify.txt` (`PyMuPDF`) for render-based PDF verification.

### Create Virtual Environment and Install Dependencies

**Windows (PowerShell):**

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install -r requirements.txt
```

> **Windows PowerShell execution policy note:** If `Activate.ps1` is blocked by the PowerShell execution policy, allow scripts for the current session only with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` before activating, or skip activation and invoke `.\.venv\Scripts\python.exe` directly for all commands below.

**macOS / Linux (bash/zsh, numerical verification):**

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python --version
python -m pip install -r requirements.txt
```

After activating `.venv`, verify that `python --version` prints `Python 3.14.x` before running `pip install -r requirements.txt`.

### Environment Check and Unpinned Versions

At startup, `tools/reproduce.py` checks that the active Python version is `3.14` and that `numpy`, `scipy`, `matplotlib`, and `pytest` match the exact versions pinned in `requirements.txt`. If Python or any dependency does not match (or is missing), it exits immediately with a non-zero status and instructions on what to install.

Execution with other Python or library versions may still work if you pass `--allow-unpinned-env` to `tools/reproduce.py`, **but such a run is not an official reproduction of the paper**:

- The script prints a visible warning at startup and in the final summary, marks the final status as `[UNOFFICIAL: unpinned environment]`, and records `"env_pinned": false` and `"run_classification": "unofficial_unpinned_environment"` in the JSON report.
- Byte-for-byte identity with `reference/` is **not guaranteed**. Different library versions can change the last digits of numerical results or the bytes of generated figures. Under this option such differences are expected and are **not, by themselves, evidence of a scientific error**.
- Results obtained this way should not be cited as a reproduction of the paper. For an official reproduction, use Python 3.14 with the exact versions pinned in `requirements.txt` (the JSON report then shows `"run_classification": "official_pinned_environment"`).
- The option does not relax anything else: if a required library is missing from the isolated (`-I`) environment, the script still stops early with a clear message.

> **Important:** Never invoke Python with `-O` (optimized mode disables assertions). All tools enforce `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` automatically.

---

## 3. Unified Reproduction Entry Point (`tools/reproduce.py`)

Run all commands below from the package root directory. By default, outputs are written to `output/` (overridable via `--output-dir <path>`). Every mode prints a final summary with real counts and exits with a **non-zero code** upon any unexpected difference or failure.

### 3.1 Quick Scientific Verification (~20 seconds)

Runs the fast canonical blocks (`V1`, `V2`, `V4`, `GEOMETRIA`, `DOCUMENTAL`, `MONOTONIA`) offline via `tools/run.py` and compares all generated files against `reference/`:

**Windows (PowerShell) / macOS / Linux:**

```bash
python tools/reproduce.py --quick
```

### 3.2 Figures and Tables from Archived Reference Data (~1–2 minutes)

Copies `reference/datos/` into `output/datos/` (without recomputing heavy Monte Carlo / optimization blocks), regenerates all 6 main figures (PDF + PNG), all 5 supplemental figures (PDF + PNG), and all 25 table files (Tables I, II.A, II.B, S6, S7, S8, S10, S12, S13, S22), and verifies every file with `tools/compare_outputs.py`:

```bash
python tools/reproduce.py --figures-from-reference
```

### 3.3 Full End-to-End Reproduction (about 1.5–2 hours on a typical laptop)

Recomputes all 17 canonical blocks from scratch offline, verifies all 148 `datos/` files against `reference/datos/`, runs `reproduccion/verificar.py`, regenerates all figures and tables from the freshly computed `output/datos/`, and verifies all 47 figure/table outputs against `reference/` (measured 1.6 h / 5760 s on Windows 11 with Python 3.14.10: 3547 s for the 17 blocks plus 2183 s for `reproduccion/verificar.py`):

```bash
python tools/reproduce.py --full
```

### 3.4 Running the `pytest` Suite

- **Quick tests** (10 test modules, ~4 minutes, runs without a completed 17-block run):
  ```bash
  python tools/reproduce.py --tests quick
  ```
- **Full test suite** (all 29 included test modules, ~13 additional minutes; requires a completed `--full` run in `output/`):
  ```bash
  python tools/reproduce.py --tests full
  ```

---

## 4. Direct Lower-Level Tools

The individual utilities remain directly invocable:

- **Offline audited computation runner:**
  ```bash
  python tools/run.py --bloques V1,V2,GEOMETRIA,DOCUMENTAL
  python tools/run.py
  ```
- **Data reference comparator:**
  ```bash
  python tools/compare_reference.py --actual-dir output --reference-dir reference --full
  ```
- **Figures and tables comparator:**
  ```bash
  python tools/compare_outputs.py --actual-dir output --reference-dir reference
  ```
  - Tables: exact bytes or declared `CRLF->LF` normalization only.
  - PNG: exact bytes or exact pixel-for-pixel identity decoded with Python stdlib (`zlib`/`struct`, 0 channel tolerance).
  - PDF: exact bytes or identity after stripping only declared date/ID/producer metadata (`/CreationDate`, `/ModDate`, `/Producer`, `/Creator`, `/ID`); any other PDF difference is reported as `diferencia_pdf` and fails with exit code `1`.
- **Internal numerical verifier (after `--full`):**
  - macOS / Linux:
    ```bash
    CEI_OUTPUT_DIR=output python -B reproduccion/verificar.py
    ```
  - Windows (PowerShell):
    ```powershell
    $env:CEI_OUTPUT_DIR = "output"; python -B reproduccion/verificar.py
    ```

### 4.1 Reproducibility Criterion and Cross-Platform Equivalence (`--equivalence {strict,numeric}`)

**Frozen reference environment (byte-for-byte identity).** Byte-for-byte binary identity (`--equivalence strict`) is tied to the **frozen reference environment**: Windows 11 local (`Intel Core Ultra 7 265U`, `ucrtbase 10.0.26100.10248`), Python `3.14.10`, `numpy==2.5.1`, `scipy==1.18.0` (`scipy-openblas 0.3.33.112.0`), `matplotlib==3.11.0`, and `pytest==9.2.0` (single-threaded BLAS). In this environment, all scientific data outputs match `reference/datos/` byte for byte (excluding the two structured provenance files documented below).

**Other platforms (numerical equivalence).** On other operating systems, CPU SIMD instruction sets (e.g., AVX-512), or system C math libraries (Linux `glibc`, macOS `libSystem`, cloud Windows Server), identical pinned Python/NumPy/SciPy/Matplotlib versions achieve **numerical equivalence** (`--equivalence numeric`) rather than binary identity. All published scientific results—pairs, $K_s$, $K_{\mathrm{global}}$, support-size distributions, figures, and printed tables—coincide to published precision. `tools/reproduce.py`, `tools/compare_reference.py`, and `tools/compare_outputs.py` expose `--equivalence {strict,numeric}`:

- **Default mode:** `strict` on Windows (`sys.platform == "win32"`), `numeric` on Linux and macOS. Both the active mode and platform are recorded in every JSON report.
- **Four explicit comparison classes** (in addition to the documented administrative provenance classes `eliminado_administrativo`, `ruta_reubicada`, and `agregado_calculo_densidad`):
  1. `identidad_binaria` — Exact byte-for-byte SHA-256 identity. Passes in `strict` and `numeric`.
  2. `igualdad_normalizada` — Identical after declared non-semantic normalization only (CRLF ↔ LF line endings, zero-pixel-diff PNG recompression, or stripped PDF `/CreationDate`, `/ModDate`, `/Producer`, `/Creator`, `/ID` metadata), with zero token changes. Passes in `numeric` (and for tables/PNG/PDF in `compare_outputs.py` under `strict`).
  3. `equivalencia_numerica` — Every non-numeric token and exact integer is identical, and every floating-point value lies within its declared family tolerance (`|actual - ref| <= atol + rtol * |ref|`) in **`tools/tolerances.json`** (for figures, identical dimensions/color mode, `max_channel_diff <= 5`, and `diff_pixel_fraction <= 0.001`). Passes in `numeric` only; **fails in `strict`**.
  4. `discrepancia_real` — Any other difference (missing/extra file, non-numeric or integer mismatch, numeric deviation exceeding family tolerance, printed-table digit change, or displaced figure element). **Always fails**, unless the exact key-matched row, column, and observed platform value are explicitly registered in **`tools/known_platform_discrepancies.json`** (in `numeric` mode only, never in `strict` mode), in which case it is reported as `discrepancia_real` with `documentada: true` (`PASS_CON_DISCREPANCIAS_DOCUMENTADAS`).
- **Declarative tolerances (`tools/tolerances.json`):** Tolerances are defined per scientific/numerical family (`exacta`, `diagnostico_nfev`, `diagnostico_status_convergido`, `diagnostico_hash_innovaciones`, `hash_embebido_de_salida`, `desempate_arranques`, `intento_no_seleccionado_o_no_convergido`, `exponentes_y_parametros` — including V3 peak-to-peak amplitudes `A_pp*` as functionals of fitted $\gamma$ exponents — `residuos_y_predicciones_seleccionadas`, `reduccion_rss_cancelacion`, `redondeo_frontera_md`, `prefactores_ajuste`, `prefactores_extremos_perfil_tc`, `optimizador_diagnostico_convergencia`, `piso_ruido_maquina`, `piso_ruido_curvatura_exacta`, `tablas_impresas`, `figuras_raster`) with explicit scientific justifications. Any unassigned floating-point column falls into the strict `por_defecto` family (`rtol = 1e-12`, `atol = 0`) so missing rules are never hidden.
- **Known platform discrepancies (`tools/known_platform_discrepancies.json`):** Explicitly registers by key (never by line position) the 6 exploratory `datos/map/desmagnetizacion_barrido.csv` rows (`KPD-MAP-BARRIDO-01..06`) and the 7 sensitive `datos/v3/admisibilidad.csv` rows (`KPD-V3-ADM-01..07`, reference rows 3, 99, 108, 297, 1975, 1993, and 1994), none of which affects any published figure, table, or summary. Any unlisted row, unlisted column, or unrecorded value fails immediately.
- **PDF render verification (`requirements-verify.txt`):** In `--equivalence numeric` mode, PDFs whose binary streams differ beyond metadata are rasterized page-by-page at 150 DPI via `tools/render_pdf_compare.py` (using `PyMuPDF` / `fitz`, installed separately via `python -m pip install -r requirements-verify.txt`). If `PyMuPDF` is not installed, such PDFs are classified as `no_verificado_render` and fail with exit code `1`.

### Documented Provenance Differences (`compare_reference.py`)

All scientific outputs match `reference/datos/` **byte for byte**, with only two explicitly documented provenance files differing in structured fields:
- `datos/monotonia/procedencia_densidad.json`: private quarantine receipt removed (`eliminado_administrativo`) and reproducible crystallographic density calculation added (`agregado_calculo_densidad`, verified within $5\times 10^{-6}\text{ g/cm}^3$ of $5.77862\text{ g/cm}^3$).
- `verificacion/procedencia.json`: input paths relocated to `inputs/<filename>` with identical SHA-256 (`ruta_reubicada`), and unused legacy `cota_secante_demag.json` removed (`eliminado_administrativo`).

---

## 5. Optional Independent Extraction from Zenodo

`inputs/isotermas_fig1.csv` is included under CC BY 4.0 attribution so that all calculations run offline. To independently verify extraction from the primary Zenodo record:

1. Download `EuIn2X2-critical-exponents_Zenodo_data.xlsx` from Zenodo DOI `10.5281/zenodo.19040387` (expected size: `2,921,089` bytes; MD5: `ac15fccccab8f9bcdd894f250c6b3de4`; SHA-256: `b16913faa3d19698c4450163386813862bc4c1cc5ea41948e24026e8a6c5f465`).
2. Run the standard-library extractor:

```bash
python tools/extract_fig1.py /path/to/EuIn2X2-critical-exponents_Zenodo_data.xlsx extracted_isotermas_fig1.csv
```

Only $\text{EuIn}_2\text{P}_2$ isotherms (`Fig1-EuIn2P2 MH`) are extracted and reanalyzed; $\text{EuIn}_2\text{As}_2$ worksheets in the Zenodo workbook are not used.

---

## 6. Licenses

- **Author's code (`reproduccion/`, `tests/`, `tools/`):** MIT License — see `LICENSE` (Copyright © 2026 Rodolfo Martín Villanueva).
- **Author's original data and own tabulations:** Creative Commons Attribution 4.0 International (CC BY 4.0) — see `DATA_LICENSE.md`.
- **Third-party data, cited literature values, and dependencies:** Retain their respective original licenses and attributions — see `THIRD_PARTY.md`.

## Supplement S25 (v1.0)

From the package root after dependency installation, use a fresh directory outside this tree:

    python -B s25/run_s25.py --full --workers 4 --out-dir ../s25_results
    python -B platforms/screen.py

See s25/README.md for the optional independent initialization analysis and platforms/README.md for the four-environment comparison. The primary pipeline retains its original single start. The multi-start envelope covers only the solutions found. Additional output should not be written inside the package.
