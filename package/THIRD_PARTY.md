# Third-Party Materials and Attributions

This reproducibility package includes or cites third-party scientific data, published literature parameters, and open-source software dependencies. Each third-party item retains its own original license; neither the MIT license (`LICENSE`) nor the author's CC BY 4.0 data license (`DATA_LICENSE.md`) transfers or alters rights in third-party material.

---

## 1. Magnetization Isotherms of $\mathrm{EuIn}_2\mathrm{P}_2$ (`isotermas_fig1.csv`)

### Source Record (Zenodo / DataCite Metadata)

- **Creators (DataCite order):**
  1. Ul Ain, Qurat (Qurat Ul Ain) — Institute of Molecular Physics, Polish Academy of Sciences
  2. Pervez, W (W Pervez) — HFML-FELIX Laboratory, Radboud University
  3. Synoradzki, Karol (Karol Synoradzki, ORCID: `0000-0002-7732-3284`) — Institute of Molecular Physics, Polish Academy of Sciences
  4. Toliński, Tomasz (Tomasz Toliński, ORCID: `0000-0003-1554-8557`) — Institute of Molecular Physics, Polish Academy of Sciences
- **Title:** *Critical exponents and magnetocaloric response in Zintl phase EuIn2 X2 (X = As, P)*
- **Publication Year:** 2026 (issued `2026-03-15`)
- **Publisher:** Zenodo
- **DOI:** `10.5281/zenodo.19040387` (<https://doi.org/10.5281/zenodo.19040387>)
- **Concept DOI (`IsVersionOf`):** `10.5281/zenodo.19040386` (<https://doi.org/10.5281/zenodo.19040386>)
- **Record / Version:** Zenodo record `19040387`, `revision 4`, version index `0` (`is_last: true`; sole published version of concept record `19040386`; DataCite `version: null`)
- **License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`, SPDX: `cc-by-4.0`)
- **License Legal Code URL:** <https://creativecommons.org/licenses/by/4.0/legalcode> (human-readable deed: <https://creativecommons.org/licenses/by/4.0/>)
- **Associated Publication:** Qurat Ul Ain, W. Pervez, K. Synoradzki, and T. Toliński, *"Critical exponents and magnetocaloric response in Zintl phase $\mathrm{EuIn}_2\mathrm{X}_2$ ($\mathrm{X} = \mathrm{As}, \mathrm{P}$)"*, *Scientific Reports* **15**, 41292 (2025), DOI: <https://doi.org/10.1038/s41598-025-25086-1>

### Original Deposited File

- **Filename:** `EuIn2X2-critical-exponents_Zenodo_data.xlsx` (sole file in Zenodo record `19040387`)
- **Size:** `2,921,089` bytes
- **MD5:** `ac15fccccab8f9bcdd894f250c6b3de4`
- **SHA-256:** `b16913faa3d19698c4450163386813862bc4c1cc5ea41948e24026e8a6c5f465`

### Sheet, Columns, and Units Used

- **Workbook sheet extracted:** `Fig1-EuIn2P2 MH` (1 of 10 sheets in the workbook)
- **Columns and orientations (starting at row 4; rows 1–3 are headers and a blank separator row):**
  - Columns `A:C`: $H \parallel c$ (row 1 label: `EUIn2P2  H||c`), rows `4`–`13527` (`13,524` numeric triples)
  - Columns `E:G`: $H \parallel ab$ (row 1 label: `EUIn2P2  H||ab`), rows `4`–`12529` (`12,526` numeric triples)
- **Units (from row 2 headers):** `T (K)`, `μ0H (T)` (written `mu0H (T)` in the sheet/CSV), `M (emu/g)`

### Exact Transformation and Integrity Verification

In accordance with CC BY 4.0 Section 3(a)(1)(B), the following modifications were made to produce `isotermas_fig1.csv` from `EuIn2X2-critical-exponents_Zenodo_data.xlsx`:

1. **Single-sheet extraction:** Only the sheet `Fig1-EuIn2P2 MH` was extracted out of the `10` sheets present in the original workbook (`Description`, `Table of Content`, `Fig1-EuIn2P2 MH`, `Fig4-EuIn2P2 24K MH`, `Fig5-EuIn2As2 M(H||c)`, `Fig5-EuIn2As2 M(H||ab)`, `Fig10-EuIn2As2-MCE H||c  `, `Fig10-EuIn2As2-MCE H||ab`, `Fig10-EuIn2P2-MCE H||c  `, `Fig10-EuIn2P2-MCE H||ab`).
2. **Format conversion (XLSX → CSV):** The extracted sheet was serialized to UTF-8 CSV (`13,527` total rows, `10` columns; columns `D` and `H:J` are empty), preserving all row indices and ordering identically (`exact_row_index_order_match: true`).
3. **Numeric text cells serialized without value changes:** The original sheet contains `0` formula cells (`661` numeric `n` cells and `78,158` string `s` cells, including `42` negative magnetization entries in $H \parallel c$ and `26` in $H \parallel ab$ stored as text strings starting with `-`). All numeric text cells were serialized directly without altering any values.
4. **Full numerical cross-check:** Direct cell-by-cell verification of `isotermas_fig1.csv` against `Fig1-EuIn2P2 MH` in the original XLSX confirmed `0` numeric discrepancies (`max_abs_numeric_diff = 0.0`, `max_rel_numeric_diff = 0.0`) and `0` string-representation differences across all `13,524` $H \parallel c$ triples and `12,526` $H \parallel ab$ triples (`26,050` triples in total).
5. **Derived CSV fingerprint (`isotermas_fig1.csv`):**
   - **Size:** `717,732` bytes
   - **SHA-256:** `2a49b796978ac95f14369ebf51d5ce7b2f56a9d1f1a69abd31ef910d750ad254`
   - **MD5:** `f5b013bc37851c628e60413a54af017d`

A deterministic extractor script is also provided with the package so that users can independently download `EuIn2X2-critical-exponents_Zenodo_data.xlsx` from Zenodo (`10.5281/zenodo.19040387`), reconstruct `isotermas_fig1.csv`, and verify its hash and numerical equivalence.

### Compound Scope Note

Although the source Zenodo workbook `EuIn2X2-critical-exponents_Zenodo_data.xlsx` contains experimental datasets for both $\mathrm{EuIn}_2\mathrm{P}_2$ and $\mathrm{EuIn}_2\mathrm{As}_2$, **only the $\mathrm{EuIn}_2\mathrm{P}_2$ magnetization isotherms (`Fig1-EuIn2P2 MH`) are extracted and reanalyzed in this package**. No $\mathrm{EuIn}_2\mathrm{As}_2$ isotherm sheets are extracted or included.

### No-Endorsement Statement

This reanalysis and derived CSV are provided independently under the terms of CC BY 4.0. **The original authors and licensors (Qurat Ul Ain, W Pervez, Karol Synoradzki, and Tomasz Toliński) do not endorse this package, the modifications performed, or any conclusions drawn from the reanalysis.**

---

## 2. Crystallographic Parameters of $\mathrm{EuIn}_2\mathrm{P}_2$ (Citation Only; No PDF Redistributed)

The stoichiometric density calculation ($\rho_m = 5.77862 \pm 0.003117\text{ g/cm}^3$, stored in `rho_euin2p2.json`) cites published crystallographic parameters of $\mathrm{EuIn}_2\mathrm{P}_2$ from:

- **Citation:** T. Toliński, Qurat Ul Ain, K. Synoradzki, A. Łapiński, S. Zięba, T. Romanova, K. Singh, O. Pavlosiuk, P. Wiśniewski, and D. Kaczorowski, *"Evidence of variable range hopping in the Zintl phase $\mathrm{EuIn}_2\mathrm{P}_2$"*, *Physical Review B* **110**, 174425 (2024), DOI: <https://doi.org/10.1103/PhysRevB.110.174425>.
- **Preprint:** `arXiv:2410.05825v1` (submitted 8 Oct 2024, DOI: <https://doi.org/10.48550/arXiv.2410.05825>), declared under Creative Commons Attribution 4.0 International (`CC BY 4.0`, <http://creativecommons.org/licenses/by/4.0/>) on arXiv.
- **Cited parameters and locators (from `arXiv:2410.05825v1`):**
  - Hexagonal space group $P6_3/mmc$ (No. 194), $a = b = 4.087(1)\text{ \AA}$ (§II, p. 1)
  - $c = 17.622(4)\text{ \AA}$ (§II, p. 2)
  - $Z = 2$ formula units per hexagonal unit cell (§V, p. 7)
  - EDS composition sensitivity check: $\mathrm{Eu}_{1.01(3)}\mathrm{In}_{2.09(6)}\mathrm{P}_{1.90(6)}$ (§II, p. 2)
- **Redistribution policy:** **No PDF of Toliński *et al.* (neither the APS published article nor the arXiv preprint) is redistributed in this package.** Only the cited numerical parameters and locators are recorded for reproducibility.

---

## 3. Other Cited Literature Parameters and Compilations (Not Redistributed as PDFs)

- **Published critical exponents (Table 1 comparison):** Q. Ul Ain et al., *Scientific Reports* 15, 41292 (2025), DOI: `10.1038/s41598-025-25086-1`.
- **Fundamental constants and standard atomic weights:** SI 2019 / CODATA 2022 (`N_A = 6.02214076e23 mol^-1`, `mu_B`, `k_B`); IUPAC Standard Atomic Weights 2021 (T. Prohaska et al., *Pure Appl. Chem.* 94, 573–600 (2022), DOI: `10.1515/pac-2019-0603`; numerically identical to CIAAW values used in `reproduccion/_fisica.py`).
- **Documentary census compilations (`inputs/widom_*.csv`, `inputs/tabla1_*.csv`, `inputs/c2_primary_audit_recount_v0.2.csv`, `inputs/correspondencia_semantica_v0.11.csv`):** Published numerical exponents cited from the primary literature remain the property of their respective original publications and are cited strictly for academic analysis.

---

## 4. Software Dependencies

- Python Standard Library (PSF License)
- NumPy (BSD 3-Clause License)
- SciPy (BSD 3-Clause License)
- Matplotlib (Matplotlib License, PSF-based)
- pytest (MIT License)
