# -*- coding: utf-8 -*-
"""Generador versionado de la Tabla S22 (predicción bidireccional, 48 filas).

Lee ``datos/v5/prediccion_bidireccional.csv`` (48 combinaciones) y produce el
bloque Markdown de la **Tabla S22** (numeración física del suplemento) para
``SUPLEMENTO.md``. No recalcula ningún cómputo pesado: cada cifra se lee del CSV
materializado y se redondea con una regla uniforme y reproducible.

El nombre del artefacto (``tabla_s15``) conserva la numeración interna histórica
y **no** corresponde a la Tabla S15 física del suplemento, que es la tabla de
regresiones («Pendientes, medias logarítmicas y medias geométricas de los
cocientes», sección S7). La tabla aquí generada es la evaluación predictiva entre
ventanas de campo (sección S12, Tabla S22).

Convenciones de redondeo:
  - RMSE y sesgo: tres cifras significativas (sesgo con signo explícito).
  - chi2_red_pred: cuatro cifras significativas (una decimal si ≥ 100).
  - T_hat_c: tres decimales.
  - El control exacto S0 recupera la solución generadora dentro de la precisión
    numérica del solucionador, por lo que sus RMSE/sesgo/chi2 se muestran "≈ 0";
    la nota al pie declara cotas de orden de magnitud independientes de la
    plataforma (RMSE < 10⁻¹³ emu/g, |sesgo| < 10⁻¹³ emu/g y χ²_red,pred < 10⁻²²)
    junto con las cotas constantes del entorno de referencia (≤ 2.2×10⁻¹⁴,
    ≤ 1.6×10⁻¹⁴ y ≤ 4.2×10⁻²⁴), sin recalcularlas por máquina.

Uso (desde la raíz del paquete):

    python -B reproduccion/tabla_s15.py

En v0.21 (inglés), ``main()`` escribe ``tablas/table_S22.md`` en inglés mediante
:func:`escribir_table_s22_en_md` y **no** sobrescribe ``datos/v5/tabla_s15.md``,
preservando intacto el manifiesto SHA-256 de los 148 archivos de ``datos/``.

La escritura a disco se hace mediante :func:`escribir_tabla_s15_md`, compartida
con ``ejecutar.py`` (que la invoca al terminar V5, antes del manifiesto SHA-256)
para que ambas vías produzcan exactamente los mismos bytes y el archivo no
dependa del estado previo.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from typing import Optional

if __package__:
    from ._comun import OUTPUT_DIR
else:
    import os as _os
    _PKG = Path(__file__).resolve().parents[1]
    if str(_PKG) not in sys.path:
        sys.path.insert(0, str(_PKG))
    if "--output-dir" in sys.argv:
        _idx = sys.argv.index("--output-dir")
        if _idx + 1 < len(sys.argv):
            _os.environ["CEI_OUTPUT_DIR"] = str(Path(sys.argv[_idx + 1]).resolve())
    from reproduccion._comun import OUTPUT_DIR

CAND = OUTPUT_DIR
DATOS = CAND / "datos"

NOMBRE_DATOS = {
    "experimento": "Experimento",
    "S1": "Control S1",
    "S0": "Control S0",
}
N_LABEL = {"0.0": "0", "0.3333333333333333": "1/3"}
DIRECCION = {"A_to_B": "A→B", "B_to_A": "B→A"}

# Cotas independientes de la plataforma (v1.0, E1) y constantes del entorno de referencia
S0_BOUND_RMSE = 1.0e-13
S0_BOUND_SESGO = 1.0e-13
S0_BOUND_CHI2 = 1.0e-22
S0_REF_BOUND_RMSE = 2.2e-14
S0_REF_BOUND_SESGO = 1.6e-14
S0_REF_BOUND_CHI2 = 4.2e-24

S0_NOTA_ES = (
    "El control exacto S0 recupera la solución generadora dentro de la "
    "precisión numérica del solucionador, con RMSE < 10⁻¹³ emu/g, "
    "|sesgo| < 10⁻¹³ emu/g y χ²_red,pred < 10⁻²² (entorno de referencia: "
    "≤ 2.2×10⁻¹⁴ emu/g, ≤ 1.6×10⁻¹⁴ emu/g y ≤ 4.2×10⁻²⁴, respectivamente), "
    "por lo que sus filas se muestran como ≈ 0."
)

S0_NOTA_EN = (
    "The exact control S0 recovers the generating solution within solver "
    "numerical precision, with RMSE < 10⁻¹³ emu/g, |bias| < 10⁻¹³ emu/g, "
    "and χ²_red,pred < 10⁻²² (reference environment: ≤ 2.2×10⁻¹⁴ emu/g, "
    "≤ 1.6×10⁻¹⁴ emu/g, and ≤ 4.2×10⁻²⁴, respectively), so its rows are "
    "displayed as ≈ 0."
)


def verificar_cotas_s0(rows: list, *, estricto: bool = False) -> tuple[float, float, float]:
    """Verifica que todas las filas de S0 satisfagan las cotas independientes de plataforma.

    Falla con ``AssertionError`` si algún valor sin redondear alcanza o supera
    ``1e-13`` (RMSE), ``1e-13`` (|sesgo|) o ``1e-22`` (chi2_red_pred). En modo
    estricto verifica además las cotas constantes del entorno de referencia.
    """
    s0 = [r for r in rows if r["datos"] == "S0"]
    assert len(s0) == 16, f"Se esperaban 16 filas de S0, se leyeron {len(s0)}"
    max_rmse = max(abs(float(r["RMSE"])) for r in s0)
    max_sesgo = max(abs(float(r["sesgo"])) for r in s0)
    max_chi2 = max(abs(float(r["chi2_red_pred"])) for r in s0)
    assert max_rmse < S0_BOUND_RMSE, (
        f"Control S0 max RMSE={max_rmse:.6e} alcanza o supera la cota {S0_BOUND_RMSE:.1e}"
    )
    assert max_sesgo < S0_BOUND_SESGO, (
        f"Control S0 max |sesgo|={max_sesgo:.6e} alcanza o supera la cota {S0_BOUND_SESGO:.1e}"
    )
    assert max_chi2 < S0_BOUND_CHI2, (
        f"Control S0 max chi2_red_pred={max_chi2:.6e} alcanza o supera la cota {S0_BOUND_CHI2:.1e}"
    )
    if estricto:
        assert max_rmse <= S0_REF_BOUND_RMSE, (
            f"Control S0 max RMSE={max_rmse:.6e} supera la cota de referencia {S0_REF_BOUND_RMSE:.1e}"
        )
        assert max_sesgo <= S0_REF_BOUND_SESGO, (
            f"Control S0 max |sesgo|={max_sesgo:.6e} supera la cota de referencia {S0_REF_BOUND_SESGO:.1e}"
        )
        assert max_chi2 <= S0_REF_BOUND_CHI2, (
            f"Control S0 max chi2_red_pred={max_chi2:.6e} supera la cota de referencia {S0_REF_BOUND_CHI2:.1e}"
        )
    return max_rmse, max_sesgo, max_chi2


def _fmt_sig(x: float, n: int = 3) -> str:
    """n cifras significativas en notación decimal fija (sin científica)."""
    if x == 0.0:
        return "0"
    ax = abs(x)
    d = max(0, n - 1 - int(math.floor(math.log10(ax))))
    return f"{x:.{d}f}"


def _fmt_sesgo(x: float) -> str:
    """Sesgo con signo explícito: 3 decimales para |x| ≥ 0.01, 5 decimales para
    |x| ≥ 10⁻⁵ y 6 decimales para valores menores (nivel de ruido). El signo
    negativo usa el signo menos tipográfico (U+2212) como el resto del texto."""
    ax = abs(x)
    if ax >= 0.01:
        s = f"{x:+.3f}"
    elif ax >= 0.00001:
        s = f"{x:+.5f}"
    else:
        s = f"{x:+.6f}"
    return s.replace("-", "\u2212")


def _fmt_chi2(x: float) -> str:
    if x >= 100.0:
        return f"{x:.1f}"
    return f"{x:.3f}"


def _cota_1dec(x: float) -> str:
    """Cota superior redondeada HACIA ARRIBA (ceil) a un decimal.

    Una cota escrita con «≤» no puede redondear hacia abajo: si el valor exacto
    supera el decimal impreso, la desigualdad dejaría de ser válida. El épsilon
    protege contra errores de representación cuando ``x·10`` está a una unidad
    de un entero.
    """
    return f"{math.ceil(x * 10.0 - 1e-9) / 10.0:.1f}"


def _orden(row: dict) -> tuple:
    """Orden determinista: N descendente (1/3 focal primero), luego datos
    (experimento, S1, S0), ventana térmica, dirección y T_c fijo antes que libre."""
    n = 1 if row["N"] == "0.3333333333333333" else 0
    d = {"experimento": 0, "S1": 1, "S0": 2}[row["datos"]]
    vt = 0 if row["ventana_T"] == "10-38" else 1
    dir_ = 0 if row["direccion"] == "A_to_B" else 1
    tc = 0 if row["Tc_fijo"] == "24.0" else 1
    return (-n, d, vt, dir_, tc)


def generar_tabla_s15_md() -> str:
    rows = list(csv.DictReader(
        (DATOS / "v5/prediccion_bidireccional.csv").open(encoding="utf-8", newline="")
    ))
    assert len(rows) == 48, f"Se esperaban 48 combinaciones, se leyeron {len(rows)}"

    verificar_cotas_s0(rows)

    rows = sorted(rows, key=_orden)

    cap = (
        "**Tabla S22.** Evaluación predictiva entre ventanas de campo "
        "(H∥c). Las 48 combinaciones de datos, factor desmagnetizante N, "
        "ventana térmica, dirección y T_c fijo o libre. RMSE y sesgo en emu/g, "
        "y χ²_red,pred es el diagnóstico normalizado por la escala empírica de "
        "ruido intraisoterma. T̂_c es la temperatura utilizada, 24 K cuando "
        "T_c se fija y el óptimo cuando se libera."
    )

    head = "| Datos | N | Ventana T (K) | Dirección | T_c | T̂_c (K) | RMSE (emu/g) | Sesgo (emu/g) | χ²_red,pred |"
    sep = "|---|---|---|---|---|---|---|---|---|"
    lineas = [cap, "", head, sep]

    for r in rows:
        datos = NOMBRE_DATOS[r["datos"]]
        n = N_LABEL[r["N"]]
        vt = r["ventana_T"].replace("-", "–")
        dir_ = DIRECCION[r["direccion"]]
        if r["Tc_fijo"] == "24.0":
            tc = "fijo (24 K)"
        else:
            tc = "libre"
        that = f"{float(r['Tc']):.3f}"

        if r["datos"] == "S0":
            rmse = "≈ 0"
            sesgo = "≈ 0"
            chi2 = "≈ 0"
        else:
            rmse = _fmt_sig(float(r["RMSE"]), 3)
            sesgo = _fmt_sesgo(float(r["sesgo"]))
            chi2 = _fmt_chi2(float(r["chi2_red_pred"]))

        lineas.append(
            f"| {datos} | {n} | {vt} | {dir_} | {tc} | {that} | {rmse} | {sesgo} | {chi2} |"
        )

    nota = S0_NOTA_ES

    return "\n".join(lineas) + "\n\n" + nota + "\n"


def escribir_tabla_s15_md(destino: Optional[Path] = None) -> Path:
    """Genera y escribe ``tabla_s15.md`` con bytes deterministas (salto LF).

    Es la vía única de escritura, compartida por ``ejecutar.py`` (que la invoca
    al terminar V5, antes del manifiesto SHA-256) y por el script separado
    ``tabla_s15.py``. El archivo se escribe en modo binario con saltos ``\\n``
    explícitos, independientemente de la plataforma (``datos/`` se versiona con
    ``-text``), de modo que las dos vías producen exactamente los mismos bytes y
    la llamada repetida es idempotente.

    Parámetro opcional ``destino``: permite materializar en otra ruta (sólo para
    pruebas); por defecto escribe en ``datos/v5/tabla_s15.md``. Devuelve la ruta
    del archivo escrito.
    """
    md = generar_tabla_s15_md()
    if destino is None:
        destino = DATOS / "v5" / "tabla_s15.md"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(md.encode("utf-8"))
    return destino


NOMBRE_DATOS_EN = {
    "experimento": "Experiment",
    "S1": "Control S1",
    "S0": "Control S0",
}


def generar_table_s22_en_md() -> str:
    """Generate the English Markdown block for Table S22 (48 rows).

    Reads ``datos/v5/prediccion_bidireccional.csv`` without modifying ``datos/``.
    """
    rows = list(csv.DictReader(
        (DATOS / "v5/prediccion_bidireccional.csv").open(encoding="utf-8", newline="")
    ))
    assert len(rows) == 48, f"Expected 48 combinations, read {len(rows)}"

    verificar_cotas_s0(rows)

    rows = sorted(rows, key=_orden)

    cap = (
        "**Table S22.** Predictive evaluation across field windows "
        "(H∥c). All 48 combinations of dataset, demagnetizing factor N, "
        "thermal window, direction, and fixed or free T_c. RMSE and bias are "
        "in emu/g, and χ²_red,pred is the diagnostic normalized by the "
        "empirical within-isotherm noise scale. T̂_c is the temperature used, "
        "24 K when T_c is fixed and the optimum when freed."
    )

    head = "| Dataset | N | T window (K) | Direction | T_c | T̂_c (K) | RMSE (emu/g) | Bias (emu/g) | χ²_red,pred |"
    sep = "|---|---|---|---|---|---|---|---|---|"
    lineas = [cap, "", head, sep]

    for r in rows:
        datos = NOMBRE_DATOS_EN[r["datos"]]
        n = N_LABEL[r["N"]]
        vt = r["ventana_T"].replace("-", "–")
        dir_ = DIRECCION[r["direccion"]]
        if r["Tc_fijo"] == "24.0":
            tc = "fixed (24 K)"
        else:
            tc = "free"
        that = f"{float(r['Tc']):.3f}"

        if r["datos"] == "S0":
            rmse = "≈ 0"
            sesgo = "≈ 0"
            chi2 = "≈ 0"
        else:
            rmse = _fmt_sig(float(r["RMSE"]), 3)
            sesgo = _fmt_sesgo(float(r["sesgo"]))
            chi2 = _fmt_chi2(float(r["chi2_red_pred"]))

        lineas.append(
            f"| {datos} | {n} | {vt} | {dir_} | {tc} | {that} | {rmse} | {sesgo} | {chi2} |"
        )

    nota = S0_NOTA_EN

    return "\n".join(lineas) + "\n\n" + nota + "\n"


def escribir_table_s22_en_md(destino: Optional[Path] = None) -> Path:
    """Write ``tablas/table_S22.md`` with deterministic LF line endings.

    Never overwrites ``datos/v5/tabla_s15.md`` so the frozen SHA-256 manifest
    under ``datos/`` remains intact.
    """
    md = generar_table_s22_en_md()
    if destino is None:
        destino = CAND / "tablas" / "table_S22.md"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(md.encode("utf-8"))
    return destino


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    md = generar_table_s22_en_md()
    salida = escribir_table_s22_en_md()
    print(md)
    print(f"\n# Written to {salida.relative_to(CAND)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
