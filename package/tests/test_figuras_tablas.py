# -*- coding: utf-8 -*-
"""Consistency tests for main figures and tables in candidate_en_v0.21."""
from __future__ import annotations

import csv
import struct
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from reproduccion._comun import OUTPUT_DIR

CAND = OUTPUT_DIR
DATOS = CAND / "datos"
FIGURAS = CAND / "figuras"
TABLAS = CAND / "tablas"


def _r(x: float, nd: int = 4) -> float:
    q = Decimal("1." + "0" * nd)
    return float(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


def _fmt(x: float, nd: int = 4) -> str:
    return f"{_r(x, nd):.{nd}f}"


def _load(rel: str):
    with (DATOS / rel).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _png_size(path: Path):
    with path.open("rb") as f:
        data = f.read(33)
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError(f"{path} is not a valid PNG")
    w, h = struct.unpack(">II", data[16:24])
    return w, h


def test_figuras_existen_y_pdf_png():
    for i in (1, 2, 3, 4, 5, 6):
        pdf = FIGURAS / f"figura_{i}.pdf"
        png = FIGURAS / f"figura_{i}.png"
        assert pdf.exists() and pdf.stat().st_size > 10_000, f"{pdf} missing or trivial"
        assert png.exists() and png.stat().st_size > 50_000, f"{png} missing or trivial"


def test_png_alta_resolucion():
    for i in (1, 2, 3, 4, 5, 6):
        w, h = _png_size(FIGURAS / f"figura_{i}.png")
        assert w >= 2000, f"figura_{i}.png width {w} < 2000 px"
        assert h >= 900, f"figura_{i}.png height {h} < 900 px"


def test_tablas_existen():
    for nombre in ("tabla_I_evidencia_documental", "tabla_II_dependencia_protocolo", "tabla_II_prediccion"):
        for ext in ("csv", "tex"):
            p = TABLAS / f"{nombre}.{ext}"
            assert p.exists() and p.stat().st_size > 100, f"{p} missing or trivial"


def test_exactamente_seis_figuras():
    pdfs = sorted(p.name for p in FIGURAS.glob("figura_*.pdf"))
    assert pdfs == [f"figura_{i}.pdf" for i in (1, 2, 3, 4, 5, 6)]


_COLS_I = ["Question", "Unit of analysis", "Cases / total", "Outcome"]


def _leer_tabla_I():
    with (TABLAS / "tabla_I_evidencia_documental.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_tabla_I_columnas_y_filas():
    tabla = _leer_tabla_I()
    assert list(tabla[0].keys()) == _COLS_I
    assert len(tabla) == 5
    assert [r["Unit of analysis"] for r in tabla] == [
        "Audited row",
        "Record reporting uncertainties",
        "Study",
        "Determination",
        "Compound–orientation–method cell",
    ]


def test_tabla_I_sin_etiquetas_internas():
    raw = (TABLAS / "tabla_I_evidencia_documental.csv").read_text(encoding="utf-8")
    for etiqueta in ("V1", "V2", "V3", "V4", "V5", "V6", "M0", "A0"):
        assert etiqueta not in raw, f"internal label {etiqueta} present in Table I"


def _comprobar_I(unidad, pregunta, numerador, denominador, resultado):
    filas = [r for r in _leer_tabla_I() if r["Unit of analysis"] == unidad]
    assert len(filas) == 1
    partes = filas[0]["Cases / total"].split(" / ")
    assert len(partes) == 2
    assert all(p.isdecimal() for p in partes)
    assert int(partes[0]) == numerador
    assert int(partes[1]) == denominador
    assert 0 <= numerador <= denominador
    assert denominador > 0
    assert filas[0] == {
        "Question": pregunta,
        "Unit of analysis": unidad,
        "Cases / total": f"{numerador} / {denominador}",
        "Outcome": resultado,
    }


def test_tabla_I_resolucion_nominal():
    res = _load("v1/resolucion_nominal.csv")
    ok = sum(r["resuelve_ambas"] == "True" for r in res)
    assert (ok, len(res)) == (11, 12)
    _comprobar_I("Audited row", "Are all three classes separated?", ok, len(res), "Both readings")


def test_tabla_I_escala_estadistica():
    esc = _load("v1/escala_estadistica.csv")
    doc = sum(r["escala_estadistica_documentada"] == "si" for r in esc)
    assert (doc, len(esc)) == (0, 13)
    _comprobar_I("Record reporting uncertainties", "Is the statistical scale documented?", doc, len(esc), "Undetermined")


def _contar(rows, col):
    c = {"C": 0, "R": 0, "X": 0}
    for r in rows:
        if r[col] in c:
            c[r[col]] += 1
    return c


def _res(c):
    return f"{c['C']} C / {c['R']} R / {c['X']} X"


def test_tabla_I_widom():
    unidades = _load("v1/widom_unidades.csv")
    rutas = _load("v1/widom_rutas.csv")
    for unidad, fuente, esperado in (
        ("Study", unidades, {"C": 7, "R": 1, "X": 4}),
        ("Determination", rutas, {"C": 17, "R": 2, "X": 6}),
    ):
        filas = [r for r in fuente if r["procedencia"] == "primaria"
                 and r["convencion"] == "principal"]
        c = _contar(filas, "clase")
        assert c == esperado
        assert sum(c.values()) == len(filas)
        _comprobar_I(unidad, "Is the δ bar reconstructed?", c["C"], len(filas), _res(c))

    historicas = [r for r in unidades if r["procedencia"] == "historica"
                  and r["convencion"] == "principal"]
    assert len(historicas) == 12
    assert _contar(historicas, "clase") == {"C": 7, "R": 2, "X": 3}


def test_tabla_I_v2():
    v2 = _load("v2/compatibilidad_simultanea.csv")
    c = _contar(v2, "clase")
    assert c == {"C": 3, "R": 4, "X": 5}
    assert sum(c.values()) == len(v2)
    _comprobar_I(
        "Compound–orientation–method cell",
        "Are δ center and bar reproduced in EuIn₂X₂?",
        c["C"],
        len(v2),
        _res(c),
    )


_COLS_II_A = ["Estimator", "N", "Tc_treatment", "gamma_20_40", "gamma_30_40", "D_gamma"]
_COLS_II_B = ["Direction", "RMSE_fixed_24K", "RMSE_free", "Tc_free_K"]


def _leer_tabla_II_A():
    with (TABLAS / "tabla_II_dependencia_protocolo.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _leer_tabla_II_B():
    with (TABLAS / "tabla_II_prediccion.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _leer_suplemento(nombre):
    with (TABLAS / f"tabla_suplemento_{nombre}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_tabla_II_A_columnas_y_filas():
    tabla = _leer_tabla_II_A()
    assert list(tabla[0].keys()) == _COLS_II_A
    assert len(tabla) == 6


def test_tabla_II_B_columnas_y_filas():
    tabla = _leer_tabla_II_B()
    assert list(tabla[0].keys()) == _COLS_II_B
    assert len(tabla) == 2


def test_tabla_II_A_MAP():
    demag = _load("map/desmagnetizacion.csv")
    d = {}
    for r in demag:
        if r["orientacion"] == "H||c" and abs(float(r["Tc"]) - 24.0) < 1e-9 \
                and r["ventana_T"] == "10-38":
            d.setdefault(float(r["N"]), {})[r["ventana_H"]] = float(r["gamma"])
    tabla = _leer_tabla_II_A()
    for N, nlab in ((0.0, "0"), (1 / 3, "1/3")):
        fila = next(r for r in tabla if r["Estimator"] == "MAP" and r["N"] == nlab)
        assert abs(float(fila["gamma_20_40"]) - d[N]["20-40"]) < 1e-12
        assert abs(float(fila["gamma_30_40"]) - d[N]["30-40"]) < 1e-12
        assert abs(float(fila["D_gamma"]) - (d[N]["30-40"] - d[N]["20-40"])) < 1e-12
    f0 = next(r for r in tabla if r["Estimator"] == "MAP" and r["N"] == "0")
    assert abs(_r(float(f0["D_gamma"]), 4) - 0.0886) < 1e-12


def test_tabla_II_A_Global():
    ajustes = _load("v14_comparacion_tc/ajustes.csv")

    def g(N, tipo, w):
        return float(next(r for r in ajustes if abs(float(r["N"]) - N) < 1e-9
                          and r["ventana"] == w and r["tipo"] == tipo)["gamma"])

    tabla = _leer_tabla_II_A()
    for N, nlab in ((0.0, "0"), (1 / 3, "1/3")):
        for tipo, tlab in (("fijo", "24 K"), ("libre", "Free")):
            fila = next(r for r in tabla if r["Estimator"] == "Global"
                        and r["N"] == nlab and r["Tc_treatment"] == tlab)
            g20 = g(N, tipo, "20-40")
            g30 = g(N, tipo, "30-40")
            assert abs(float(fila["gamma_20_40"]) - g20) < 1e-12
            assert abs(float(fila["gamma_30_40"]) - g30) < 1e-12
            assert abs(float(fila["D_gamma"]) - (g30 - g20)) < 1e-12
    f = next(r for r in tabla if r["Estimator"] == "Global" and r["N"] == "0"
             and r["Tc_treatment"] == "Free")
    assert abs(_r(float(f["D_gamma"]), 5) - (-0.49117)) < 1e-9


def test_tabla_II_B_valores():
    matriz = _load("aplicado/matriz.csv")
    assert len(matriz) == 144
    pred = [
        r for r in matriz
        if r["evaluacion"] == "prospectiva" and r["datos"] == "experimento"
        and r["ventana_T"] == "10-38" and r["N"] == "0.3333333333333333"
    ]
    assert len(pred) == 4
    tabla = _leer_tabla_II_B()
    assert [r["Direction"] for r in tabla] == ["A→B", "B→A"]
    assert list(tabla[0]) == _COLS_II_B
    for fila, direccion, referencia in (
        (tabla[0], "A_to_B", ("0.379", "0.989", "28.849")),
        (tabla[1], "B_to_A", ("0.536", "0.594", "21.988")),
    ):
        seleccion = [r for r in pred if r["direccion"] == direccion]
        assert len(seleccion) == 2
        por_tc = {r["Tc_fijo"]: r for r in seleccion}
        assert set(por_tc) == {"24.0", ""}
        fija, libre = por_tc["24.0"], por_tc[""]
        assert float(fija["Tc"]) == 24.0
        for r in (fija, libre):
            assert r["estado"] == "ok"
            assert int(r["n_solapamiento"]) == 0
            assert int(r["n_fallos_train"]) == int(r["n_fallos_test"]) == 0
            assert int(r["n_evaluado"]) == int(r["n_test"]) > 0
        columnas = ("RMSE_fixed_24K", "RMSE_free", "Tc_free_K")
        valores = (fija["RMSE"], libre["RMSE"], libre["Tc"])
        for col, valor in zip(columnas, valores):
            assert abs(Decimal(fila[col]) - Decimal(valor)) < Decimal("1e-12")
        assert tuple(_fmt(float(fila[col]), 3) for col in columnas) == referencia


def test_tabla_suplementarias_existen():
    for nombre in ("S6", "S7", "S8", "S10", "S12", "S13"):
        for ext in ("csv", "tex", "md"):
            p = TABLAS / f"tabla_suplemento_{nombre}.{ext}"
            assert p.exists() and p.stat().st_size > 50, f"{p} missing or trivial"


def test_tabla_suplemento_S7_correspondencia():
    import json
    p = json.loads((DATOS / "influencia/resumen_pendientes.json").read_text(encoding="utf-8"))
    s7 = _leer_suplemento("S7")
    db = next(r for r in s7 if "Δβ" in r["Description"])
    dg = next(r for r in s7 if "Δγ" in r["Description"])
    assert abs(float(db["Value"]) - float(p["delta_beta"])) < 1e-12
    assert abs(float(dg["Value"]) - float(p["delta_gamma"])) < 1e-12


def test_tabla_suplemento_S6_correspondencia():
    import json
    cmp = json.loads((DATOS / "map/comparaciones_2375.json").read_text(encoding="utf-8"))
    c = cmp["comparaciones"]
    s6 = _leer_suplemento("S6")
    fila = next(r for r in s6 if "adaptive, 7/7" in r["Description"])
    assert abs(float(fila["Value"]) - float(c["H_7_7_vs_7_7"]["Delta_gamma"])) < 1e-12


def _norm_md_cell(s: str) -> str:
    return (
        s.replace(r"$\delta$", "δ")
        .replace(r"$\text{EuIn}_2\text{X}_2$", "EuIn₂X₂")
        .strip()
    )


def test_v020_tabla_I_coincidencia_markdown_csv_tex():
    tabla = _leer_tabla_I()
    assert len(tabla) == 5
    tex = (TABLAS / "tabla_I_evidencia_documental.tex").read_text(encoding="utf-8")
    assert r"\textbf{Cases / total}" in tex
    assert r"\textbf{Numerator}" not in tex
    assert r"\textbf{Denominator}" not in tex
    assert "In the last three rows, the numerator counts class C" in tex
    for i, fila in enumerate(tabla):
        casos, total = map(int, fila["Cases / total"].split(" / "))
        assert 0 <= casos <= total
        assert total > 0
        assert f" & {casos} / {total} & " in tex
        if i >= 2:
            partes = fila["Outcome"].split(" / ")
            assert len(partes) == 3
            assert [p.split()[1] for p in partes] == ["C", "R", "X"]
            c, r, x = (int(p.split()[0]) for p in partes)
            assert casos == c
            assert total == c + r + x
    if (CAND / "MANUSCRIPT.md").is_file():
        manuscrito = (CAND / "MANUSCRIPT.md").read_text(encoding="utf-8")
        encabezado = "| " + " | ".join(_COLS_I) + " |"
        assert manuscrito.count(encabezado) == 1
        bloque = manuscrito.split(encabezado, 1)[1].strip().split("\n\n", 1)[0]
        lineas = bloque.splitlines()
        assert lineas[0] == "|---|---|---:|---|"
        assert len(lineas[1:]) == len(tabla)
        assert "In the last three rows, the numerator counts class" in manuscrito
        for fila, linea in zip(tabla, lineas[1:]):
            assert _norm_md_cell(linea) == "| " + " | ".join(fila[k] for k in _COLS_I) + " |"


def test_v020_tabla_II_tex_y_csv_conservan_tratamientos():
    tex = (TABLAS / "tabla_II_dependencia_protocolo.tex").read_text(encoding="utf-8")
    assert (
        r"MAP uses fixed $T_c = 24$ K, while the direct global fit uses fixed or free $T_c$."
    ) in tex
    with (TABLAS / "tabla_II_dependencia_protocolo.csv").open(encoding="utf-8", newline="") as entrada:
        filas = list(csv.DictReader(entrada))
    assert len(filas) == 6
    tratamientos = [
        (r["Estimator"], r["N"], r["Tc_treatment"])
        for r in filas
    ]
    assert sorted(tratamientos) == sorted([
        ("MAP", "0", "24 K"),
        ("MAP", "1/3", "24 K"),
        ("Global", "0", "24 K"),
        ("Global", "0", "Free"),
        ("Global", "1/3", "24 K"),
        ("Global", "1/3", "Free"),
    ])
