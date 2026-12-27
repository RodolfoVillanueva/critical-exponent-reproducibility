# -*- coding: utf-8 -*-
"""Regresión de identidad y cobertura de la reproducción integral (v0.21)."""

import json
from pathlib import Path

import reproduccion
from reproduccion import ejecutar as e


N = e.OUTPUT_DIR
DATOS = N / "datos"
TAREA_DATOS = "T-20261218-v20p"  # datos/ congelado e idéntico byte a byte a v0.20
TAREA_V21 = "T-20261218-v21p"
BLOQUES = (
    "V1", "V2", "V3", "V4", "MAP", "V5", "V6",
    "INFLUENCIA", "GEOMETRIA", "MONOTONIA", "COMPARACION_TC",
    "CAMPANA", "FISICA", "DOCUMENTAL",
    "DIAGNOSTICO_TERMICO", "P1_REAGREGACION", "APLICADO",
)


def leer(path):
    return json.loads(path.read_bytes())


def test_identidad_y_cobertura_integral_v020():
    ejecucion = leer(DATOS / "resumen_ejecucion.json")
    assert e.N.resolve() == N.resolve()
    assert tuple(e._bloques_desde_argv([])) == BLOQUES
    assert tuple(ejecucion["bloques"]) == BLOQUES
    assert len(ejecucion["resumen"]) == len(BLOQUES) == 17
    assert set(ejecucion["resumen"]) == set(BLOQUES)
    assert ejecucion["tarea"] == TAREA_DATOS
    assert TAREA_DATOS in reproduccion.__doc__
    assert "T-20261214-v14p" not in reproduccion.__doc__
    assert "T-20261215-v15p" not in reproduccion.__doc__
    assert "T-20261216-v16p" not in reproduccion.__doc__
    if N.name == "candidate_en_v0.21" and (N / "README.md").is_file():
        readme = (N / "README.md").read_text(encoding="utf-8")
        assert TAREA_V21 in readme
        assert "raster" in readme.lower()


def test_resumenes_versionados_v020():
    resumen = leer(DATOS / "resumen_ejecucion.json")["resumen"]
    assert resumen["DIAGNOSTICO_TERMICO"] == leer(
        DATOS / "v15_diagnostico_termico/resumen.json"
    )
    assert resumen["P1_REAGREGACION"] == leer(
        DATOS / "pareados/p1_reagregado.json"
    )
    assert resumen["P1_REAGREGACION"] == e.P1R.reagregar_p1(escribir=False)
    assert resumen["APLICADO"] == leer(DATOS / "aplicado/resumen.json")
    assert resumen["APLICADO"]["version"] == "0.19"
    assert len(resumen["DIAGNOSTICO_TERMICO"]["rw_24K"]) == 4

    campana = leer(DATOS / "pareados/resumen.json")
    assert resumen["CAMPANA"] == e._resumen_campana(campana)
    encabezado = (DATOS / "pareados/resumen.md").read_text(
        encoding="utf-8"
    ).splitlines()[0]
    assert encabezado == "# Campaña de controles emparejados (oleada 2B) — v0.20"


def test_manifiesto_de_resumenes_v020():
    manifiesto = leer(N / "verificacion/manifiesto_sha256.json")
    assert set(manifiesto) == {
        p.relative_to(N).as_posix()
        for p in DATOS.rglob("*") if p.is_file()
    }
    for ruta in (
        "datos/resumen_ejecucion.json",
        "datos/pareados/resumen.md",
        "datos/pareados/p1_reagregado.json",
        "datos/v15_diagnostico_termico/resumen.json",
        "datos/v15_diagnostico_termico/rw_24K.csv",
        "datos/aplicado/resumen.json",
        "datos/aplicado/matriz.csv",
        "datos/aplicado/ajustes_por_inicio.csv",
        "datos/aplicado/particiones.csv",
        "datos/aplicado/contrastes_termicos.csv", "datos/aplicado/contraste_direcciones.csv", "datos/aplicado/omisiones_isotermas.csv",
        "datos/aplicado/reajuste_omisiones.csv", "datos/aplicado/reajuste_arranques.csv", "datos/aplicado/reajuste_resumen.csv",
        "datos/aplicado/generacion_controles.csv",
        "datos/aplicado/equivalencia_N0.csv",
        "datos/aplicado/fallos_numericos.csv",
        "datos/aplicado/predicciones_por_fila.csv.gz",
    ):
        assert manifiesto[ruta] == e.sha256(N / ruta)
