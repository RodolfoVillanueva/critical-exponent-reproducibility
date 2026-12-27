# -*- coding: utf-8 -*-
import csv
from collections import Counter
from pathlib import Path

import pytest
from reproduccion import _documental as D

from reproduccion._comun import OUTPUT_DIR

DATOS = OUTPUT_DIR / "datos"


def leer(nombre):
    with (DATOS / nombre).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_sensibilidad_desde_archivos():
    vias = leer("documental/vias_delta.csv")
    archivo = leer("v1/widom_rutas.csv")

    claves = {(r["unidad"], r["metodo"]) for r in vias}
    assert len(claves) == len(vias) == 25

    explicitas = {
        (r["unidad"], r["metodo"]) for r in vias
        if "widom" in r["origen_estimacion_delta"].lower()
    }
    assert claves - explicitas == {("A019", "MEC")}

    filas = D.sensibilidad_widom()
    assert len(filas) == 4
    assert leer("documental/sensibilidad_widom.csv") == [
        {k: str(v) for k, v in fila.items()} for fila in filas
    ]
    if (DATOS.parent / "SUPPLEMENT.md").is_file():
        suplemento = (DATOS.parent / "SUPPLEMENT.md").read_text(encoding="utf8")
        for fila in filas:
            nombre = "Including MEC" if fila["conjunto"] == "censo" else "Explicit Widom"
            for k, nivel in (("rutas", "Determination"), ("estudios", "Study")):
                cifras = [fila["n_" + k]] + [fila[k + "_" + x] for x in "CRX"]
                assert "| " + nombre + " | " + nivel + " | " + " | ".join(map(str, cifras)) + " |" in suplemento
    actual = {(f["convencion"], f["conjunto"]): f for f in filas}

    for conv in ("principal", "independiente"):
        prim = [
            r for r in archivo
            if r["procedencia"] == "primaria" and r["convencion"] == conv
        ]
        clases = {(r["unidad"], r["ruta"]): r["clase"] for r in prim}
        assert len(prim) == len(claves) and clases.keys() == claves

        assert {m: c for (u, m), c in clases.items() if u == "A019"} == {
            "KFP": "C", "iMAP": "R", "MEC": "X"
        }

        mec = {
            (r["procedencia"], r["beta"], r["clase"]) for r in archivo
            if (r["convencion"], r["unidad"], r["ruta"])
            == (conv, "A019", "MEC")
        }
        assert mec == {("historica", "0.3", "R"),
                       ("primaria", "0.30", "X")}

        for nombre, seleccion in (("censo", claves),
                                  ("widom_explicito", explicitas)):
            f = actual[conv, nombre]
            assert f["procedencia"] == "primaria"

            unidades = {u for u, _ in seleccion}
            peor = {
                u: max((clases[k] for k in seleccion if k[0] == u),
                       key="CRX".index)
                for u in unidades
            }

            assert f["estado_CrVI6"] == peor["A019"]
            assert f["n_estudios"] == len(unidades) == 12
            assert f["n_rutas"] == len(seleccion)

            for nivel, cuenta in (
                ("rutas", Counter(clases[k] for k in seleccion)),
                ("estudios", Counter(peor.values())),
            ):
                assert {c: f[f"{nivel}_{c}"] for c in "CRX"} == dict(cuenta)


@pytest.mark.parametrize("fallo", ["duplicada", "sin_par"])
def test_rechaza_cruce_invalido(monkeypatch, fallo):
    rutas = leer("documental/vias_delta.csv")
    rutas[0]["metodo"] = (
        rutas[1]["metodo"] if fallo == "duplicada" else "sin_par"
    )
    rutas[0]["unidad"] = rutas[1]["unidad"]

    monkeypatch.setattr(D, "vias_delta", lambda: {"rutas": rutas})

    with pytest.raises(ValueError, match="duplicada|sin correspondencia"):
        D.sensibilidad_widom()
