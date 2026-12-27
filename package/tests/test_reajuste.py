# -*- coding: utf-8 -*-
"""Comprobación externa de S47 desde isotermas primarias y mínimos seleccionados."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from reproduccion import _isotermas as iv

from reproduccion._comun import OUTPUT_DIR

U = OUTPUT_DIR
BASE = U / "datos/aplicado"


def filas(archivo):
    with (BASE / (archivo + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def clave(r):
    return float(r["N"]), r["ventana_T"], int(r["bloque_omitido"])


def raiz_independiente(x, r, k):
    # Bisección en m, sin usar el algoritmo ni las predicciones del productor.
    t, h = x[:, 0], x[:, 1]
    beta, gamma, a, b, tc = (float(r[p]) for p in ("beta", "gamma", "a", "b", "Tc"))
    lo = np.zeros_like(h)
    hi = h / k if k else h.copy()
    for _ in range(60):
        m = (lo + hi) / 2
        f = a * (t - tc) / tc + b * m ** (1 / beta) - np.maximum(h / m - k, 0) ** (1 / gamma)
        lo = np.where(f < 0, m, lo)
        hi = np.where(f < 0, hi, m)
    return (lo + hi) / 2


def test_omisiones_primarias_y_minimos():
    bloques, _ = iv.load_isotherms_with_linea(iv.ISO_CSV, cols=(0, 1, 2))
    originales = np.array([(b["T_K"], h, m, i, b["bloque"]) for b in bloques
                           for h, m, i in zip(b["H_Oe"], b["M"], b["linea"], strict=True)])
    t, h, _, _, bl = originales.T
    rho = float(json.loads(iv.RHO_JSON.read_bytes())["density"]["rho_m_g_cm3"])
    anteriores = {clave(r): r for r in filas("omisiones_isotermas")}
    detalle = filas("reajuste_omisiones")
    assert len(detalle) == len(anteriores) == 46
    assert {clave(r) for r in detalle} == set(anteriores)
    inicios = defaultdict(list)
    for r in filas("reajuste_arranques"):
        inicios[clave(r), r["banda_train"], r["tratamiento"]].append(r)
    assert len(inicios) == 184
    for r in detalle:
        n, w, omitido = clave(r)
        t0, t1 = map(float, w.split("-"))
        usar = (bl != omitido) & (t0 <= t) & (t <= t1)
        tablas = {"A": originales[usar & (30000 <= h) & (h <= 40000)],
                  "B": originales[usar & (20000 <= h) & (h < 30000)]}
        assert r["estado"] == "ok"
        assert float(r["C_S46"]) == pytest.approx(float(anteriores[clave(r)]["C_sin"]), abs=1e-11)
        deltas = []
        for banda, test in (("A", "B"), ("B", "A")):
            rmse = []
            rss = []
            for modo in ("fijo", "libre"):
                intentos = inicios[clave(r), banda, modo]
                best, = (a for a in intentos if a["seleccionado"] == "True")
                assert float(best["rss_train"]) == min(float(a["rss_train"]) for a in intentos if a["converged"] == "True")
                for rol, x in (("train", tablas[banda]), ("test", tablas[test])):
                    ids = np.sort(x[:, 3]).astype("<i8")
                    assert hashlib.sha256(ids.tobytes()).hexdigest() == best["sha256_ids_" + rol]
                    pred = raiz_independiente(x, best, 4 * np.pi * rho * n)
                    sse = np.sum((pred - x[:, 2]) ** 2)
                    if rol == "train":
                        assert sse == pytest.approx(float(best["rss_train"]), rel=1e-8, abs=1e-10)
                        rss.append(sse)
                    else:
                        rmse.append(np.sqrt(sse / len(x)))
                tc = float(best["Tc"])
                assert tc == (24.0 if modo == "fijo" else float(r["Tc_" + banda]))
                assert 19 <= tc <= 31
            assert rss[1] <= rss[0] * (1 + 1e-8) + 1e-10
            deltas.append(rmse[1] - rmse[0])
            assert deltas[-1] == pytest.approx(float(r["delta_" + banda + test]), abs=1e-9)
        c = deltas[0] - deltas[1]
        assert c == pytest.approx(float(r["C_reajuste"]), abs=1e-9)
        assert c - float(r["C_S46"]) == pytest.approx(float(r["efecto_reajuste"]), abs=1e-9)


def test_tabla_s47():
    tabla = (
        (U / "SUPPLEMENT.md").read_text(encoding="utf8").split("**Table S47.**")[1].split("### S23.8")[0]
        if (U / "SUPPLEMENT.md").is_file()
        else None
    )
    for r in filas("reajuste_resumen"):
        grupo = [x for x in filas("reajuste_omisiones") if clave(x)[:2] == (float(r["N"]), r["ventana_T"])]
        assert len(grupo) == int(r["n_completas"])

        def rango(k, d=2):
            valores = [float(x[k]) for x in grupo]
            assert min(valores) == float(r[k + "_min"])
            assert max(valores) == float(r[k + "_max"])
            return "–".join(format(y, f".{d}f") for y in (min(valores), max(valores)))

        efecto = max(abs(float(x["efecto_reajuste"])) for x in grupo)
        campos = ["0" if float(r["N"]) == 0 else "1/3", "L" if len(grupo) == 14 else "C",
                  rango("C_reajuste", 4), format(efecto, ".4f"), rango("Tc_A"), rango("Tc_B"), rango("separacion_Tc")]
        if tabla is not None:
            assert tabla.count("| " + " | ".join(campos) + " |") == 1
