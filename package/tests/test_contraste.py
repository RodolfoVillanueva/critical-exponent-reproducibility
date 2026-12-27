# -*- coding: utf-8 -*-
"""Recomposición por filas, independiente de las rutinas de producción."""
from pathlib import Path
import csv
import gzip
from collections import defaultdict

import numpy as np
import pytest

from reproduccion._comun import INPUTS_DIR, OUTPUT_DIR

U = OUTPUT_DIR
BASE = U / "datos/aplicado"


def leer(nombre):
    with (BASE / nombre).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_contraste_desde_primarios():
    archivo = INPUTS_DIR / "isotermas_fig1.csv"
    with archivo.open(encoding="utf-8-sig") as f:
        primarios = list(csv.reader(f))
    grupos = defaultdict(lambda: defaultdict(dict))
    with gzip.open(BASE / "predicciones_por_fila.csv.gz", "rt", encoding="utf8") as f:
        for r in csv.DictReader(f):
            if (r["evaluacion"], r["datos"], r["dominio"]) != ("prospectiva", "experimento", "test"):
                continue
            i = int(r["obs_id"])
            h, m = map(float, primarios[i - 1][1:3])
            assert h * 1e4 == pytest.approx(float(r["H_aplicado_Oe"]), abs=1.e-5)
            assert m == pytest.approx(float(r["M_observada"]), abs=1.e-9)
            grupo = grupos[float(r["N"]), r["ventana_T"], r["direccion"], r["Tc_fijo"]]
            bloque = grupo[int(r["bloque"])]
            assert i not in bloque
            bloque[i] = (m - float(r["M_predicha"])) ** 2
    filas = leer("contraste_direcciones.csv")
    omisiones = leer("omisiones_isotermas.csv")
    assert (len(filas), len(omisiones)) == (4, 46)
    for n in (0, 1 / 3):
        for w, k in [("10-38", 14), ("15.5-32.5", 9)]:
            ids = sorted(grupos[n, w, "A_to_B", "24.0"])
            assert len(ids) == k
            draws = np.random.default_rng(20261217).integers(0, k, (10000, k))
            pesos = np.vstack([np.ones(k), 1 - np.eye(k),
                               [np.bincount(x, minlength=k) for x in draws]])
            incrementos = []
            for dr in ("A_to_B", "B_to_A"):
                rmse = []
                for tc in ("24.0", ""):
                    g = grupos[n, w, dr, tc]
                    assert sorted(g) == ids
                    assert all(g[i].keys() == grupos[n, w, dr, "24.0"][i].keys() for i in ids)
                    s = pesos @ np.array([sum(g[i].values()) for i in ids])
                    total = pesos @ np.array([len(g[i]) for i in ids])
                    rmse.append(np.sqrt(s / total))
                incrementos.append(rmse[1] - rmse[0])
            c = incrementos[0] - incrementos[1]
            ci = np.quantile(c[k + 1:], [.025, .975])

            def match(row):
                return float(row["N"]) == n and row["ventana_T"] == w

            row, = filter(match, filas)
            for key, expected in (("C", c[0]), ("C_inf", ci[0]), ("C_sup", ci[1]),
                                  ("C_sin_min", min(c[1:k + 1])), ("C_sin_max", max(c[1:k + 1]))):
                assert float(row[key]) == pytest.approx(expected, abs=1.e-12)
            omitidas = list(filter(match, omisiones))
            assert len(omitidas) == k
            for i, bloque in enumerate(ids, 1):
                omitida, = (r for r in omitidas if int(r["bloque_omitido"]) == bloque)
                assert float(omitida["C_sin"]) == pytest.approx(c[i], abs=1.e-12)
            influyente = ids[np.argmax(np.abs(c[1:k + 1] - c[0]))]
            assert int(row["bloque_influyente"]) == influyente
            assert int(row["cambios_signo"]) == np.sum(np.sign(c[1:k + 1]) != np.sign(c[0]))
            if (U / "SUPPLEMENT.md").is_file():
                tabla = (U / "SUPPLEMENT.md").read_text(encoding="utf8").split("**Table S46.**")[1]
                etiqueta = "1/3" if n else "0"
                filtro = "L" if k == 14 else "C"
                assert (f"| {etiqueta} | {filtro} | {k} | {c[0]:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] "
                        f"| [{min(c[1:k + 1]):.4f}, {max(c[1:k + 1]):.4f}] | {influyente} |") in tabla
            if n and k == 14 and (U / "MANUSCRIPT.md").is_file():
                texto = (U / "MANUSCRIPT.md").read_text(encoding="utf8")
                assert f"C = {c[0]:.3f}" in texto or f"C={c[0]:.3f}" in texto
                assert f"[{ci[0]:.3f}, {ci[1]:.3f}]" in texto


def test_simetria_y_tratamientos_identicos():
    from reproduccion._contraste import diferencias
    rms = np.array([[.5, 1., .25, .5], [.1, .2, .6, .3]])
    np.testing.assert_array_equal(diferencias(rms[:, [2, 3, 0, 1]])[2], -diferencias(rms)[2])
    assert not diferencias(rms[:, [0, 0, 2, 2]])[2].any()


def test_regenerar_aplicado_completo(tmp_path, monkeypatch):
    """Incluye la escritura final de los tres CSV de contrastes y el gzip."""
    import json
    from reproduccion import _aplicado as ap, _isotermas as iv
    from reproduccion.ejecutar import aplicado_block

    monkeypatch.setattr(ap, "SALIDA", tmp_path)
    isos, _ = iv.load_isotherms(iv.ISO_CSV, cols=(0, 1, 2))
    rho = json.loads(iv.RHO_JSON.read_text(encoding="utf8"))["density"]["rho_m_g_cm3"]
    nuevo = aplicado_block(isos, float(rho))
    anterior = json.loads((BASE / "resumen.json").read_text(encoding="utf8"))
    assert nuevo["sha256_salidas"] == anterior["sha256_salidas"]
    assert (tmp_path / "resumen.json").read_bytes() == (BASE / "resumen.json").read_bytes()
