# -*- coding: utf-8 -*-
"""Pruebas focales de integridad numérica de las figuras 4 y 5 (oleada 4).

Cada cifra que dibujan las figuras se recomputa desde los CSVs fuente de
``datos/``, sin reutilizar el generador: contraste global con T_c fija frente a
libre (figura 4) y distribuciones emparejadas de D_γ de P1/E1/E2 (figura 5).

Ejecución (desde la raíz del repositorio):

    python -m pytest manuscript/candidate_en_v0.21/tests/test_figuras_v014.py -p no:cacheprovider
"""
from __future__ import annotations

import csv
import json
import struct
from pathlib import Path

import numpy as np

from reproduccion._comun import OUTPUT_DIR

CAND = OUTPUT_DIR
DATOS = CAND / "datos"
FIGURAS = CAND / "figuras"


def _load(rel):
    with (DATOS / rel).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _png_size(path: Path):
    with path.open("rb") as f:
        data = f.read(33)
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path} no es un PNG válido"
    w, h = struct.unpack(">II", data[16:24])
    return w, h


# ---------------------------------------------------------------------------
# Presencia y resolución de las figuras nuevas
# ---------------------------------------------------------------------------

def test_figuras_4_y_5_existen_pdf_png():
    for i in (4, 5):
        pdf = FIGURAS / f"figura_{i}.pdf"
        png = FIGURAS / f"figura_{i}.png"
        assert pdf.exists() and pdf.stat().st_size > 10_000, f"{pdf} ausente o trivial"
        assert png.exists() and png.stat().st_size > 50_000, f"{png} ausente o trivial"


def test_figuras_4_y_5_alta_resolucion():
    for i in (4, 5):
        w, h = _png_size(FIGURAS / f"figura_{i}.png")
        assert w >= 2000 and h >= 900, f"figura_{i}.png resolución {w}x{h}"


# ---------------------------------------------------------------------------
# Figura 4 — contraste global fijo/libre (recomputado desde ajustes.csv)
# ---------------------------------------------------------------------------

def _gamma_por(ajustes, N, ventana, tipo):
    for r in ajustes:
        if (abs(float(r["N"]) - N) < 1e-9 and r["ventana"] == ventana
                and r["tipo"] == tipo):
            return float(r["gamma"])
    raise KeyError((N, ventana, tipo))


def test_figura_4_ocho_ajustes():
    """Ocho ajustes globales: 2 N × 2 ventanas × 2 tipos (fijo/libre)."""
    ajustes = _load("v14_comparacion_tc/ajustes.csv")
    assert len(ajustes) == 8
    assert all(r["converged"] == "True" for r in ajustes)


def test_figura_4_inversion_signo_dgamma():
    """D_γ fija > 0 y D_γ libre < 0 para ambos N (inversión de signo)."""
    ajustes = _load("v14_comparacion_tc/ajustes.csv")
    for N in (0.0, 1.0 / 3.0):
        dg_fija = _gamma_por(ajustes, N, "30-40", "fijo") - _gamma_por(ajustes, N, "20-40", "fijo")
        dg_libre = _gamma_por(ajustes, N, "30-40", "libre") - _gamma_por(ajustes, N, "20-40", "libre")
        assert dg_fija > 0.0, f"N={N}: D_γ fija {dg_fija} no positiva"
        assert dg_libre < 0.0, f"N={N}: D_γ libre {dg_libre} no negativa"


def test_figura_4_valores_auditados():
    """Valores de referencia de validacion_1.md §3 para N = 0."""
    ajustes = _load("v14_comparacion_tc/ajustes.csv")
    dg_fija = _gamma_por(ajustes, 0.0, "30-40", "fijo") - _gamma_por(ajustes, 0.0, "20-40", "fijo")
    dg_libre = _gamma_por(ajustes, 0.0, "30-40", "libre") - _gamma_por(ajustes, 0.0, "20-40", "libre")
    assert abs(dg_fija - 0.03670) < 1e-4
    assert abs(dg_libre - (-0.49117)) < 1e-4


def test_figura_4_tc_libre_y_dt():
    """T̂c libre y D_T = T̂c(30-40) − T̂c(20-40) > 0; signo de β no cambia."""
    derivados = json.loads((DATOS / "v14_comparacion_tc/derivados.json").read_text(encoding="utf-8"))
    for Nk in ("N=0.000000", "N=0.333333"):
        d = derivados[Nk]
        assert d["D_T"] > 0.0
        assert d["cambio_signo_gamma"] == "si"
        assert d["cambio_signo_beta"] == "no"


def test_figura_4_helper_coincide_csv():
    """El cargador de la figura 4 lee exactamente los valores del CSV."""
    import json, os, sys
    from pathlib import Path
    from reproduccion import _figuras as F

    gamma, tc, derivados = F._comparacion_tc_datos()
    assert len(gamma) == 8 and len(tc) == 8
    eq = os.environ.get("CEI_EQUIVALENCE", "strict" if sys.platform == "win32" else "numeric")
    if eq == "numeric":
        tol_cfg = json.loads((Path(__file__).resolve().parents[1] / "tools" / "tolerances.json").read_text(encoding="utf-8"))
        fam = tol_cfg["families"]["exponentes_y_parametros"]
        atol, rtol = float(fam["atol"]), float(fam["rtol"])
        assert abs(gamma[("0", "20-40", "fijo")] - 1.0645677577203465) <= atol + rtol * 1.0645677577203465
        assert abs(gamma[("1/3", "30-40", "libre")] - 0.6204288607574686) <= atol + rtol * 0.6204288607574686
        assert abs(tc[("0", "30-40", "libre")] - 28.695122742830847) <= atol + rtol * 28.695122742830847
    else:
        assert abs(gamma[("0", "20-40", "fijo")] - 1.0645677577203465) < 1e-12
        assert abs(gamma[("1/3", "30-40", "libre")] - 0.6204288607574686) < 1e-12
        assert abs(tc[("0", "30-40", "libre")] - 28.695122742830847) < 1e-9
    assert set(derivados) == {"N=0.000000", "N=0.333333"}


# ---------------------------------------------------------------------------
# Figura 5 — distribuciones de D_γ (recomputado desde contrastes.csv)
# ---------------------------------------------------------------------------

def test_figura_5_denominadores():
    """P1 (soporte exacto) n=86; E1/E2 n=256 (denominador conjunto)."""
    filas = _load("pareados/contrastes.csv")
    n_p1 = sum(1 for r in filas if r["escenario"] == "P1" and r["disponible"] == "True")
    n_e1 = sum(1 for r in filas if r["escenario"] == "E1")
    n_e2 = sum(1 for r in filas if r["escenario"] == "E2")
    assert n_p1 == 86
    assert n_e1 == 256 and n_e2 == 256


def test_figura_5_medias_dgamma_map():
    """Medias de D_γ (MAP) auditadas: P1 ≈ −0.0106, E1/E2 ≈ +0.0885."""
    filas = _load("pareados/contrastes.csv")
    p1 = np.array([float(r["D_gamma_map"]) for r in filas
                   if r["escenario"] == "P1" and r["disponible"] == "True"])
    e1 = np.array([float(r["D_gamma_map"]) for r in filas if r["escenario"] == "E1"])
    e2 = np.array([float(r["D_gamma_map"]) for r in filas if r["escenario"] == "E2"])
    assert abs(p1.mean() - (-0.010636)) < 1e-5
    assert abs(e1.mean() - 0.088547) < 1e-5
    assert abs(e2.mean() - 0.088534) < 1e-5
    # D_γ positivo en todas las réplicas de E1 y E2
    assert (e1 > 0.0).all() and (e2 > 0.0).all()


def test_figura_5_referencia_experimental():
    """Referencia experimental = D_γ del MAP focal (γ̂₃₀₋₄₀ − γ̂₂₀₋₄₀)."""
    reg = {r["ventana_H"]: float(r["gamma"]) for r in _load("map/regresiones_termicas.csv")}
    ref = reg["30-40"] - reg["20-40"]
    assert abs(ref - 0.088627870) < 1e-8


def test_figura_5_pareo_e1_e2():
    """E1 y E2 comparten las 256 réplicas (pareo por ``r``, mismas innovaciones)."""
    filas = _load("pareados/contrastes.csv")
    e1 = {int(r["r"]): float(r["D_gamma_map"]) for r in filas if r["escenario"] == "E1"}
    e2 = {int(r["r"]): float(r["D_gamma_map"]) for r in filas if r["escenario"] == "E2"}
    assert len(e1) == 256 and len(e2) == 256
    assert set(e1) == set(e2)


def test_figura_5_helper_coincide_csv():
    """Los cargadores de la figura 5 leen exactamente los valores del CSV."""
    from reproduccion import _figuras as F

    p1, e1, e2, ref = F._dgamma_map_por_escenario()
    assert len(p1) == 86 and len(e1) == 256 and len(e2) == 256
    assert abs(ref - 0.08862787002666062) < 1e-12
    pe1, pe2 = F._dgamma_pareados_e1_e2()
    assert len(pe1) == 256 and len(pe2) == 256
    assert (pe1 == e1).all() and (pe2 == e2).all()
