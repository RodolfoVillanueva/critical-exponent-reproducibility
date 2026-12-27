# -*- coding: utf-8 -*-
"""v0.20 — diagnóstico de curvatura firmada de las rectas MAP (§5).

Bloque determinista de física (§5 de ``direccion.md``): por isoterma y ventana,
añade un diagnóstico de **residuos firmados** de las rectas MAP en la
coordenada de Arrott–Noakes, con coordenada transformada centrada y escalada,
y compara la recta con una componente cuadrática, registrando su signo,
magnitud y reducción del RSS.

El patrón se contrasta entre las fuentes sobre **las mismas filas**
(identificadores ``bloque``/``linea`` idénticos, verificados por hash):

- **experimento**: magnetización observada, rectas en la coordenada del MAP
  focal (``fit_map_iterativo``, Tc=24 K);
- **P0_emparejado**: AN exacta (verdad V-A) sin ruido, rectas en la coordenada
  del MAP con soporte congelado recuperado (``fit_map_frozen_exact``, el mismo
  procedimiento que S17/``exactos.csv``);
- **P0_generador**: control explícito en las coordenadas generadoras (verdad
  V-A β=0.257, γ=0.864), donde la recta es exacta dentro de la precisión
  numérica;
- **P1**: AN V-A más ruido independiente de escala empírica (réplica r=0),
  rectas en la coordenada MAP **reutilizada del CSV** ``p1_replicas_map.csv``
  (población principal con soporte exacto), sin re-ejecutar el MAP.

Escalas definidas de antemano: ``rss_linea`` (RSS de la recta, en unidades de
``y = M^(1/beta)``), ``reduccion_rss`` (reducción cruda del RSS absorbida por la
componente cuadrática), ``reduccion_rss_rel`` (fracción adimensional, sólo
interpretable con RSS inicial material; ``None`` bajo el umbral de recta
esencialmente exacta), ``sqrt_rss_line_sst = sqrt(RSS/SST) = sqrt(1-R²)``
(calculada directamente) y ``magnitud_cuadratica_norm`` (RMS de la componente
cuadrática relativo al RMS de ``y``). La curvatura es descriptiva: una
curvatura sistemática reproducible en las observaciones y ausente en el
generador exacto señala incompatibilidad con esa representación, pero **no
identifica su causa física** (sin inferencia causal).

Ninguna cifra se escribe a mano: todo procede de las funciones deterministas de
``_comun``, ``_map``, ``_pareados`` y de los CSV ya materializados.
"""
from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._comun import OUTPUT_DIR, _ols
from ._map import fit_map_iterativo
from ._pareados import (
    realizar_exacta,
    realizar_an_ruidosa,
    _canon_linea,
    generador_pcg64,
    _hash_innovaciones,
    CLAVE_P1,
)
from ._influencia import (
    TC_FOCAL,
    T_MIN,
    T_MAX,
    H_MAX,
    WINDOWS,
    focal_members_bloques,
    fit_map_frozen_exact,
)

CAND = OUTPUT_DIR
DATOS_PAREADOS = CAND / "datos" / "pareados"

P1_R = 0  # réplica representativa de P1 (soporte exacto, población principal)
MIN_PTS_CUADRATICO = 4  # mínimo de puntos por isoterma para el ajuste cuadrático

# Regla numérica de «recta esencialmente exacta» (validacion_3.md §3.2). El
# criterio operativo es NORMALIZADO (independiente de la escala de y = M^(1/β),
# que con β ≈ 0.257 ronda 1e7): ``sqrt(RSS_line/SST) = sqrt(1-R²)`` por debajo
# de ``UMBRAL_SQRT_RSS_SST`` declara la falta de ajuste lineal no material y, por
# tanto, la reducción RELATIVA del RSS (0/0) no interpretable (``None``). El
# umbral absoluto histórico ``rss_line < 1e-6`` dependía de la escala de y y
# dejaba de reconocer como exacta una desviación diminuta en y grande.
UMBRAL_RSS_EXACTO = 1e-6   # umbral absoluto histórico (documentado, ya no operativo)
UMBRAL_SQRT_RSS_SST = 1e-4  # umbral normalizado operativo de falta de ajuste material


def _hash_ints(ids: Sequence[int]) -> str:
    """SHA-256 de la secuencia de identificadores de fila (orden canónico)."""
    h = hashlib.sha256()
    h.update(np.asarray(list(ids), dtype=np.int64).tobytes())
    return h.hexdigest()


def _filtrar_ventana(isos: Sequence[Dict[str, Any]], hmin: float) -> List[Dict[str, Any]]:
    """Filtro de ventana idéntico al del MAP (N=0, campo interno = campo aplicado).

    Devuelve por isoterma ``(T_K, bloque, H, M, linea)`` con
    ``H ∈ [hmin, H_MAX]``, ``H > 0``, ``M > 0`` y al menos 3 puntos.
    """
    canon = _canon_linea(isos)
    out: List[Dict[str, Any]] = []
    for iso in canon:
        if not (T_MIN - 1e-9 <= iso["T_K"] <= T_MAX + 1e-9):
            continue
        H = iso["H_Oe"]
        M = iso["M"]
        L = iso["linea"]
        mask = (H >= hmin - 1e-9) & (H <= H_MAX + 1e-9) & (H > 0.0) & (M > 0.0)
        if int(np.sum(mask)) < 3:
            continue
        d: Dict[str, Any] = {"T_K": float(iso["T_K"]), "H": H[mask],
                             "M": M[mask], "linea": L[mask]}
        if "bloque" in iso:
            d["bloque"] = iso["bloque"]
        out.append(d)
    return out


def _curvatura_iso(d: Dict[str, Any], beta: float, gamma: float
                   ) -> Optional[Dict[str, Any]]:
    """Diagnóstico de curvatura firmada de una isoterma en la coordenada MAP.

    ``x = (H/M)^(1/gamma)``, ``y = M^(1/beta)``; recta ``y = a + b·x`` (OLS),
    residuos firmados ``e = y - (a + b·x)``; coordenada transformada centrada y
    escalada ``z = (x - media(x))/desv(x)``; componente cuadrática
    ``y = a' + b'·x + c·z²``. Registra el signo y la magnitud de ``c``, el RSS de
    la recta y del modelo cuadrático, la reducción absoluta (cruda) y relativa, y
    dos magnitudes normalizadas reproducibles: ``sqrt_rss_line_sst =
    sqrt(RSS_line/SST)`` (desviación de la recta normalizada, es decir
    ``sqrt(1-R²)`` calculada directamente) y ``magnitud_cuadratica_norm`` (RMS de
    la componente cuadrática ``c2·z²`` relativo al RMS de ``y``). La reducción
    relativa se devuelve ``None`` (no interpretable) cuando la recta es
    esencialmente exacta (``sqrt_rss_line_sst < UMBRAL_SQRT_RSS_SST``): con una
    falta de ajuste lineal no material, la fracción eliminada es 0/0 y no mide
    curvatura. Devuelve ``None`` si la isoterma es degenerada o no finita.
    """
    H = d["H"]
    M = d["M"]
    n = int(len(M))
    if n < MIN_PTS_CUADRATICO:
        return None
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        x = np.power(H / M, 1.0 / gamma)
        y = np.power(M, 1.0 / beta)
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
        return None
    lin = _ols(x, y)
    if not (math.isfinite(lin["slope"]) and math.isfinite(lin["intercept"])):
        return None
    a_lin = float(lin["intercept"])
    b_lin = float(lin["slope"])
    e_line = y - (a_lin + b_lin * x)
    rss_line = float(np.dot(e_line, e_line))
    ymean = float(np.mean(y))
    sst = float(np.dot(y - ymean, y - ymean))
    rms_y = math.sqrt(sst / n) if (n > 0 and sst > 0.0) else 0.0
    # magnitud normalizada de la desviación de la recta: sqrt(RSS/SST)=sqrt(1-R²),
    # calculada directamente (adimensional y reproducible).
    sqrt_rss_line_sst = (math.sqrt(rss_line / sst)
                         if (sst > 0.0 and rss_line > 0.0) else 0.0)
    # Recta esencialmente exacta: falta de ajuste lineal no material (criterio
    # normalizado, independiente de la escala de y). Bajo este umbral la reducción
    # RELATIVA del RSS es 0/0 y no es interpretable (None), aunque el coeficiente
    # cuadrático c2 pueda ser numéricamente distinto de cero.
    linea_exacta = sqrt_rss_line_sst < UMBRAL_SQRT_RSS_SST
    xm = float(np.mean(x))
    xs = float(np.std(x))
    if not (xs > 0.0) or not math.isfinite(xs):
        return None
    z = (x - xm) / xs
    A = np.column_stack([np.ones(n), x, z * z])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    c2 = float(coef[2])
    y_hat = coef[0] + coef[1] * x + c2 * z * z
    rss_quad = float(np.dot(y - y_hat, y - y_hat))
    reduccion = rss_line - rss_quad
    # reducción relativa: sólo cuando la falta de ajuste de la recta es material;
    # bajo el umbral es no interpretable (None), no cero.
    reduccion_rel = None if (linea_exacta or rss_line <= 0.0) else (reduccion / rss_line)
    rms = math.sqrt(rss_line / n) if rss_line > 0.0 else 0.0
    signo = 0 if linea_exacta or abs(c2) < 1e-15 else (1 if c2 > 0.0 else -1)
    # magnitud normalizada de la componente cuadrática (RMS de c2·z² / RMS de y).
    quad = c2 * z * z
    quad_rms = math.sqrt(float(np.dot(quad, quad)) / n) if n > 0 else 0.0
    magnitud_cuadratica_norm = (quad_rms / rms_y) if rms_y > 0.0 else None
    return {
        "T_K": d["T_K"], "bloque": d.get("bloque"), "n": n,
        "a": a_lin, "b": b_lin, "r2": float(lin["r2"]),
        "sst": sst, "rms_y": rms_y,
        "c2": c2, "signo_c2": signo,
        "linea_exacta": linea_exacta,
        "rss_linea": rss_line, "rss_cuad": rss_quad,
        "reduccion_rss": reduccion, "reduccion_rss_rel": reduccion_rel,
        "rms_residual": rms,
        "sqrt_rss_line_sst": sqrt_rss_line_sst,
        "magnitud_cuadratica_norm": magnitud_cuadratica_norm,
        "curvatura_norm": (abs(c2) / rms) if (rms > 0.0 and not linea_exacta) else None,
    }


def curvatura_por_isoterma(isos: Sequence[Dict[str, Any]], hmin: float,
                           beta: float, gamma: float) -> List[Dict[str, Any]]:
    """Lista de diagnósticos de curvatura por isoterma de una ventana."""
    filas: List[Dict[str, Any]] = []
    for d in _filtrar_ventana(isos, hmin):
        r = _curvatura_iso(d, beta, gamma)
        if r is not None:
            filas.append(r)
    return filas


def _resumen(filas: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Resumen del patrón de curvatura: signos, escalas absolutas y reducción.

    ``median_rss_linea`` (escala absoluta de falta de ajuste de la recta, en
    unidades de ``y = M^(1/beta)``) separa el generador exacto P0 (≈ 0), el
    ruido P1 (nivel pequeño) y el experimento (desviación sistemática grande).
    ``median_reduccion_rss_rel`` es la fracción adimensional absorbida por la
    componente cuadrática; sólo se agrega sobre las isotermas con RSS material
    (``reduccion_rss_rel is not None``). ``median_sqrt_rss_line_sst`` y
    ``median_magnitud_cuadratica_norm`` son las magnitudes normalizadas
    reproducibles que complementan (y sustituyen, cuando el RSS inicial es
    diminuto) a la reducción relativa.
    """
    n = len(filas)
    if n == 0:
        return {"n_iso": 0, "n_pos": 0, "n_neg": 0, "n_zero": 0,
                "median_rss_linea": None, "median_reduccion_rss": None,
                "median_reduccion_rel": None, "max_reduccion_rel": None,
                "n_rel_interpretable": 0,
                "median_sqrt_rss_line_sst": None,
                "median_magnitud_cuadratica_norm": None,
                "fraccion_signo_dominante": None}
    signos = [f["signo_c2"] for f in filas]
    n_pos = sum(1 for s in signos if s > 0)
    n_neg = sum(1 for s in signos if s < 0)
    n_zero = n - n_pos - n_neg
    rss_lineas = [f["rss_linea"] for f in filas]
    reducciones = [f["reduccion_rss"] for f in filas]
    rels = [float(f["reduccion_rss_rel"]) for f in filas
            if f["reduccion_rss_rel"] is not None]
    sqrt_rss = [float(f["sqrt_rss_line_sst"]) for f in filas
                if f["sqrt_rss_line_sst"] is not None]
    mag_cuad = [float(f["magnitud_cuadratica_norm"]) for f in filas
                if f["magnitud_cuadratica_norm"] is not None]
    return {
        "n_iso": n,
        "n_pos": n_pos, "n_neg": n_neg, "n_zero": n_zero,
        "median_rss_linea": float(np.median(rss_lineas)),
        "median_reduccion_rss": float(np.median(reducciones)),
        "median_reduccion_rel": float(np.median(rels)) if rels else None,
        "max_reduccion_rel": float(np.max(rels)) if rels else None,
        "n_rel_interpretable": len(rels),
        "median_sqrt_rss_line_sst": float(np.median(sqrt_rss)) if sqrt_rss else None,
        "median_magnitud_cuadratica_norm": float(np.median(mag_cuad)) if mag_cuad else None,
        "fraccion_signo_dominante": float(max(n_pos, n_neg) / n),
    }


def _ids_ventana(isos: Sequence[Dict[str, Any]], hmin: float) -> Dict[str, Any]:
    """Secuencia de identificadores de fila (``linea``) de una ventana y su hash."""
    filas = _filtrar_ventana(isos, hmin)
    ids: List[int] = []
    for d in filas:
        ids.extend(int(x) for x in d["linea"])
    return {"n_pts": len(ids), "hash_ids": _hash_ints(ids) if ids else None}


def _p1_exponentes(r: int = P1_R) -> Tuple[Optional[Dict[str, Tuple[float, float]]],
                                            Optional[Dict[str, Any]]]:
    """Exponentes MAP de P1 reutilizados desde ``p1_replicas_map.csv`` (réplica ``r``).

    Devuelve ``({ventana: (beta, gamma)}, metadatos_de_poblacion)``. ``None`` si
    el CSV no existe o la réplica no está disponible con ambas ventanas. El
    metadato documenta el soporte exacto (población principal) sin re-ejecutar
    el MAP.
    """
    path = DATOS_PAREADOS / "p1_replicas_map.csv"
    if not path.exists():
        return None, None
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    sel = [rw for rw in rows if rw.get("r") == str(r)]
    if len(sel) != 2:
        return None, None
    out: Dict[str, Tuple[float, float]] = {}
    soporte_ok = True
    converged_ok = True
    for rw in sel:
        wn = rw.get("ventana")
        try:
            b = float(rw["beta"])
            g = float(rw["gamma"])
        except (TypeError, ValueError):
            return None, None
        out[wn] = (b, g)
        soporte_ok = soporte_ok and (rw.get("soporte_exacto") == "True")
        converged_ok = converged_ok and (rw.get("converged") == "True")
    meta = {"r": int(r), "soporte_exacto": bool(soporte_ok),
            "converged": bool(converged_ok),
            "poblacion": "principal_soporte_exacto",
            "nota": ("exponentes MAP reutilizados de p1_replicas_map.csv "
                     "(réplica r=0, soporte exacto); sin re-ejecutar el MAP")}
    return out, meta


def diagnostico_curvatura(isos_hc: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Diagnóstico de curvatura firmada §5 para experimento, P0 y P1.

    ``isos_hc`` debe portar ``bloque`` y ``linea`` (``load_isotherms_with_linea``)
    para la trazabilidad de filas; las fuentes sintéticas se regeneran sobre la
    misma grilla (``realizar_exacta``/``realizar_an_ruidosa``) con idénticos
    identificadores, y la igualdad de filas se verifica por hash.

    Poblaciones devueltas: ``experimento`` (MAP focal Tc=24 K), ``P0_emparejado``
    (coordenadas del MAP con soporte congelado recuperado, idéntico a S17),
    ``P0_generador`` (coordenadas generadoras V-A) y ``P1`` (exponentes MAP
    reutilizados del CSV de campaña). Cada población documenta la procedencia de
    sus coordenadas en el campo ``coordenadas``.
    """
    ids_exp = {wn: _ids_ventana(isos_hc, hmin) for wn, hmin in WINDOWS}

    # coordenada MAP focal del experimento (Tc=24 K)
    foc: Dict[str, Dict[str, float]] = {}
    for wn, hmin in WINDOWS:
        res = fit_map_iterativo(isos_hc, T_min=T_MIN, T_max=T_MAX, H_min_Oe=hmin,
                                H_max_Oe=H_MAX, tc_mode="fijo_impreso", tc_fixed=TC_FOCAL)
        foc[wn] = {"beta": float(res["beta"]), "gamma": float(res["gamma"])}

    resultado: Dict[str, Any] = {"numpy": np.__version__, "tc_focal": float(TC_FOCAL)}

    # experimento
    exp: Dict[str, Dict[str, Any]] = {}
    for wn, hmin in WINDOWS:
        filas = curvatura_por_isoterma(isos_hc, hmin, foc[wn]["beta"], foc[wn]["gamma"])
        exp[wn] = {"beta": foc[wn]["beta"], "gamma": foc[wn]["gamma"],
                   "coordenadas": "MAP_focal_Tc_24K",
                   "filas": filas, "resumen": _resumen(filas)}
    resultado["experimento"] = exp

    # P0 (exacta, sin ruido): dos poblaciones distinguidas (validacion_3.md §3.2).
    #
    # - ``P0_emparejado``: coordenadas RECUPERADAS por el MAP con soporte
    #   congelado (``fit_map_frozen_exact``, el mismo procedimiento que S17 y
    #   ``datos/pareados/exactos.csv``). El error de recuperación de los
    #   exponentes (β ≈ 0.2570033 en vez de 0.257) introduce una curvatura
    #   espuria cuyo RSS inicial es diminuto.
    # - ``P0_generador``: control explícito en las coordenadas generadoras
    #   (verdad V-A β=0.257, γ=0.864), donde la recta es exacta dentro de la
    #   precisión numérica.
    meta_p0 = realizar_exacta(isos_hc, "V-A")
    ids_p0 = {wn: _ids_ventana(meta_p0["isos"], hmin) for wn, hmin in WINDOWS}
    b_true, g_true = float(meta_p0["beta_true"]), float(meta_p0["gamma_true"])
    lower_b, upper_b, _ = focal_members_bloques(isos_hc, tc=TC_FOCAL)

    p0_emp: Dict[str, Dict[str, Any]] = {}
    for wn, hmin in WINDOWS:
        res = fit_map_frozen_exact(meta_p0["isos"], lower_b, upper_b, tc=TC_FOCAL,
                                   T_min=T_MIN, T_max=T_MAX, H_min=hmin, H_max=H_MAX)
        b, g = float(res["beta"]), float(res["gamma"])
        filas = curvatura_por_isoterma(meta_p0["isos"], hmin, b, g)
        p0_emp[wn] = {"beta": b, "gamma": g,
                      "coordenadas": "MAP_congelado_recuperado_S17",
                      "converged": bool(res["converged"]),
                      "filas": filas, "resumen": _resumen(filas)}
    resultado["P0_emparejado"] = p0_emp

    p0_gen: Dict[str, Dict[str, Any]] = {}
    for wn, hmin in WINDOWS:
        filas = curvatura_por_isoterma(meta_p0["isos"], hmin, b_true, g_true)
        p0_gen[wn] = {"beta": b_true, "gamma": g_true,
                      "coordenadas": "generadoras_V_A",
                      "filas": filas, "resumen": _resumen(filas)}
    resultado["P0_generador"] = p0_gen

    # P1 (AN + ruido, réplica r=0; exponentes reutilizados del CSV)
    exp_p1, meta_p1_exp = _p1_exponentes(P1_R)
    meta_p1 = realizar_an_ruidosa(isos_hc, P1_R, "V-A")
    ids_p1 = {wn: _ids_ventana(meta_p1["isos"], hmin) for wn, hmin in WINDOWS}
    p1: Dict[str, Dict[str, Any]] = {}
    for wn, hmin in WINDOWS:
        if exp_p1 is None or wn not in exp_p1:
            p1[wn] = {"beta": None, "gamma": None, "coordenadas": None,
                      "filas": [], "resumen": _resumen([]), "disponible": False}
            continue
        b, g = exp_p1[wn]
        filas = curvatura_por_isoterma(meta_p1["isos"], hmin, b, g)
        p1[wn] = {"beta": b, "gamma": g,
                  "coordenadas": "MAP_reutilizado_p1_replicas_map",
                  "filas": filas, "resumen": _resumen(filas), "disponible": True,
                  "poblacion": meta_p1_exp}
    resultado["P1"] = p1
    if meta_p1_exp is not None:
        resultado["P1_poblacion"] = meta_p1_exp

    # igualdad de filas entre las tres fuentes (hash de identificadores)
    checks: Dict[str, Dict[str, Any]] = {}
    for wn, hmin in WINDOWS:
        checks[wn] = {
            "hash_ids_experimento": ids_exp[wn]["hash_ids"],
            "hash_ids_P0": ids_p0[wn]["hash_ids"],
            "hash_ids_P1": ids_p1[wn]["hash_ids"],
            "n_pts": ids_exp[wn]["n_pts"],
            "P0_filas_identicas": ids_p0[wn]["hash_ids"] == ids_exp[wn]["hash_ids"],
            "P1_filas_identicas": ids_p1[wn]["hash_ids"] == ids_exp[wn]["hash_ids"],
        }
    resultado["igualdad_filas"] = checks
    return resultado


# ---------------------------------------------------------------------------
# Curvatura de P1 sobre las 86 réplicas comparables (validacion_2.md §2)
# ---------------------------------------------------------------------------

def _parse_float(s: Any) -> Optional[float]:
    """Convierte un valor de CSV a float finito; ``None`` si vacío/inválido."""
    if s in (None, ""):
        return None
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _p1_csv_indice() -> Optional[Tuple[Dict[Tuple[int, str], Dict[str, Any]], List[int]]]:
    """Índice ``{(r, ventana): campos}`` y réplicas ordenadas de ``p1_replicas_map.csv``.

    Devuelve ``None`` si el CSV de campaña no existe (partida en limpio sin
    ejecutar ``CAMPANA``): la curvatura extendida de P1 no puede materializarse.
    """
    path = DATOS_PAREADOS / "p1_replicas_map.csv"
    if not path.exists():
        return None
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    idx: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for row in rows:
        try:
            r = int(row["r"])
        except (TypeError, ValueError):
            continue
        wn = row.get("ventana")
        idx[(r, wn)] = {
            "beta": _parse_float(row.get("beta")),
            "gamma": _parse_float(row.get("gamma")),
            "converged": row.get("converged") == "True",
            "soporte_exacto": row.get("soporte_exacto") == "True",
            "hash_innovaciones": row.get("hash_innovaciones", ""),
        }
    rs = sorted({k[0] for k in idx})
    return idx, rs


def _hash_innovaciones_p1(isos_hc: Sequence[Dict[str, Any]], r: int) -> str:
    """SHA-256 de las innovaciones normales de P1 (réplica ``r``).

    Replica la secuencia de extracciones de ``_pareados._an_sobre_grilla`` con la
    clave ``[20261214, 14, 1, r]`` (por isoterma en orden de ``bloque`` ascendente),
    idéntica a ``_campana._hash_innovaciones_p1``. Se usa para verificar que la
    realización regenerada coincide con la que produjo el CSV de campaña.
    """
    rng = generador_pcg64(CLAVE_P1 + [int(r)])
    zs: List[np.ndarray] = []
    for iso in sorted(isos_hc, key=lambda d: d.get("bloque", 0)):
        zs.append(rng.normal(0.0, 1.0, size=len(iso["H_Oe"])))
    return _hash_innovaciones(zs)


def _signo_summary(signos: Sequence[int], rels: Sequence[Any],
                   sqrt_rss: Optional[Sequence[Any]] = None,
                   mag_cuad: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    """Resumen del patrón de curvatura: signo del término cuadrático, reducción
    relativa del RSS y magnitudes normalizadas reproducibles (sqrt(RSS/SST) y
    componente cuadrática normalizada). No agrega ``c2`` absoluto (cuyas unidades
    dependen de la isoterma)."""
    n = len(signos)
    if n == 0:
        return {"n": 0, "n_pos": 0, "n_neg": 0, "n_zero": 0,
                "fraccion_pos": None, "fraccion_neg": None,
                "median_reduccion_rel": None, "q05_reduccion_rel": None,
                "q95_reduccion_rel": None,
                "median_sqrt_rss_line_sst": None,
                "median_magnitud_cuadratica_norm": None}
    n_pos = sum(1 for s in signos if s > 0)
    n_neg = sum(1 for s in signos if s < 0)
    n_zero = n - n_pos - n_neg
    rels_v = [float(x) for x in rels if x is not None and math.isfinite(float(x))]
    sqrt_v = [float(x) for x in (sqrt_rss or [])
              if x is not None and math.isfinite(float(x))]
    mag_v = [float(x) for x in (mag_cuad or [])
             if x is not None and math.isfinite(float(x))]
    return {
        "n": n, "n_pos": n_pos, "n_neg": n_neg, "n_zero": n_zero,
        "fraccion_pos": (n_pos / n),
        "fraccion_neg": (n_neg / n),
        "median_reduccion_rel": float(np.median(rels_v)) if rels_v else None,
        "q05_reduccion_rel": float(np.quantile(rels_v, 0.05)) if rels_v else None,
        "q95_reduccion_rel": float(np.quantile(rels_v, 0.95)) if rels_v else None,
        "median_sqrt_rss_line_sst": float(np.median(sqrt_v)) if sqrt_v else None,
        "median_magnitud_cuadratica_norm": float(np.median(mag_v)) if mag_v else None,
    }


def curvatura_p1_replicas(isos_hc: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Curvatura firmada de P1 sobre las réplicas comparables (población principal).

    Lee los exponentes MAP de cada réplica desde ``p1_replicas_map.csv`` (sin
    re-ejecutar el MAP ni repetir la campaña), regenera las innovaciones de P1
    (clave ``[20261214, 14, 1, r]``) y verifica su hash contra el almacenado.
    Sobre las réplicas **comparables** (convergencia + soporte exacto en ambas
    ventanas, 86/128 en P1) calcula, por ventana e isoterma, el **signo del
    término cuadrático**, la **reducción relativa del RSS** (adimensional) y las
    magnitudes normalizadas reproducibles ``sqrt_rss_line_sst`` y
    ``magnitud_cuadratica_norm``. No agrega el ``c2`` absoluto entre escalas
    distintas.

    Devuelve ``{disponible, n_intentadas, n_comparables,
    hash_innovaciones_verificado_todas, filas, resumen}``. ``filas`` tiene una
    entrada por ``(réplica, ventana, isoterma)`` y ``resumen`` el detalle por
    ventana, isoterma y réplica.
    """
    idx_rs = _p1_csv_indice()
    if idx_rs is None:
        resumen = {"disponible": False,
                   "motivo": "p1_replicas_map.csv ausente (campaña no ejecutada)"}
        return {"disponible": False, "n_intentadas": 0, "n_comparables": 0,
                "hash_innovaciones_verificado_todas": False,
                "filas": [], "resumen": resumen}
    idx, rs = idx_rs
    comparables = [r for r in rs
                   if idx[(r, "20-40")]["converged"] and idx[(r, "30-40")]["converged"]
                   and idx[(r, "20-40")]["soporte_exacto"]
                   and idx[(r, "30-40")]["soporte_exacto"]]
    comparables_set = set(comparables)

    hash_ok: Dict[int, bool] = {}
    for r in rs:
        hz = _hash_innovaciones_p1(isos_hc, r)
        stored = idx[(r, "20-40")]["hash_innovaciones"]
        hash_ok[r] = bool(hz == stored)

    filas: List[Dict[str, Any]] = []
    for r in comparables:
        meta = realizar_an_ruidosa(isos_hc, r, "V-A")
        for wn, hmin in WINDOWS:
            b = idx[(r, wn)]["beta"]
            g = idx[(r, wn)]["gamma"]
            if b is None or g is None:
                continue
            for d in _filtrar_ventana(meta["isos"], hmin):
                res = _curvatura_iso(d, b, g)
                if res is None:
                    continue
                filas.append({
                    "r": r, "ventana": wn,
                    "T_K": res["T_K"], "bloque": res["bloque"], "n": res["n"],
                    "signo_c2": res["signo_c2"],
                    "reduccion_rss_rel": res["reduccion_rss_rel"],
                    "linea_exacta": res["linea_exacta"],
                    "c2": res["c2"],
                    "rss_linea": res["rss_linea"],
                    "reduccion_rss": res["reduccion_rss"],
                    "sqrt_rss_line_sst": res["sqrt_rss_line_sst"],
                    "magnitud_cuadratica_norm": res["magnitud_cuadratica_norm"],
                })

    resumen: Dict[str, Any] = {
        "disponible": True,
        "poblacion": "principal_soporte_exacto",
        "n_intentadas": len(rs),
        "n_comparables": len(comparables),
        "hash_innovaciones_verificado_todas": bool(all(hash_ok.values())),
        "n_hash_no_verificado": sum(1 for r in rs if not hash_ok[r]),
        "por_ventana": {},
    }
    for wn, _ in WINDOWS:
        sub = [f for f in filas if f["ventana"] == wn]
        replicas_ventana = sorted({f["r"] for f in sub})
        by_iso: Dict[Any, Dict[str, Any]] = {}
        for f in sub:
            g = by_iso.setdefault(f["bloque"], {"T_K": f["T_K"], "signos": [],
                                               "rels": [], "sqrt_rss": [],
                                               "mag_cuad": []})
            g["signos"].append(f["signo_c2"])
            g["rels"].append(f["reduccion_rss_rel"])
            g["sqrt_rss"].append(f["sqrt_rss_line_sst"])
            g["mag_cuad"].append(f["magnitud_cuadratica_norm"])
        por_isoterma = [
            {"T_K": by_iso[bloque]["T_K"], "bloque": bloque,
             **_signo_summary(by_iso[bloque]["signos"], by_iso[bloque]["rels"],
                              by_iso[bloque]["sqrt_rss"],
                              by_iso[bloque]["mag_cuad"])}
            for bloque in sorted(by_iso)
        ]
        by_rep: Dict[int, Dict[str, Any]] = {}
        for f in sub:
            g = by_rep.setdefault(f["r"], {"signos": [], "rels": [],
                                          "sqrt_rss": [], "mag_cuad": []})
            g["signos"].append(f["signo_c2"])
            g["rels"].append(f["reduccion_rss_rel"])
            g["sqrt_rss"].append(f["sqrt_rss_line_sst"])
            g["mag_cuad"].append(f["magnitud_cuadratica_norm"])
        por_replica = [
            {"r": r, **_signo_summary(by_rep[r]["signos"], by_rep[r]["rels"],
                                      by_rep[r]["sqrt_rss"], by_rep[r]["mag_cuad"])}
            for r in sorted(by_rep)
        ]
        resumen["por_ventana"][wn] = {
            "n_comparables": len(replicas_ventana),
            "n_iso": len(por_isoterma),
            "agregado": _signo_summary([f["signo_c2"] for f in sub],
                                       [f["reduccion_rss_rel"] for f in sub],
                                       [f["sqrt_rss_line_sst"] for f in sub],
                                       [f["magnitud_cuadratica_norm"] for f in sub]),
            "por_isoterma": por_isoterma,
            "por_replica": por_replica,
        }
    return {"disponible": True, "n_intentadas": len(rs),
            "n_comparables": len(comparables),
            "hash_innovaciones_verificado_todas": bool(all(hash_ok.values())),
            "filas": filas, "resumen": resumen}
