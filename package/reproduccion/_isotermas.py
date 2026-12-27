# -*- coding: utf-8 -*-
"""V4 — datos experimentales, dominio térmico y desmagnetización.

Reconstruye las isotermas desde `isotermas_fig1.csv` (hoja Fig1-EuIn2P2 MH del
depósito Zenodo 19040387), calcula los recorridos (sentido descendente), el
dominio térmico, M_ref y la corrección desmagnetizante CGS.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ._comun import INPUTS_DIR, sha256

ISO_CSV = INPUTS_DIR / "isotermas_fig1.csv"
ISO_SHA = "2a49b796978ac95f14369ebf51d5ce7b2f56a9d1f1a69abd31ef910d750ad254"
RHO_JSON = INPUTS_DIR / "rho_euin2p2.json"


def _leer_filas(path: Path, cols: Tuple[int, int, int]) -> List[Tuple[int, float, float, float]]:
    """Lee ``(linea, T, H, M)`` de las columnas dadas; ``linea`` 1-indexada.

    Preserva la regla de salto de la versión congelada: se omiten las filas
    vacías o no numéricas en las columnas seleccionadas. El número de línea
    identifica la observación original en ``isotermas_fig1.csv`` (misma
    convención que la cota secante L4161–4165).
    """
    filas: List[Tuple[int, float, float, float]] = []
    with path.open(encoding="utf-8", newline="") as f:
        for idx, r in enumerate(csv.reader(f), start=1):
            if len(r) <= max(cols) or not r[cols[0]].strip():
                continue
            try:
                t, h, m = float(r[cols[0]]), float(r[cols[1]]), float(r[cols[2]])
            except (ValueError, IndexError):
                continue
            filas.append((idx, t, h, m))
    return filas


def _segmentar(filas: List[Tuple[int, float, float, float]]) -> List[List[Tuple[int, float, float, float]]]:
    """Segmenta en bloques: bloque nuevo si |dT| > 0.5 K (regla congelada)."""
    if not filas:
        raise SystemExit("archivo de isotermas vacío o ilegible")
    blocks: List[List[Tuple[int, float, float, float]]] = []
    cur = [filas[0]]
    for row in filas[1:]:
        if abs(row[1] - cur[-1][1]) > 0.5:
            blocks.append(cur)
            cur = [row]
        else:
            cur.append(row)
    blocks.append(cur)
    return blocks


def _diag(filas: List[Tuple[int, float, float, float]], isos: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "filas_numericas": len(filas),
        "bloques_isotermas": len(isos),
        "T_min_K": min(iso["T_K"] for iso in isos),
        "T_max_K": max(iso["T_K"] for iso in isos),
    }


def load_isotherms(path: Path = ISO_CSV, cols: Tuple[int, int, int] = (0, 1, 2)) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Segmentación idéntica a la congelada: bloque nuevo si |dT| > 0.5 K.

    Cada isoterma devuelve además dos identificadores primarios de bloque:

    - ``bloque``: índice 1-indexado del bloque en orden de adquisición;
    - ``linea_inicial``: número de fila original (1-indexado) de la primera
      observación del bloque en ``isotermas_fig1.csv``.

    La temperatura mediana ``T_K`` queda como etiqueta editorial; la identidad
    primaria de una isoterma es su ``bloque`` (dirección §6.3).
    """
    filas = _leer_filas(path, cols)
    blocks = _segmentar(filas)
    isos = []
    for bi, blk in enumerate(blocks, start=1):
        ts = np.array([x[1] for x in blk], float)
        hs = np.array([x[2] for x in blk], float) * 10000.0
        ms = np.array([x[3] for x in blk], float)
        isos.append({"T_K": float(np.median(ts)), "H_Oe": hs, "M": ms,
                     "bloque": bi, "linea_inicial": int(blk[0][0])})
    return isos, _diag(filas, isos)


def load_isotherms_with_linea(path: Path = ISO_CSV, cols: Tuple[int, int, int] = (0, 1, 2)) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Igual que :func:`load_isotherms`, conservando ``linea`` (1-indexada) por observación.

    Cada isoterma devuelve además ``linea``: el número de fila original en el
    CSV, que identifica la observación primaria. Se usa para los residuos de V5
    (trazabilidad de cada residuo a su observación original). También se añaden
    los identificadores primarios de bloque ``bloque`` y ``linea_inicial``.
    """
    filas = _leer_filas(path, cols)
    blocks = _segmentar(filas)
    isos = []
    for bi, blk in enumerate(blocks, start=1):
        linea = np.array([x[0] for x in blk], int)
        ts = np.array([x[1] for x in blk], float)
        hs = np.array([x[2] for x in blk], float) * 10000.0
        ms = np.array([x[3] for x in blk], float)
        isos.append({"T_K": float(np.median(ts)), "H_Oe": hs, "M": ms,
                     "linea": linea, "bloque": bi, "linea_inicial": int(blk[0][0])})
    return isos, _diag(filas, isos)


def recorridos(isos: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Sentido de los recorridos: cuenta pasos negativos, nulos (empates), positivos y no finitos por bloque.

    Un recorrido se clasifica como estrictamente descendente solo cuando todos sus
    pasos satisfacen ``dH < 0`` (es decir, ``pos == 0``, ``zero == 0`` y
    ``no_fin == 0``). Conserva todas las claves historicas de retorno y anade
    contadores explicitos en memoria para empates y valores no finitos.
    """
    n_desc = 0
    n_asc = 0
    n_empate = 0
    n_no_fin = 0
    n_total = 0
    pasos_negativos = 0
    pasos_nulos = 0
    pasos_positivos = 0
    pasos_no_finitos = 0
    for iso in isos:
        H = np.asarray(iso["H_Oe"], float)
        dH = np.diff(H)
        n_total += len(dH)
        fin = np.isfinite(dH)
        no_fin = int(np.sum(~fin))
        pos = int(np.sum(fin & (dH > 0.0)))
        neg = int(np.sum(fin & (dH < 0.0)))
        zero = int(np.sum(fin & (dH == 0.0)))
        pasos_negativos += neg
        pasos_nulos += zero
        pasos_positivos += pos
        pasos_no_finitos += no_fin
        if pos == 0 and zero == 0 and no_fin == 0:
            n_desc += 1
        if pos > 0:
            n_asc += 1
        if zero > 0:
            n_empate += 1
        if no_fin > 0:
            n_no_fin += 1
    pasos_no_descendentes = pasos_positivos + pasos_nulos + pasos_no_finitos
    return {
        "isotermas": len(isos),
        "pasos_total": int(n_total),
        "pasos_negativos": int(pasos_negativos),
        "pasos_nulos": int(pasos_nulos),
        "pasos_positivos": int(pasos_positivos),
        "pasos_no_finitos": int(pasos_no_finitos),
        "pasos_no_descendentes": int(pasos_no_descendentes),
        "recorridos_descendentes": int(n_desc),
        "recorridos_con_ascenso": int(n_asc),
        "recorridos_con_empate": int(n_empate),
        "recorridos_con_no_finito": int(n_no_fin),
    }


def m_ref(isos: List[Dict[str, Any]]) -> float:
    """Máximo observado de M en la orientación (no es saturación física)."""
    return float(max(float(np.max(np.abs(iso["M"]))) for iso in isos))


def dominio_termico(isos: List[Dict[str, Any]], tc: float = 24.0) -> Dict[str, Any]:
    """Distingue archivo completo, filtro nominal, ramas 7/6 y ajuste global."""
    medianas = sorted(iso["T_K"] for iso in isos)
    filtro = [t for t in medianas if 10.0 - 1e-9 <= t <= 38.0 + 1e-9]
    # ramas fijas 7/6: 13 isotermas con |t| mínimo ~0.0833
    ramas = [t for t in filtro if abs((t - tc) / tc) >= 0.0830]
    t_vals = [abs((t - tc) / tc) for t in medianas]
    return {
        "archivo_completo": {"n": len(medianas), "min_abs_t": min(t_vals)},
        "filtro_nominal_10_38": {"n": len(filtro), "min_abs_t": min(abs((t - tc) / tc) for t in filtro)},
        "ramas_7_6": {"n": len(ramas), "min_abs_t": min(abs((t - tc) / tc) for t in ramas)},
        "mediana_38": any(abs(t - 38.000245) < 1e-4 for t in medianas),
        "mediana_24": any(abs(t - 24.000720) < 1e-4 for t in medianas),
    }


def tabla_isotermas(isos: List[Dict[str, Any]], orientacion: str, tc: float = 24.0) -> List[Dict[str, Any]]:
    """Fila por isoterma: mediana térmica, nº de puntos, rangos de H y M, y |t|."""
    rows: List[Dict[str, Any]] = []
    for i, iso in enumerate(sorted(isos, key=lambda d: d["T_K"])):
        H = np.asarray(iso["H_Oe"], dtype=np.float64)
        M = np.asarray(iso["M"], dtype=np.float64)
        rows.append({
            "orientacion": orientacion, "indice": i, "T_K": float(iso["T_K"]),
            "n_puntos": int(len(H)),
            "H_min_Oe": float(np.min(H)), "H_max_Oe": float(np.max(H)),
            "M_min": float(np.min(M)), "M_max": float(np.max(M)),
            "abs_t": float(abs((iso["T_K"] - tc) / tc)),
        })
    return rows


def dominio_por_ventana(isos: List[Dict[str, Any]], orientacion: str, tc: float = 24.0) -> List[Dict[str, Any]]:
    """Dominios térmicos por definición (archivo, filtro nominal, ramas 7/6, ajuste global)."""
    medianas = sorted(iso["T_K"] for iso in isos)

    def _min_abs_t(vals: List[float]) -> float:
        return min(abs((t - tc) / tc) for t in vals)

    filtro = [t for t in medianas if 10.0 - 1e-9 <= t <= 38.0 + 1e-9]
    ramas = [t for t in filtro if abs((t - tc) / tc) >= 0.0830]
    # el ajuste global amplio coincide con el filtro nominal 10-38 (14 isotermas)
    return [
        {"orientacion": orientacion, "dominio": "archivo_completo",
         "n_isotermas": len(medianas), "min_abs_t": _min_abs_t(medianas)},
        {"orientacion": orientacion, "dominio": "filtro_nominal_10_38",
         "n_isotermas": len(filtro), "min_abs_t": _min_abs_t(filtro)},
        {"orientacion": orientacion, "dominio": "ramas_7_6",
         "n_isotermas": len(ramas), "min_abs_t": _min_abs_t(ramas)},
        {"orientacion": orientacion, "dominio": "ajuste_global_amplio",
         "n_isotermas": len(filtro), "min_abs_t": _min_abs_t(filtro)},
    ]


def rho_densidad() -> Tuple[float, float]:
    """Densidad cristalográfica y EDS desde rho_euin2p2.json."""
    data = json.loads(RHO_JSON.read_text(encoding="utf-8"))
    return float(data["density"]["rho_m_g_cm3"]), float(data["density_EDS"]["rho_m_EDS_g_cm3"])


SECANTE_LINEAS = (4161, 4165)  # 1-indexadas en isotermas_fig1.csv (T ~ 10 K, H||c)


def _secante_nc(rho_g_cm3: float, pts) -> Dict[str, Any]:
    """Cota secante N_c = 1/(4*pi*chi_ext) a partir de una secante M(H).

    ``pts`` es una secuencia de (H_T, M_emu_g); se ordena por H ascendente y se
    usa el par extremo (primero, último). También se devuelven los pares
    adyacentes como sensibilidad (ordenados por H ascendente).
    """
    orden = sorted(pts, key=lambda p: p[0])
    Hs = np.array([p[0] for p in orden], float) * 10000.0
    Ms = np.array([p[1] for p in orden], float)
    chi_ext = rho_g_cm3 * (Ms[-1] - Ms[0]) / (Hs[-1] - Hs[0])
    nc = 1.0 / (4.0 * math.pi * chi_ext)
    adyacentes = []
    for i in range(len(orden) - 1):
        dh = Hs[i + 1] - Hs[i]
        dm = Ms[i + 1] - Ms[i]
        if dh <= 0.0:
            continue
        chi_a = rho_g_cm3 * dm / dh
        adyacentes.append({
            "i": i + 1, "j": i + 2,
            "H_T_inicial": float(orden[i][0]), "H_T_final": float(orden[i + 1][0]),
            "chi_ext": float(chi_a), "N_c": float(1.0 / (4.0 * math.pi * chi_a)),
        })
    return {
        "puntos_usados": [{"linea": None, "H_T": float(p[0]), "M_emu_g": float(p[1])} for p in orden],
        "secante_completa": {
            "H_T_inicial": float(orden[0][0]), "H_T_final": float(orden[-1][0]),
            "DeltaM_emu_g": float(Ms[-1] - Ms[0]), "DeltaH_Oe": float(Hs[-1] - Hs[0]),
            "chi_ext": float(chi_ext), "N_c": float(nc),
        },
        "sensibilidad_pares_adyacentes": adyacentes,
    }


def secante_demag(isos: List[Dict[str, Any]], rho: float) -> Dict[str, Any]:
    """Cota secante N_c < 1/(4*pi*chi_ext) con trazabilidad a las filas primarias.

    Lee directamente las líneas 4161–4165 (1-indexadas) de ``isotermas_fig1.csv``
    (T ≈ 10 K, H∥c), igual que ``barrido_demag_ventanaT.calcular_cota_secante``.
    """
    # localiza las 5 observaciones primarias por número de línea
    lineas = []
    with ISO_CSV.open(encoding="utf-8", newline="") as f:
        for idx, r in enumerate(csv.reader(f), start=1):
            if SECANTE_LINEAS[0] <= idx <= SECANTE_LINEAS[1]:
                try:
                    h_t = float(r[1])
                    m = float(r[2])
                except (ValueError, IndexError):
                    continue
                lineas.append((idx, h_t, m))
    if len(lineas) < 2:
        raise SystemExit("no se pudieron leer los puntos de la cota secante L4161-4165")
    det = _secante_nc(rho, [(h, m) for _, h, m in lineas])
    puntos = [{"linea": idx, "H_T": float(h), "M_emu_g": float(m)} for idx, h, m in lineas]
    pares = det["sensibilidad_pares_adyacentes"]
    return {
        "secante_completa_Nc": float(det["secante_completa"]["N_c"]),
        "min_adyacente_Nc": float(min(a["N_c"] for a in pares)),
        "max_adyacente_Nc": float(max(a["N_c"] for a in pares)),
        "pares_adyacentes": [float(a["N_c"]) for a in pares],
        "lineas_usadas_1_indexadas": list(SECANTE_LINEAS),
        "puntos_usados": puntos,
        "secante_completa_detalle": det["secante_completa"],
        "sensibilidad_pares_adyacentes": pares,
    }


def ejecutar_v4() -> Dict[str, Any]:
    """Ejecuta V4 completo y devuelve el resultado (y las isotermas)."""
    if sha256(ISO_CSV) != ISO_SHA:
        raise SystemExit(f"SHA-256 no coincide para isotermas_fig1.csv")
    rho_m, rho_eds = rho_densidad()
    isos_c, diag_c = load_isotherms(ISO_CSV, cols=(0, 1, 2))
    isos_ab, diag_ab = load_isotherms(ISO_CSV, cols=(4, 5, 6))
    rec_c = recorridos(isos_c)
    rec_ab = recorridos(isos_ab)
    dom_c = dominio_termico(isos_c)
    sec = secante_demag(isos_c, rho_m)
    return {
        "sha256_csv": sha256(ISO_CSV),
        "rho_m_g_cm3": rho_m,
        "rho_EDS_g_cm3": rho_eds,
        "orientacion_c": {
            "diagnostico": diag_c, "recorridos": rec_c, "M_ref": m_ref(isos_c),
            "dominio_termico": dom_c, "secante_demag": sec,
        },
        "orientacion_ab": {
            "diagnostico": diag_ab, "recorridos": rec_ab, "M_ref": m_ref(isos_ab),
            "dominio_termico": dominio_termico(isos_ab),
        },
        "isotermas_c": isos_c,
        "isotermas_ab": isos_ab,
    }
