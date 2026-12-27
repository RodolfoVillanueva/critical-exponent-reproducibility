# -*- coding: utf-8 -*-
"""v0.20 — Documental: sensibilidad geométrica a T (§6.1) y vías de δ (§6.2).

§6.1 — Intervalo de umbral T que conserva el recuento 11/12. Usa la identidad
``inf_{|ρ|<1} D²(ρ) = max(x², y²)`` con aritmética racional exacta
(``fractions.Fraction``) sobre los cuadrados σ² < b² = Δ²/T, sin pasar por √T en
flotante. Comprueba los extremos abiertos/cerrados y los puntos adyacentes.

§6.2 — Poblaciones de la Tabla I (denominadores) y procedencia de δ por ruta,
clasificada desde la columna ``origen_estimacion_delta`` del CSV consolidado en
cuatro vías: (1) medición independiente, (2) cálculo mediante Widom,
(3) estimación conjunta (incl. MEC), (4) procedencia insuficientemente
documentada.

Ninguna cifra se escribe a mano.
"""
from __future__ import annotations

import csv
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ._comun import INPUTS_DIR
from . import _widom as W
from ._geometria import triada_pares, FACTOR_LECTURA2

RECOUNT = INPUTS_DIR / "c2_primary_audit_recount_v0.2.csv"

ENTRADAS = INPUTS_DIR / "widom_entradas_12_unidades_consolidadas_v0.2.csv"


# ---------------------------------------------------------------------------
# §6.1 — intervalo de T
# ---------------------------------------------------------------------------

def _d_inf_sq_por_fila() -> List[Tuple[str, Fraction]]:
    """D_inf² = min sobre pares de max((Δβ/σβ)², (Δγ/σγ)²), exacto, por fila."""
    pares = triada_pares()
    filas: List[Tuple[str, Fraction]] = []
    with RECOUNT.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sb = W.frac(row["sigma_beta"])
            sg = W.frac(row["sigma_gamma"])
            vals: List[Fraction] = []
            for _n1, _n2, db, dg in pares:
                x2 = (db / sb) ** 2
                y2 = (dg / sg) ** 2
                vals.append(max(x2, y2))
            filas.append((row["row"], min(vals)))
    return filas


def _contar_sobre_umbral(T: Fraction, filas: List[Tuple[str, Fraction]]) -> int:
    """Número de filas con D_inf² > T (estricto)."""
    return sum(1 for _row, d2 in filas if d2 > T)


def intervalo_t() -> Dict[str, Any]:
    """Intervalo de T que conserva 11/12, en ambas lecturas, con extremos exactos."""
    filas = _d_inf_sq_por_fila()
    orden = sorted(filas, key=lambda r: r[1])
    v1_row, v1 = orden[0]
    v2_row, v2 = orden[1]
    f2 = FACTOR_LECTURA2 ** 2  # 1.959964²

    # umbrales críticos esperados (§6.1)
    esperado_v1 = Fraction(2601, 2500)       # 1.0404
    esperado_v2 = Fraction(68121, 2500)      # 27.2484

    # lectura 1: [v1, v2)
    # lectura 2: [v1·f², v2·f²)
    # intersección: [v1·f², v2)
    v1_f2 = v1 * f2
    v2_f2 = v2 * f2
    interseccion = (v1_f2, v2)

    T_conv = W.UMBRAL  # 5.991

    # Lectura 2: la barra se DIVIDE por f (dirección §6.1, _geometria §8.2), de
    # modo que la distancia estandarizada cuadrada efectiva es f²·D². Los
    # extremos de la segunda lectura deben evaluarse sobre esas distancias
    # escaladas (no sobre las de la primera lectura): D²_eff > v·f² ⟺ D² > v.
    filas_l2 = [(row, d2 * f2) for row, d2 in filas]

    # comprobación de extremos abiertos/cerrados y puntos adyacentes
    eps = Fraction(1, 10 ** 9)
    conteos = {
        "en_v1_lectura1": _contar_sobre_umbral(v1, filas),           # 11 (cerrado)
        "en_v2_lectura1": _contar_sobre_umbral(v2, filas),           # 10 (abierto)
        "bajo_v1": _contar_sobre_umbral(v1 - eps, filas),            # 12
        "sobre_v2": _contar_sobre_umbral(v2 + eps, filas),           # 10
        "en_v1_f2_lectura2": _contar_sobre_umbral(v1_f2, filas_l2),  # 11 (cerrado)
        "en_v2_f2_lectura2": _contar_sobre_umbral(v2_f2, filas_l2),  # 10 (abierto)
        "bajo_v1_f2_lectura2": _contar_sobre_umbral(v1_f2 - eps, filas_l2),  # 12
        "sobre_v2_f2_lectura2": _contar_sobre_umbral(v2_f2 + eps, filas_l2),  # 10
    }

    return {
        "n_filas": len(filas),
        "v1": {"row": v1_row, "valor_exacto": str(v1),
               "valor_decimal": float(v1), "coincide_esperado": v1 == esperado_v1},
        "v2": {"row": v2_row, "valor_exacto": str(v2),
               "valor_decimal": float(v2), "coincide_esperado": v2 == esperado_v2},
        "lectura1_intervalo": {"inferior": str(v1), "superior": str(v2),
                               "inferior_abierto": False, "superior_abierto": True},
        "lectura2_intervalo": {"inferior": str(v1_f2), "superior": str(v2_f2),
                               "inferior_abierto": False, "superior_abierto": True},
        "interseccion": {"inferior": str(interseccion[0]), "superior": str(interseccion[1])},
        "T_convencional": str(T_conv),
        "T_en_lectura1": bool(v1 <= T_conv < v2),
        "T_en_lectura2": bool(v1_f2 <= T_conv < v2_f2),
        "T_en_interseccion": bool(interseccion[0] <= T_conv < interseccion[1]),
        "conteos_extremos": conteos,
    }


# ---------------------------------------------------------------------------
# §6.2 — vías de δ y poblaciones
# ---------------------------------------------------------------------------

def _categoria_delta(origen: str) -> str:
    o = origen.strip()
    if "derivado con ecs" in o or "MEC" in o or "simult" in o:
        return "conjunta_mec"
    if "Widom" in o or "widom" in o:
        return "widom"
    if "independiente" in o.lower() or "isoterma" in o.lower():
        return "independiente"
    return "insuficiente"


def vias_delta() -> Dict[str, Any]:
    """Procedencia de δ por ruta canónica, con índice por estudio y método."""
    rutas: List[Dict[str, Any]] = []
    with ENTRADAS.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["rama_documental"] == "variante_documental":
                continue
            if row["incorporacion_al_resultado_vigente"].startswith("no"):
                continue
            origen = row["origen_estimacion_delta"]
            rutas.append({
                "unidad": row["unidad"],
                "estudio": row["articulo_autor_anio"],
                "metodo": row["ruta"],
                "origen_estimacion_delta": origen,
                "categoria": _categoria_delta(origen),
                "doi": row["doi"],
            })

    conteo: Dict[str, int] = {"independiente": 0, "widom": 0,
                              "conjunta_mec": 0, "insuficiente": 0}
    for r in rutas:
        conteo[r["categoria"]] += 1

    return {"rutas": rutas, "n_rutas": len(rutas), "conteo": conteo}


def poblaciones() -> Dict[str, Any]:
    """Regenera los denominadores de la Tabla I desde los inventarios (§6.2).

    Además de los cinco denominadores históricos, materializa la auditoría de
    clases C/R/X (compatible / racional / excluida) por población y las claves
    de inclusión/exclusión que sustentan cada denominador, para que el índice
    sea verificable por estudio y método sin depender del texto del manuscrito.
    """
    rn = W.resolucion_nominal()
    ee = W.escala_estadistica()
    v1 = W.v1_clasificar("primaria", "principal")
    sim = W.v2_simultaneo()
    n_rutas = {k: int(v) for k, v in v1["n_rutas"].items() if k != "total"}
    n_unidades = {k: int(v) for k, v in v1["n_unidades"].items()}
    celdas_por_clase = {k: int(v) for k, v in sim["conteo"].items()}
    return {
        "resolucion_nominal_filas": rn["n_filas"],
        "escala_estadistica_registros": ee["n_universo"],
        "widom_unidades": sum(v1["n_unidades"].values()),
        "widom_rutas": v1["n_rutas"]["total"],
        "compatibilidad_simultanea_celdas": len(sim["celdas"]),
        # auditoría de clases C/R/X por población
        "widom_rutas_por_clase": n_rutas,
        "widom_unidades_por_clase": n_unidades,
        "compatibilidad_simultanea_celdas_por_clase": celdas_por_clase,
        # claves de inclusión/exclusión de cada denominador
        "claves_inclusion": {
            "resolucion_nominal_filas":
                "12 filas del recuento primario con sigma_beta y sigma_gamma "
                "documentados (c2_primary_audit_recount_v0.2.csv).",
            "escala_estadistica_registros":
                "13 registros del universo de documentación de escala "
                "estadística (articulo + escala documentada).",
            "widom_unidades":
                "12 unidades consolidadas bajo precisión primaria/convención "
                "principal, excluidas las variantes documentales y las rutas "
                "no incorporadas al resultado vigente.",
            "widom_rutas":
                "25 rutas método por estudio incorporadas al agregado canónico "
                "(excluidas rama_documental=variante_documental).",
            "compatibilidad_simultanea_celdas":
                "12 celdas compuesto×orientación×método de la tabla simultánea "
                "EuIn₂X₂ (v2_simultaneo), clasificadas por cota exacta.",
        },
    }


def documental_completa() -> Dict[str, Any]:
    return {
        "intervalo_t": intervalo_t(),
        "vias_delta": vias_delta(),
        "poblaciones": poblaciones(),
    }


def sensibilidad_widom() -> List[Dict[str, Any]]:
    """Reclasifica cada estudio con las rutas retenidas y precisión primaria."""
    def indice(filas, metodo, campo):
        datos = {}
        for fila in filas:
            clave = fila["unidad"], fila[metodo]
            if not all(clave) or clave in datos:
                raise ValueError(f"Clave vacía o duplicada en {campo}: {clave}")
            datos[clave] = fila[campo]
        return datos

    vias = indice(vias_delta()["rutas"], "metodo", "categoria")
    salida = []

    for conv in ("principal", "independiente"):
        base = W.v1_clasificar("primaria", conv)
        clases = indice(base["rutas"], "ruta", "clase")

        diferencia = vias.keys() ^ clases.keys()
        if diferencia:
            raise ValueError(f"Rutas sin correspondencia: {sorted(diferencia)}")
        if set(clases.values()) - {"C", "R", "X"}:
            raise ValueError("Clase de Widom desconocida")

        for conjunto in ("censo", "widom_explicito"):
            grupos = {}
            rutas = []

            for (unidad, metodo), clase in clases.items():
                if conjunto == "widom_explicito" and vias[unidad, metodo] != "widom":
                    continue
                grupos.setdefault(unidad, {})[metodo] = clase
                rutas.append(clase)

            # Consolidar solamente después de seleccionar las rutas.
            estudios = {u: W.consolidar(g) for u, g in grupos.items()}
            fila = dict(
                procedencia="primaria",
                convencion=conv,
                conjunto=conjunto,
                estado_CrVI6=estudios["A019"],
            )

            for nivel, valores in (("rutas", rutas),
                                   ("estudios", list(estudios.values()))):
                fila[f"n_{nivel}"] = len(valores)
                for c in ("C", "R", "X"):
                    fila[f"{nivel}_{c}"] = valores.count(c)

            salida.append(fila)

    return salida
