# -*- coding: utf-8 -*-
"""v0.20 — Reagregación de P1 desde ``datos/pareados/contrastes.csv`` (Mejora 6, §6).

Reagrega el escenario ``P1`` distinguiendo explícitamente

    D_gamma_map   = γ̂_{30-40}^{MAP} − γ̂_{20-40}^{MAP}        (comparación con el
                                                              experimento)
    contraste_D_gamma = D_gamma_map − D_gamma_global          (comparación de
                                                              estimadores)

y verifica las identidades de población (128 tentativas, 127 convergentes, 1
fallida, 87 con soporte exacto, 86 convergentes con soporte exacto, 41
convergentes con pérdida de soporte, 121 admisibles en ambas ventanas y 84
admisibles conservando además el soporte exacto) y sus medias, desviaciones
muestrales (ddof=1) y máximos.

Ninguna cifra se escribe a mano: todo procede del CSV ``contrastes.csv``.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ._comun import OUTPUT_DIR

CAND = OUTPUT_DIR
DATOS = CAND / "datos"
PAREADOS = DATOS / "pareados"


def _f(x: Optional[str]) -> Optional[float]:
    if x in (None, ""):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _b(x: Optional[str]) -> bool:
    return x in ("True", "true", "1", 1, True)


def _desc(vals: List[Optional[float]]) -> Dict[str, Any]:
    xs = np.array([v for v in vals if v is not None], dtype=np.float64)
    if xs.size == 0:
        return {"n": 0, "media": None, "desv": None, "min": None, "max": None}
    desv = float(np.std(xs, ddof=1)) if xs.size > 1 else 0.0
    return {"n": int(xs.size), "media": float(np.mean(xs)),
            "desv": desv, "min": float(np.min(xs)), "max": float(np.max(xs))}


def _leer_contrastes_p1() -> List[Dict[str, str]]:
    with (PAREADOS / "contrastes.csv").open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("escenario") == "P1"]


def reagregar_p1(escribir: bool = True) -> Dict[str, Any]:
    """Reagrega P1 desde ``contrastes.csv`` y devuelve el resultado estructurado.

    Si ``escribir`` materializa ``datos/pareados/p1_reagregado.json`` y
    ``p1_reagregado.csv``.
    """
    rows = _leer_contrastes_p1()
    n_total = len(rows)

    def _sub(pred):
        return [r for r in rows if pred(r)]

    convergentes = _sub(lambda r: _b(r.get("convergente")))
    fallidas = _sub(lambda r: not _b(r.get("convergente")))
    soporte_exacto = _sub(lambda r: _b(r.get("soporte_exacto_ambos")))
    disponible = _sub(lambda r: _b(r.get("disponible")))
    perdida = _sub(lambda r: _b(r.get("perdida_soporte")))
    admisible_historica = _sub(lambda r: _b(r.get("disponible_admisible_historica")))
    admisible_soporte = _sub(lambda r: _b(r.get("disponible_admisible")))

    poblaciones: Dict[str, Dict[str, Any]] = {}
    for nombre, sub in (
        ("convergentes", convergentes),
        ("convergentes_soporte_exacto", disponible),
        ("convergentes_perdida_soporte", perdida),
        ("admisibles_soporte_exacto", admisible_soporte),
    ):
        poblaciones[nombre] = {
            "n": len(sub),
            "D_gamma_map": _desc([_f(r.get("D_gamma_map")) for r in sub]),
            "contraste_D_gamma": _desc([_f(r.get("contraste_D_gamma")) for r in sub]),
        }

    identidades = {
        "n_tentativas": n_total,
        "n_convergentes": len(convergentes),
        "n_fallidas": len(fallidas),
        "n_soporte_exacto": len(soporte_exacto),
        "n_convergentes_soporte_exacto": len(disponible),
        "n_convergentes_perdida_soporte": len(perdida),
        "n_admisibles_ambas_ventanas": len(admisible_historica),
        "n_admisibles_soporte_exacto": len(admisible_soporte),
        # identidades de partición: 127 = 86 + 41; 128 = 127 + 1
        "convergentes_es_principal_mas_perdida": bool(len(convergentes) == len(disponible) + len(perdida)),
        "tentativas_es_convergentes_mas_fallidas": bool(n_total == len(convergentes) + len(fallidas)),
        # 87 conservan soporte exacto (86 convergentes + 1 no convergente)
        "soporte_exacto_incluye_convergentes": bool(set(int(r["r"]) for r in disponible) <= set(int(r["r"]) for r in soporte_exacto)),
    }

    # máximos de interés (frente al +0.0886 experimental)
    max_convergentes = poblaciones["convergentes"]["D_gamma_map"]["max"]
    max_principal = poblaciones["convergentes_soporte_exacto"]["D_gamma_map"]["max"]
    min_principal = poblaciones["convergentes_soporte_exacto"]["D_gamma_map"]["min"]

    resumen = {
        "fuente": "datos/pareados/contrastes.csv (escenario == P1)",
        "definiciones": {
            "D_gamma_map": "gamma30_MAP - gamma20_MAP (comparacion con el experimento)",
            "contraste_D_gamma": "D_gamma_map - D_gamma_global (comparacion de estimadores)",
        },
        "identidades": identidades,
        "poblaciones": poblaciones,
        "maximos": {
            "D_gamma_map_max_convergentes_127": max_convergentes,
            "D_gamma_map_max_principal_86": max_principal,
            "D_gamma_map_min_principal_86": min_principal,
        },
    }

    if escribir:
        _escribir_json(resumen)
        _escribir_csv(poblaciones)
    return resumen


def _escribir_json(resumen: Dict[str, Any]) -> None:
    PAREADOS.mkdir(parents=True, exist_ok=True)

    def clean(o: Any) -> Any:
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            v = float(o)
            return v if math.isfinite(v) else None
        if isinstance(o, (np.integer, int)):
            return int(o)
        return o

    with (PAREADOS / "p1_reagregado.json").open("w", encoding="utf-8") as f:
        json.dump(clean(resumen), f, ensure_ascii=False, indent=2)


def _escribir_csv(poblaciones: Dict[str, Dict[str, Any]]) -> None:
    columnas = ["poblacion", "n", "D_gamma_map_media", "D_gamma_map_desv",
                "D_gamma_map_min", "D_gamma_map_max",
                "contraste_D_gamma_media", "contraste_D_gamma_desv",
                "contraste_D_gamma_min", "contraste_D_gamma_max"]
    with (PAREADOS / "p1_reagregado.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columnas)
        w.writeheader()
        for nombre, p in poblaciones.items():
            dm = p["D_gamma_map"]
            cg = p["contraste_D_gamma"]
            w.writerow({
                "poblacion": nombre, "n": p["n"],
                "D_gamma_map_media": dm["media"], "D_gamma_map_desv": dm["desv"],
                "D_gamma_map_min": dm["min"], "D_gamma_map_max": dm["max"],
                "contraste_D_gamma_media": cg["media"], "contraste_D_gamma_desv": cg["desv"],
                "contraste_D_gamma_min": cg["min"], "contraste_D_gamma_max": cg["max"],
            })


def main() -> int:
    res = reagregar_p1(escribir=True)
    idn = res["identidades"]
    print("P1_REAGREGACION:", idn)
    for nombre, p in res["poblaciones"].items():
        dm = p["D_gamma_map"]
        print(f"  {nombre} n={p['n']}: D_gamma_map media={dm['media']:.6g} "
              f"desv={dm['desv']:.6g} max={dm['max']:.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
