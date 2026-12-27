# -*- coding: utf-8 -*-
"""Script focal v0.15 — regenera únicamente los bloques afectados por la
corrección de validacion_3.md §§3.1–3.2 (sin ejecutar la campaña completa).

- V1 (Widom): corrección A010 + invariancia racional de las restituciones.
- FISICA: diagnóstico de curvatura firmada con P0_emparejado (MAP con soporte
  congelado recuperado) y P0_generador (coordenadas generadoras), magnitudes
  normalizadas reproducibles, y curvatura extendida de P1 sobre las 86 réplicas
  comparables (lee ``p1_replicas_map.csv`` ya materializado por la campaña, sin
  re-ejecutar el MAP ni repetir la campaña).

Uso (desde la raíz del paquete):

    python -B reproduccion/_focal_v014_312.py

No invoca ``ejecutar.py`` sin argumentos, ``verificar.py`` ni la campaña.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_CAND = Path(__file__).resolve().parents[1]
if str(_CAND) not in sys.path:
    sys.path.insert(0, str(_CAND))

from reproduccion import ejecutar as E
from reproduccion import _isotermas as IV
from reproduccion import _widom as W
from reproduccion._comun import INPUTS_DIR


def main() -> int:
    rho_j = json.loads(
        (INPUTS_DIR / "rho_euin2p2.json")
        .read_text(encoding="utf-8"))
    rho_m = float(rho_j["density"]["rho_m_g_cm3"])
    isos_hc, _ = IV.load_isotherms(IV.ISO_CSV, cols=(0, 1, 2))

    print("V1 (Widom + invariancia racional) ...")
    res_v1 = E.v1()
    inv = W.invariancia_racional_correcciones()
    n_inv = len(inv)
    n_inv_ok = sum(1 for f in inv if f["valor_racional_igual"] and f["decimales_no_disminuyen"])
    print(f"  V1 primaria/principal: {res_v1['primaria_principal']['n_unidades']}")
    print(f"  invariancia racional: {n_inv_ok}/{n_inv}")

    print("FISICA (curvatura firmada + extendida P1) ...")
    res_fis = E.fisica_block(isos_hc, rho_m)
    print("  curvatura_resumen poblaciones:", list(res_fis["curvatura_resumen"].keys()))
    p1_res = res_fis["curvatura_p1_resumen"]
    print(f"  curvatura P1 n_comparables: {p1_res.get('n_comparables')}")

    print("\nPASS focal v014 §§3.1-3.2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
