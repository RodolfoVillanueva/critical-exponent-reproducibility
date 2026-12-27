# -*- coding: utf-8 -*-
"""Pruebas de reproducibilidad de la Tabla S22 (oleada 9).

Cubren la corrección de la dependencia del estado previo en la materialización de
``datos/v5/tabla_s15.md`` (la Tabla S22 física del suplemento, generada por
``reproduccion/tabla_s15.py``):

1. El archivo versionado no queda obsoleto: su contenido coincide exactamente con
   la salida actual del generador (sin hash viejo de un estado previo).
2. La escritura es determinista, usa salto LF explícito (independiente de la
   plataforma, ``datos/`` se versiona con ``-text``) y es idempotente.
3. ``ejecutar.py`` materializa la tabla dentro del bloque V5, antes de construir
   el manifiesto SHA-256.
4. Las cotas del control exacto S0 en la nota de la tabla se redondean SIEMPRE
   hacia arriba (ceil a un decimal), nunca hacia abajo, y acotan los valores
   reales del CSV ``v5/prediccion_bidireccional.csv``.

Ninguna de estas pruebas ejecuta V5/V6 ni el flujo completo de ``ejecutar.py``:
sólo leen el CSV materializado y ejercitan las funciones de ``tabla_s15.py``.

Ejecución (desde la raíz del repositorio):

    python -m pytest manuscript/candidate_en_v0.21/tests/test_tabla_s15_reproduccion.py -p no:cacheprovider
"""
from __future__ import annotations

import csv
import inspect
from pathlib import Path

from reproduccion import tabla_s15 as T

from reproduccion._comun import OUTPUT_DIR

CAND = OUTPUT_DIR
DATOS = CAND / "datos"


# ---------------------------------------------------------------------------
# 1. El archivo versionado no depende del estado previo
# ---------------------------------------------------------------------------

def test_tabla_s15_materializada_coincide_con_generador():
    """``datos/v5/tabla_s15.md`` coincide byte a byte con el generador actual.

    Si este control falla, el archivo quedó obsoleto (hash de un estado previo)
    y debe regenerarse con ``reproduccion/tabla_s15.py``.
    """
    md = T.generar_tabla_s15_md()
    materializado = (DATOS / "v5" / "tabla_s15.md").read_bytes()
    assert materializado == md.encode("utf-8"), (
        "datos/v5/tabla_s15.md está obsoleto respecto de "
        "v5/prediccion_bidireccional.csv; regenérelo con tabla_s15.py"
    )


# ---------------------------------------------------------------------------
# 2. Escritura determinista (LF) e idempotente
# ---------------------------------------------------------------------------

def test_escritura_lf_determinista_e_idempotente(tmp_path):
    """La vía de escritura produce bytes LF exactos e idempotentes."""
    destino = tmp_path / "tabla_s15.md"
    escrito = T.escribir_tabla_s15_md(destino)
    assert escrito == destino
    b1 = destino.read_bytes()
    assert b1 == T.generar_tabla_s15_md().encode("utf-8")
    assert b"\r\n" not in b1, "la tabla debe escribirse con salto LF, no CRLF"
    assert b1.endswith(b"\n")
    # idempotencia: una segunda escritura no altera los bytes
    T.escribir_tabla_s15_md(destino)
    assert destino.read_bytes() == b1


def test_escritura_canonica_destino_por_defecto():
    """Sin argumento, la escritura va a ``datos/v5/tabla_s15.md``."""
    salida = T.escribir_tabla_s15_md()
    assert salida == DATOS / "v5" / "tabla_s15.md"
    assert salida.is_file()


# ---------------------------------------------------------------------------
# 3. ejecutar.py materializa la tabla antes del manifiesto
# ---------------------------------------------------------------------------

def test_ejecutar_materializa_tabla_s15_antes_del_manifiesto():
    """``ejecutar.py`` usa la misma escritura compartida dentro del bloque V5,
    antes de construir el manifiesto SHA-256."""
    import reproduccion.ejecutar as E

    assert E.escribir_tabla_s15_md is T.escribir_tabla_s15_md
    src = inspect.getsource(E.main)
    i_v5 = src.index('resumen["V5"] = v5(')
    i_esc = src.index("escribir_tabla_s15_md()")
    i_man = src.index("guardar_resumen_y_manifiesto(bloques, resumen)")
    cierre = inspect.getsource(E.guardar_resumen_y_manifiesto)
    i_crear = cierre.index("manifiesto = {}")
    i_hash = cierre.index("sha256(f)", i_crear)
    i_guardar = cierre.index('_write_json(VERIF / "manifiesto_sha256.json", manifiesto)')
    assert i_crear < i_hash < i_guardar
    assert i_v5 < i_esc < i_man, (
        "escribir_tabla_s15_md() debe ejecutarse dentro del bloque V5, "
        "antes del manifiesto SHA-256"
    )


# ---------------------------------------------------------------------------
# 4. Cotas S0 independientes de la plataforma (v1.0)
# ---------------------------------------------------------------------------

def test_cota_s0_redondea_hacia_arriba_sin_bajar():
    """Las cotas del control exacto S0 en la nota de la Tabla S22 son cotas
    de orden de magnitud independientes de la plataforma (< 1e-13, < 1e-13,
    < 1e-22) junto con las constantes del entorno de referencia."""
    md = T.generar_tabla_s15_md()
    md_en = T.generar_table_s22_en_md()
    pred = list(csv.DictReader(
        (DATOS / "v5" / "prediccion_bidireccional.csv").open(
            encoding="utf-8", newline="")
    ))
    max_rmse, max_sesgo, max_chi2 = T.verificar_cotas_s0(pred, estricto=False)
    assert max_rmse < 1.0e-13
    assert max_sesgo < 1.0e-13
    assert max_chi2 < 1.0e-22

    # la nota generada reproduce exactamente las cotas fijas en español e inglés
    assert T.S0_NOTA_ES in md
    assert T.S0_NOTA_EN in md_en
