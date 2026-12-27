# -*- coding: utf-8 -*-
"""Prueba del comando canónico de reproducción (oleada 3).

Verifica que ``ejecutar.py`` materializa, **por defecto**, TODOS los bloques
(V1–V6, MAP y los cálculos nuevos v0.13: influencia, geometría y campo interno),
sin depender de resultados previos, y que el selector rechaza bloques
desconocidos. No ejecuta ningún cálculo costoso: sólo comprueba la configuración
del punto de entrada.

Ejecución (desde la raíz del repositorio):

    python -m pytest manuscript/candidate_en_v0.21/tests/test_reproduccion_ejecutar.py -p no:cacheprovider
"""
from __future__ import annotations

import inspect

import pytest

from reproduccion import ejecutar as E

# Orden canónico del comando único (documentado en README.md).
# v0.15 añade COMPARACION_TC, FISICA, DOCUMENTAL (oleada 1) y CAMPANA (oleada 2C,
# campaña emparejada integral). CAMPANA precede a FISICA porque el diagnóstico de
# curvatura de P1 (FISICA) lee el CSV materializado por la campaña. CAMPANA_ACOTADA
# es un bloque acotado de verificación focal, seleccionable pero fuera del default
# integral.
BLOQUES_ESPERADOS = ["V1", "V2", "V3", "V4", "MAP", "V5", "V6",
                     "INFLUENCIA", "GEOMETRIA", "MONOTONIA",
                     "COMPARACION_TC", "CAMPANA", "FISICA", "DOCUMENTAL",
                     "DIAGNOSTICO_TERMICO", "P1_REAGREGACION", "APLICADO"]


def test_default_incluye_todos_los_bloques():
    bloques = E.BLOQUES_POR_DEFECTO.split(",")
    assert bloques == BLOQUES_ESPERADOS, (
        f"default {bloques} != {BLOQUES_ESPERADOS}"
    )


def test_campana_precede_a_fisica():
    """CAMPANA precede a FISICA: la curvatura de P1 (FISICA) consume el CSV de la
    campaña, de modo que el flujo integral limpio no depende de archivos heredados."""
    bloques = E.BLOQUES_POR_DEFECTO.split(",")
    assert bloques.index("CAMPANA") < bloques.index("FISICA")


def test_main_ejecuta_campana_antes_que_fisica():
    """El orden real de ejecución en ``main()`` (cadena de ``if``) también coloca
    CAMPANA antes que FISICA, no sólo la constante del default."""
    src = inspect.getsource(E.main)
    i_campana = src.index('if "CAMPANA" in bloques:')
    i_fisica = src.index('if "FISICA" in bloques:')
    assert i_campana < i_fisica


def test_bloques_conocidos():
    """BLOQUES_CONOCIDOS = default integral + el bloque acotado de desarrollo."""
    assert E.BLOQUES_CONOCIDOS == set(BLOQUES_ESPERADOS) | {"CAMPANA_ACOTADA"}


def test_campana_acotada_seleccionable_no_default():
    """CAMPANA_ACOTADA es un bloque conocido pero no forma parte del default."""
    assert "CAMPANA_ACOTADA" in E.BLOQUES_CONOCIDOS
    assert "CAMPANA_ACOTADA" not in E.BLOQUES_POR_DEFECTO.split(",")
    assert E._bloques_desde_argv(["--bloques", "CAMPANA_ACOTADA"]) == ["CAMPANA_ACOTADA"]


def test_parser_default_usa_constante():
    """El default del argumento --bloques es exactamente la constante canónica."""
    parser = E.construir_parser()
    assert parser.get_default("bloques") == E.BLOQUES_POR_DEFECTO
    # los bloques nuevos v0.13/v0.15 no quedan omitidos por el default
    for b in ("INFLUENCIA", "GEOMETRIA", "MONOTONIA",
              "COMPARACION_TC", "FISICA", "DOCUMENTAL", "CAMPANA",
              "DIAGNOSTICO_TERMICO", "P1_REAGREGACION", "APLICADO"):
        assert b in parser.get_default("bloques").split(",")


def test_default_equivalente_al_comando_explicito():
    """Sin argumentos, el selector devuelve la lista completa de bloques."""
    assert E._bloques_desde_argv([]) == BLOQUES_ESPERADOS


def test_selector_rechaza_bloque_desconocido():
    with pytest.raises(SystemExit):
        E._bloques_desde_argv(["--bloques", "V1,INVENTADO"])


def test_selector_subconjunto_valido():
    assert E._bloques_desde_argv(
        ["--bloques", "INFLUENCIA,GEOMETRIA,MONOTONIA"]
    ) == ["INFLUENCIA", "GEOMETRIA", "MONOTONIA"]


# BEGIN V019 ORDEN APLICADO
def test_aplicado_posterior_a_v5_en_selector_y_ejecucion():
    bloques = E._bloques_desde_argv([])
    assert len(bloques) == len(set(bloques)) == 17
    assert bloques.index("V5") < bloques.index("APLICADO")
    assert bloques.index("V6") < bloques.index("DIAGNOSTICO_TERMICO")
    assert E._bloques_desde_argv(["--bloques", "APLICADO"]) == ["APLICADO"]
    src = inspect.getsource(E.main)
    assert src.index('if "V5" in bloques:') < src.index('if "APLICADO" in bloques:')
    assert src.index('if "V6" in bloques:') < src.index(
        'if "DIAGNOSTICO_TERMICO" in bloques:'
    )
    assert src.index('if "APLICADO" in bloques:') < src.index(
        "guardar_resumen_y_manifiesto("
    )
    assert "aplicado_block(" in src
# END V019 ORDEN APLICADO
