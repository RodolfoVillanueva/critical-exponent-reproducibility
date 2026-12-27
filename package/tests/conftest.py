# -*- coding: utf-8 -*-
"""Pytest configuration for the standalone reproducibility package.

Configures ``sys.path``, ``CEI_INPUTS_DIR``, and ``CEI_OUTPUT_DIR``, registers
the ``full`` marker for tests requiring a completed 17-block output directory
(and generated figures/tables), and skips ``full`` tests with a clear message
if ``CEI_OUTPUT_DIR/datos/resumen_ejecucion.json`` is not present.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

os.environ.setdefault("CEI_INPUTS_DIR", str((PKG_ROOT / "inputs").resolve()))
os.environ.setdefault("CEI_OUTPUT_DIR", str((PKG_ROOT / "output").resolve()))

# Test modules requiring materialized 17-block datos/ (and/or figuras/, tablas/).
FULL_TEST_FILES = frozenset(
    {
        "test_aplicado_v020.py",
        "test_contraste.py",
        "test_fig4_artists_c280.py",
        "test_figuras_tablas.py",
        "test_figuras_v013.py",
        "test_figuras_v014.py",
        "test_pr270_v012.py",
        "test_procedencia.py",
        "test_reajuste.py",
        "test_reparacion_v012.py",
        "test_reproduccion_v015.py",
        "test_tabla_s15_reproduccion.py",
        "test_v013_influencia.py",
        "test_v013_validacion3.py",
        "test_v014_curvatura_identidad.py",
        "test_v014_curvatura_p1_replicas.py",
        "test_v014_p1_reconstruccion.py",
        "test_v014_pareados_campana.py",
        "test_v015_oleada1.py",
    }
)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--output-dir",
        action="store",
        default=None,
        help="Override CEI_OUTPUT_DIR for tests reading materialized outputs.",
    )


def pytest_configure(config: pytest.Config) -> None:
    opt_out = config.getoption("--output-dir")
    if opt_out:
        os.environ["CEI_OUTPUT_DIR"] = str(Path(opt_out).resolve())
    config.addinivalue_line(
        "markers",
        "full: tests requiring a completed 17-block output directory (datos/, figuras/, tablas/).",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    out_dir = Path(os.environ.get("CEI_OUTPUT_DIR", str(PKG_ROOT / "output"))).resolve()
    has_full_datos = (out_dir / "datos" / "resumen_ejecucion.json").is_file()
    skip_full = pytest.mark.skip(
        reason=(
            f"Requires full 17-block outputs in CEI_OUTPUT_DIR={out_dir} "
            "(run 'python tools/reproduce.py --full' first)."
        )
    )
    for item in items:
        if Path(str(item.fspath)).name in FULL_TEST_FILES:
            item.add_marker(pytest.mark.full)
            if not has_full_datos:
                item.add_marker(skip_full)
