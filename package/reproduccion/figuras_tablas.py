# -*- coding: utf-8 -*-
"""Entry point for main figures and tables (English candidate v0.21).

Generates six main figures (vector PDF + high-resolution PNG) and main/auxiliary
tables (auditable CSV + LaTeX + Markdown) from verified CSV artifacts in
``datos/``. Does not recompute any heavy calculation.

Usage (from the package root):

    python -B reproduccion/figuras_tablas.py
    python -B reproduccion/figuras_tablas.py --solo-figuras
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_CAND = Path(__file__).resolve().parents[1]
if str(_CAND) not in sys.path:
    sys.path.insert(0, str(_CAND))

if __name__ == "__main__":
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--inputs-dir", default=None)
    _pre.add_argument("--output-dir", default=None)
    _pre_args, _ = _pre.parse_known_args()
    if _pre_args.inputs_dir:
        os.environ["CEI_INPUTS_DIR"] = str(Path(_pre_args.inputs_dir).resolve())
    if _pre_args.output_dir:
        os.environ["CEI_OUTPUT_DIR"] = str(Path(_pre_args.output_dir).resolve())

from reproduccion._figuras import generar_figuras, generar_todo


def main() -> int:
    solo_figuras = "--solo-figuras" in sys.argv
    if solo_figuras:
        salidas = generar_figuras()
        print(f"Generated figures only ({len(salidas)} files):")
    else:
        salidas = generar_todo()
        print(f"Generated figures and tables ({len(salidas)} files):")
    for rel in sorted(salidas):
        print(f"  {rel}  sha256={salidas[rel][:16]}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
