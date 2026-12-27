# -*- coding: utf-8 -*-
"""Entry point for supplemental figures (English candidate v0.21).

Generates five supplemental figures (vector PDF + high-resolution PNG) from
verified CSV artifacts in ``datos/``. Does not recompute any heavy calculation.

Usage (from the package root):

    python -B reproduccion/figuras_suplementarias.py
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

from reproduccion._figuras_suplementarias import generar_todo_sup


def main() -> int:
    salidas = generar_todo_sup()
    print(f"Generated supplemental figures ({len(salidas)} files):")
    for rel in sorted(salidas):
        print(f"  {rel}  sha256={salidas[rel][:16]}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
