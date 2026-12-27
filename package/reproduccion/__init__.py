# -*- coding: utf-8 -*-
"""Paquete de reproducción de v0.20.

Identidad productora: `productor` (T-20261218-v20p).

Este paquete reimplementa, de forma autónoma y determinista, los algoritmos
congelados del proyecto a partir de los insumos versionados en ``inputs/``.
No importa módulos que creen
directorios en su inicialización; extrae las funciones puras necesarias.
"""
from __future__ import annotations
