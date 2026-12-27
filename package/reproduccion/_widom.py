# -*- coding: utf-8 -*-
"""V1 y V2 — propagación de Widom exacta (aritmética racional).

V1: censo de 12 unidades consolidadas (25 rutas canónicas), con doble
procedencia (decimales históricos del CSV v0.11 vs. precisión primaria
recuperada de los PDF) y doble convención de semianchos (principal vs.
independiente). Incluye la exclusión monótona A019 MEC, la resolución nominal
(11/12) y la escala estadística (0/13).

V2: compatibilidad simultánea de Widom en las 12 celdas de EuIn2X2
(Ms/KF/log-log de 4 bloques), con los 7 certificados racionales exactos y las
5 exclusiones racionales.

Toda decisión se toma con ``fractions.Fraction`` desde las cadenas decimales
(sin tolerancia flotante). Ninguna cifra se escribe a mano.
"""
from __future__ import annotations

import csv
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ._comun import INPUTS_DIR, sha256

# ---------------------------------------------------------------------------
# Utilidades exactas
# ---------------------------------------------------------------------------

def frac(s: str) -> Fraction:
    """Fraction exacto desde cadena decimal o 'num/den'."""
    s = str(s).strip()
    if "/" in s:
        num, den = s.split("/", 1)
        return Fraction(int(num), int(den))
    return Fraction(Decimal(s))


def decimals_of(s: str) -> int:
    """Número de decimales de una representación decimal ('0.30' -> 2, '1.0' -> 1)."""
    s = str(s).strip()
    if "." not in s:
        return 0
    return len(s.split(".", 1)[1])


def half_step_frac(dec: int) -> Fraction:
    """h(p) = 1/(2*10^p)."""
    return Fraction(1, 2 * 10 ** dec)


def mantisa_parentetica(s: str) -> Tuple[str, int]:
    """Separa la mantisa de una notación impresa ``a(b)`` y su número de decimales.

    ``"4.24(2)"`` -> ``("4.24", 2)``. La barra parentética es ``b·10^(-n)`` con
    ``n = decimales de la mantisa a`` (convención Mondal/Algaidi, §4.2).
    """
    s = str(s).strip()
    base = s.split("(", 1)[0]
    return base, decimals_of(base)


def parse_parentetica(s: str) -> Tuple[Fraction, Optional[Fraction]]:
    """Reconstruye notación parentética ``a(b)`` (una o varias cifras en b).

    Devuelve ``(centro, barra)`` con ``barra = b·10^(-decimals(a))``; si no hay
    paréntesis devuelve ``(centro, None)``. Ejemplos: ``"0.376(19)"`` ->
    ``(Fraction(47,125), Fraction(19,1000))``; ``"4.36(1)"`` ->
    ``(Fraction(109,25), Fraction(1,100))``.
    """
    s = str(s).strip()
    if "(" not in s:
        return frac(s), None
    base, parent = s.split("(", 1)
    parent = parent.rstrip(")").strip()
    centro = frac(base)
    n = decimals_of(base)
    barra = Fraction(int(parent)) * Fraction(1, 10 ** n)
    return centro, barra


# ---------------------------------------------------------------------------
# Propagación de Widom (común V1-V2)
# ---------------------------------------------------------------------------

def coef_AB(beta: Fraction, sigma_beta: Fraction, gamma: Fraction, sigma_gamma: Fraction
            ) -> Tuple[Fraction, Fraction]:
    """A = sigma_gamma/beta; B = gamma*sigma_beta/beta^2."""
    a = sigma_gamma / beta
    b = gamma * sigma_beta / (beta * beta)
    return a, b


def intervalo_central(A: Fraction, B: Fraction) -> Tuple[Fraction, Fraction]:
    """[|A-B|, A+B] cerrado."""
    return abs(A - B), A + B


def banda_impresa(sigma_str: str, h_s: Fraction) -> Tuple[Fraction, Fraction]:
    """Banda [s - h_s, s + h_s] de la barra impresa, truncada en cero por abajo."""
    s = frac(sigma_str)
    lo = s - h_s
    lo = lo if lo > 0 else Fraction(0)
    return lo, s + h_s


def banda_centro(centro: Fraction, h: Fraction) -> Tuple[Fraction, Fraction]:
    return centro - h, centro + h


# ---------------------------------------------------------------------------
# Minimización exacta de |A-B| sobre la caja (dependencia compartida en b)
# ---------------------------------------------------------------------------

def min_abs_AB_exact(
    b_min: Fraction, b_max: Fraction,
    g_min: Fraction, g_max: Fraction,
    u_min: Fraction, u_max: Fraction,
    v_min: Fraction, v_max: Fraction,
) -> Fraction:
    """Mínimo exacto de |A-B| sobre la caja b∈[b_min,b_max], g∈[g_min,g_max],
    u∈[u_min,u_max], v∈[v_min,v_max], con A=v/b y B=g*u/b^2.

    Se resuelve analíticamente: A crece con v y decrece con b; B crece con g, u
    y decrece con b. El mínimo de |A-B| es el mínimo sobre b de max(0, f1(b),
    f2(b)) con f1=v_min/b - g_max*u_max/b^2 y f2=g_min*u_min/b^2 - v_max/b.
    """
    # ¿Puede anularse |A-B|? A_min(b)=v_min/b, B_max(b)=g_max*u_max/b^2, etc.
    # |A-B|=0 alcanzable sii existe b con A_min(b)<=B_max(b) y B_min(b)<=A_max(b):
    #   v_min*b <= g_max*u_max  y  g_min*u_min <= v_max*b.
    def crosses() -> bool:
        # b <= g_max*u_max/v_min  (desde v_min*b <= g_max*u_max)
        b_hi = g_max * u_max / v_min if v_min > 0 else None
        # b >= g_min*u_min/v_max  (desde g_min*u_min <= v_max*b)
        b_lo = g_min * u_min / v_max if v_max > 0 else None
        lo = b_min if b_lo is None else max(b_min, b_lo)
        hi = b_max if b_hi is None else min(b_max, b_hi)
        return lo <= hi

    if crosses():
        return Fraction(0)

    # Sin cruce: A>B en toda la caja o B>A en toda la caja.
    # A>B siempre sii A_min(b) > B_max(b) para todo b, i.e. v_min*b_min > g_max*u_max.
    def f1(b: Fraction) -> Fraction:
        return v_min / b - g_max * u_max / (b * b)

    def f2(b: Fraction) -> Fraction:
        return g_min * u_min / (b * b) - v_max / b

    def min_1d(f, b0: Fraction, b1: Fraction, crit: Fraction) -> Fraction:
        vals = [f(b0), f(b1)]
        if b0 <= crit <= b1:
            vals.append(f(crit))
        return min(vals)

    a_dominates = (v_min * b_min) > (g_max * u_max)
    if a_dominates:
        # min |A-B| = min f1(b); f1'(b)=0 -> b = 2*g_max*u_max/v_min
        crit = 2 * g_max * u_max / v_min
        return min_1d(f1, b_min, b_max, crit)
    else:
        # min |A-B| = min f2(b); f2'(b)=0 -> b = 2*g_min*u_min/v_max
        crit = 2 * g_min * u_min / v_max
        return min_1d(f2, b_min, b_max, crit)


def max_AB_exact(
    b_min: Fraction,
    g_max: Fraction, u_max: Fraction, v_max: Fraction,
) -> Fraction:
    """Máximo de A+B sobre la caja: v_max/b_min + g_max*u_max/b_min^2."""
    return v_max / b_min + g_max * u_max / (b_min * b_min)


# ---------------------------------------------------------------------------
# Entrada de una ruta (V1) o celda (V2)
# ---------------------------------------------------------------------------

class Ruta:
    """Una ruta/celda con sus seis magnitudes impresas y sus precisiones."""

    def __init__(self, uid: str, metodo: str, beta: str, sbeta: str,
                 gamma: str, sgamma: str, delta: str, sdelta: str,
                 extra: Optional[Dict[str, Any]] = None):
        self.uid = uid
        self.metodo = metodo
        self.beta = beta
        self.sbeta = sbeta
        self.gamma = gamma
        self.sgamma = sgamma
        self.delta = delta
        self.sdelta = sdelta
        self.extra = extra or {}

    # precisiones (decimales) de cada campo
    def dec(self, field: str) -> int:
        return decimals_of(getattr(self, field))

    def half(self, field: str) -> Fraction:
        return half_step_frac(self.dec(field))


# ---------------------------------------------------------------------------
# Clasificación C/R/X sobre la BARRA (propagación de primer orden)
# ---------------------------------------------------------------------------

def clasificar_barra(r: Ruta, convencion: str) -> Tuple[str, Dict[str, Any]]:
    """Clasifica una ruta por la barra propagada frente a la barra impresa.

    convencion: 'principal' (h_u=h_b, h_v=h_g, h_s=h_d) o 'independiente'
    (cada campo usa su propia precisión).
    """
    beta = frac(r.beta)
    sbeta = frac(r.sbeta)
    gamma = frac(r.gamma)
    sgamma = frac(r.sgamma)
    sdelta = frac(r.sdelta)

    h_b = r.half("beta")
    h_g = r.half("gamma")
    h_d = r.half("delta")
    if convencion == "principal":
        h_u = h_b
        h_v = h_g
        h_s = h_d
    elif convencion == "independiente":
        h_u = r.half("sbeta")
        h_v = r.half("sgamma")
        h_s = r.half("sdelta")
    else:
        raise ValueError(convencion)

    A, B = coef_AB(beta, sbeta, gamma, sgamma)
    smin, smax = intervalo_central(A, B)
    s_lo, s_hi = banda_impresa(r.sdelta, h_s)

    info: Dict[str, Any] = {
        "A": A, "B": B, "smin": smin, "smax": smax,
        "s_lo": s_lo, "s_hi": s_hi,
        "h_b": h_b, "h_g": h_g, "h_u": h_u, "h_v": h_v, "h_s": h_s,
    }

    # 1) C: la solución central reproduce la barra impresa.
    if smin <= s_hi and s_lo <= smax:
        return "C", info

    # 2) X: demostración de infactibilidad (separación estricta de la caja).
    b_min = beta - h_b
    b_max = beta + h_b
    g_min = gamma - h_g
    g_max = gamma + h_g
    u_min = max(Fraction(0), sbeta - h_u)
    u_max = sbeta + h_u
    v_min = max(Fraction(0), sgamma - h_v)
    v_max = sgamma + h_v
    m_AB = min_abs_AB_exact(b_min, b_max, g_min, g_max, u_min, u_max, v_min, v_max)
    M_AB = max_AB_exact(b_min, g_max, u_max, v_max)
    info["min_AB"] = m_AB
    info["max_AB"] = M_AB
    if m_AB > s_hi or M_AB < s_lo:
        return "X", info

    # 3) R: la caja solapa la banda pero el centro no.
    return "R", info


# ---------------------------------------------------------------------------
# V1 — censo de 12 unidades
# ---------------------------------------------------------------------------

V1_CSV = INPUTS_DIR / "widom_entradas_12_unidades_consolidadas_v0.2.csv"

# El SHA-256 del CSV de entradas NO se fija aquí como constante: se calcula
# sobre el archivo versionado en el momento de la ejecución y se registra en
# `verificacion/procedencia.json` (véase `ejecutar.py`). Cualquier constante
# manual discrepante del hash real queda prohibida (§23 del prompt maestro).

# Correcciones de precisión primaria (especificación §4.2): (unidad, método) ->
# dict de campos reemplazados por su representación primaria recuperada del PDF.
# La clave de método debe coincidir exactamente con la columna `ruta` del CSV
# consolidado (p. ej. A018 usa «reported-final (=MAP)», no «MAP»).
CORRECCIONES_PRIMARIAS: Dict[Tuple[str, str], Dict[str, str]] = {
    ("A001", "MAP-text"): {"delta": "5.070"},
    ("A001", "KF-text"): {"beta": "0.240", "gamma": "1.000"},
    ("A002", "KF"): {"beta": "0.200", "delta": "7.40"},
    ("A009", "KF"): {"beta": "0.260"},
    # CrI₃ en láminas (Liu et al., Sci. Rep. 9, 13599 (2019), p. 6, Tabla 1):
    # S2, método MAP imprime β = 0.45(2), γ = 0.90(8), δ = 3.00(9). El CSV
    # histórico conserva los centros 0.45 / 0.9 / 3.0; la restitución de
    # precisión primaria debe devolver γ a su campo y δ al suyo (ceros finales),
    # sin desplazar γ a β ni δ a γ (validacion_3.md §3.1).
    ("A010", "MAP"): {"gamma": "0.90", "delta": "3.00"},
    ("A018", "reported-final (=MAP)"): {"beta": "0.170"},
    ("A019", "MEC"): {"beta": "0.30"},
}


def cargar_rutas_v1(csv_path: Path = V1_CSV) -> List[Ruta]:
    """Lee el CSV consolidado y devuelve la lista de rutas canónicas incorporadas."""
    rutas: List[Ruta] = []
    with csv_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            incorporacion = (row.get("incorporacion_al_resultado_vigente") or "").strip()
            if not incorporacion.startswith("si"):
                continue
            rama = (row.get("rama_documental") or "").strip()
            if rama != "canonica":
                continue
            unidad = (row.get("unidad") or "").strip()
            ruta = (row.get("ruta") or "").strip()
            rutas.append(Ruta(
                uid=unidad, metodo=ruta,
                beta=(row.get("beta_centro_decimal") or "").strip(),
                sbeta=(row.get("sigma_beta_decimal") or "").strip(),
                gamma=(row.get("gamma_centro_decimal") or "").strip(),
                sgamma=(row.get("sigma_gamma_decimal") or "").strip(),
                delta=(row.get("delta_widom_centro_decimal") or "").strip(),
                sdelta=(row.get("sigma_delta_widom_decimal") or "").strip(),
            ))
    return rutas


def aplicar_procedencia(r: Ruta, procedencia: str) -> Ruta:
    """Devuelve una copia de la ruta con las precisiones de la procedencia dada.

    procedencia: 'historica' (decimales del CSV) o 'primaria' (correcciones §4.2).
    """
    if procedencia == "historica":
        return Ruta(r.uid, r.metodo, r.beta, r.sbeta, r.gamma, r.sgamma, r.delta, r.sdelta, r.extra)
    if procedencia == "primaria":
        correc = CORRECCIONES_PRIMARIAS.get((r.uid, r.metodo), {})
        return Ruta(
            r.uid, r.metodo,
            correc.get("beta", r.beta),
            correc.get("sbeta", r.sbeta),
            correc.get("gamma", r.gamma),
            correc.get("sgamma", r.sgamma),
            correc.get("delta", r.delta),
            correc.get("sdelta", r.sdelta),
            r.extra,
        )
    raise ValueError(procedencia)


def invariancia_racional_correcciones() -> List[Dict[str, Any]]:
    """Invariancia racional de cada restitución de precisión primaria (V1).

    Para cada ``(unidad, ruta, campo)`` de ``CORRECCIONES_PRIMARIAS`` compara el
    valor histórico (del CSV consolidado) con el primario corregido: deben ser el
    **mismo número racional** (la corrección sólo restituye ceros finales) y el
    número de decimales no debe disminuir. Detecta transposiciones de campo
    (p. ej. γ desplazada a β), que es la clase de error que padecía A010
    (validacion_3.md §3.1).
    """
    campos = ("beta", "gamma", "delta")
    filas: List[Dict[str, Any]] = []
    for r in cargar_rutas_v1():
        correc = CORRECCIONES_PRIMARIAS.get((r.uid, r.metodo), {})
        if not correc:
            continue
        rp = aplicar_procedencia(r, "primaria")
        for campo in campos:
            if campo not in correc:
                continue
            hist = getattr(r, campo)
            prim = getattr(rp, campo)
            filas.append({
                "unidad": r.uid, "ruta": r.metodo, "campo": campo,
                "historico": hist, "primario": prim,
                "valor_racional_igual": bool(frac(prim) == frac(hist)),
                "decimales_no_disminuyen": bool(decimals_of(prim) >= decimals_of(hist)),
                "decimales_historico": decimals_of(hist),
                "decimales_primario": decimals_of(prim),
            })
    return filas


def consolidar(clasificaciones: Dict[str, str]) -> str:
    """Precedencia X > R > C por unidad."""
    if "X" in clasificaciones.values():
        return "X"
    if "R" in clasificaciones.values():
        return "R"
    return "C"


def v1_clasificar(procedencia: str, convencion: str) -> Dict[str, Any]:
    """Clasifica las 25 rutas y consolida las 12 unidades."""
    rutas = cargar_rutas_v1()
    filas: List[Dict[str, Any]] = []
    for r in rutas:
        rp = aplicar_procedencia(r, procedencia)
        clase, info = clasificar_barra(rp, convencion)
        filas.append({
            "unidad": r.uid, "ruta": r.metodo,
            "beta": rp.beta, "sigma_beta": rp.sbeta,
            "gamma": rp.gamma, "sigma_gamma": rp.sgamma,
            "delta": rp.delta, "sigma_delta": rp.sdelta,
            "clase": clase,
        })
    # conteo de rutas
    n_c = sum(1 for f in filas if f["clase"] == "C")
    n_r = sum(1 for f in filas if f["clase"] == "R")
    n_x = sum(1 for f in filas if f["clase"] == "X")
    # consolidación por unidad
    by_unit: Dict[str, Dict[str, str]] = {}
    for f in filas:
        by_unit.setdefault(f["unidad"], {})[f["ruta"]] = f["clase"]
    unidades: List[Dict[str, Any]] = []
    for unidad in sorted(by_unit, key=lambda u: (u.split("-")[0], u)):
        clase = consolidar(by_unit[unidad])
        unidades.append({"unidad": unidad, "clase": clase, "rutas": by_unit[unidad]})
    n_u = {k: sum(1 for u in unidades if u["clase"] == k) for k in ("C", "R", "X")}
    return {
        "procedencia": procedencia, "convencion": convencion,
        "rutas": filas, "n_rutas": {"C": n_c, "R": n_r, "X": n_x, "total": len(filas)},
        "unidades": unidades, "n_unidades": n_u,
    }


# ---------------------------------------------------------------------------
# V1 — variantes documentales (Mondal) y testigos racionales
# ---------------------------------------------------------------------------

def cargar_variantes_v1(csv_path: Path = V1_CSV) -> List[Ruta]:
    """Devuelve las filas con ``rama_documental == "variante_documental"``.

    Son variantes impresas separadas (Mondal A012-013: MAP-c γ Tabla I
    ``1.17(43)`` y KF-c γ texto ``1.20(12)``). No se incorporan al agregado
    canónico: se materializan aparte para trazabilidad (§4.2, §4.5).
    """
    rutas: List[Ruta] = []
    with csv_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("rama_documental") or "").strip() != "variante_documental":
                continue
            rutas.append(Ruta(
                uid=(row.get("unidad") or "").strip(),
                metodo=(row.get("ruta") or "").strip(),
                beta=(row.get("beta_centro_decimal") or "").strip(),
                sbeta=(row.get("sigma_beta_decimal") or "").strip(),
                gamma=(row.get("gamma_centro_decimal") or "").strip(),
                sgamma=(row.get("sigma_gamma_decimal") or "").strip(),
                delta=(row.get("delta_widom_centro_decimal") or "").strip(),
                sdelta=(row.get("sigma_delta_widom_decimal") or "").strip(),
            ))
    return rutas


# Testigos racionales de las dos rutas R bajo precisión primaria (§4.5).
# Cada testigo mantiene (b, g, v) centrales y desplaza únicamente la barra que
# la especificación indica. La verificación es aritmética racional exacta.
TESTIGOS_V1: List[Dict[str, str]] = [
    {"unidad": "A019", "ruta": "iMAP",
     "b": "0.294", "g": "0.947", "u": "0.0075", "v": "0.009"},
    {"unidad": "A012-013", "ruta": "KF-c",
     "b": "0.33", "g": "1.20", "u": "0.005", "v": "0.015"},
]


def verificar_testigos_v1() -> List[Dict[str, Any]]:
    """Verifica los testigos racionales de las rutas R de V1 contra sus bandas.

    Para la clasificación de BARRA (V1), el testigo es admisible si sus
    entradas (b, g, u, v) caen dentro de sus respectivas bandas de redondeo y
    el intervalo alcanzable [|A−B|, A+B] intersecta la banda impresa de
    sigma_delta. Devuelve además la correlación ρ admisible.
    """
    rutas = {f"{r.uid}::{r.metodo}": r for r in cargar_rutas_v1()}
    out: List[Dict[str, Any]] = []
    for t in TESTIGOS_V1:
        clave = f"{t['unidad']}::{t['ruta']}"
        r = rutas[clave]
        rp = aplicar_procedencia(r, "primaria")
        b_w = frac(t["b"])
        g_w = frac(t["g"])
        u_w = frac(t["u"])
        v_w = frac(t["v"])
        beta = frac(rp.beta)
        sbeta = frac(rp.sbeta)
        gamma = frac(rp.gamma)
        sgamma = frac(rp.sgamma)
        sdelta = frac(rp.sdelta)
        h_b = rp.half("beta")
        h_g = rp.half("gamma")
        h_u = rp.half("sbeta")
        h_v = rp.half("sgamma")
        h_s = rp.half("sdelta")
        # pertenencia a bandas
        en_banda_b = (beta - h_b) <= b_w <= (beta + h_b)
        en_banda_g = (gamma - h_g) <= g_w <= (gamma + h_g)
        en_banda_u = max(Fraction(0), sbeta - h_u) <= u_w <= (sbeta + h_u)
        en_banda_v = max(Fraction(0), sgamma - h_v) <= v_w <= (sgamma + h_v)
        A_w = v_w / b_w
        B_w = g_w * u_w / (b_w * b_w)
        smin = abs(A_w - B_w)
        smax = A_w + B_w
        s_lo = max(Fraction(0), sdelta - h_s)
        s_hi = sdelta + h_s
        barra_ok = smin <= s_hi and s_lo <= smax
        # correlación que reproduce un punto de la intersección
        lo_int = max(smin, s_lo)
        hi_int = min(smax, s_hi)
        rho = None
        if A_w * B_w != 0 and barra_ok:
            sigma_target = min(max(sdelta, lo_int), hi_int)
            rho = (A_w * A_w + B_w * B_w - sigma_target * sigma_target) / (2 * A_w * B_w)
        out.append({
            "unidad": t["unidad"], "ruta": t["ruta"],
            "en_banda_b": en_banda_b, "en_banda_g": en_banda_g,
            "en_banda_u": en_banda_u, "en_banda_v": en_banda_v,
            "A_w": A_w, "B_w": B_w, "smin": smin, "smax": smax,
            "s_lo": s_lo, "s_hi": s_hi,
            "barra_ok": barra_ok,
            "rho": rho,
            "rho_admisible": rho is not None and abs(rho) <= 1,
        })
    return out


# ---------------------------------------------------------------------------
# V1 — exclusión monótona A019 MEC (certificación exacta)
# ---------------------------------------------------------------------------

def a019_mec_exclusion() -> Dict[str, Any]:
    """Demuestra la exclusión de A019 MEC bajo precisión primaria.

    b∈[0.295,0.305], g∈[1.165,1.175], u∈[0.005,0.015], v∈[0.065,0.075].
    La barra publicada admite como máximo 0.015. Se muestra
    min|A-B| >= f(0.295) = 0.017810973... > 0.015.
    """
    b_min = frac("0.295")
    b_max = frac("0.305")
    g_min = frac("1.165")
    g_max = frac("1.175")
    u_min = frac("0.005")
    u_max = frac("0.015")
    v_min = frac("0.065")
    v_max = frac("0.075")
    max_bar = frac("0.015")
    m_AB = min_abs_AB_exact(b_min, b_max, g_min, g_max, u_min, u_max, v_min, v_max)
    f_295 = v_min / b_min - g_max * u_max / (b_min * b_min)
    # verificación de monotonía: f'(b) = (2*g_max*u_max - v_min*b)/b^3 > 0 en [b_min,b_max]
    deriv_sign = 2 * g_max * u_max - v_min * b_max  # >0 -> creciente
    return {
        "b_min": b_min, "b_max": b_max,
        "g_min": g_min, "g_max": g_max,
        "u_min": u_min, "u_max": u_max,
        "v_min": v_min, "v_max": v_max,
        "max_barra_admisible": max_bar,
        "min_abs_AB": m_AB,
        "f_0_295": f_295,
        "creciente_en_intervalo": deriv_sign > 0,
        "excluida": m_AB > max_bar,
        "cota_excede": m_AB - max_bar,
    }


# ---------------------------------------------------------------------------
# V1 — resolución nominal (11/12)
# ---------------------------------------------------------------------------

TRIADA = [
    ("Ising_3D", frac("0.326419"), frac("1.237075")),
    ("XY_3D", frac("0.3485"), frac("1.3177")),
    ("Heisenberg_3D", frac("0.3689"), frac("1.3960")),
]
UMBRAL = frac("5.991")


def resolucion_nominal(
    recount_csv: Path = INPUTS_DIR / "c2_primary_audit_recount_v0.2.csv",
) -> Dict[str, Any]:
    """Resolución nominal: ¿las barras impresas distinguen la tríada 3D?

    Para cada fila (sigma_beta, sigma_gamma) y cada par de referencias de la
    tríada, K_ij = max(|dbeta|/sbeta, |dgamma|/sgamma)/sqrt(5.991). La fila
    resuelve si min_ij K_ij > 1 (estricto). Lectura 1: barra como error
    estándar; lectura 2: barra dividida por 1.959964.
    """
    def k_por_fila(sbeta: Fraction, sgamma: Fraction) -> Fraction:
        ks = []
        for i in range(3):
            for j in range(i + 1, 3):
                dbeta = abs(TRIADA[i][1] - TRIADA[j][1])
                dgamma = abs(TRIADA[i][2] - TRIADA[j][2])
                num = max(dbeta / sbeta, dgamma / sgamma)
                ks.append(num / (UMBRAL ** Fraction(1, 2)))
        return min(ks)

    filas = []
    with recount_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sbeta = frac(row["sigma_beta"])
            sgamma = frac(row["sigma_gamma"])
            k1 = k_por_fila(sbeta, sgamma)
            # lectura 2: barra dividida por 1.959964 -> barra más pequeña
            f2 = frac("1.959964")
            k2 = k_por_fila(sbeta / f2, sgamma / f2)
            filas.append({
                "row": row["row"],
                "route_censal": row["route_censal"],
                "sigma_beta": row["sigma_beta"],
                "sigma_gamma": row["sigma_gamma"],
                "K_lectura1": k1,
                "K_lectura2": k2,
                "resuelve_l1": k1 > 1,
                "resuelve_l2": k2 > 1,
                "resuelve_ambas": k1 > 1 and k2 > 1,
            })
    n_suficiente = sum(1 for f in filas if f["resuelve_ambas"])
    return {"filas": filas, "n_filas": len(filas), "n_resolucion_suficiente": n_suficiente}


# ---------------------------------------------------------------------------
# V1 — escala estadística (0/13)
# ---------------------------------------------------------------------------

def escala_estadistica(
    sem_csv: Path = INPUTS_DIR / "correspondencia_semantica_v0.11.csv",
) -> Dict[str, Any]:
    """Cuenta la documentación de la escala estadística en el inventario semántico."""
    universo: List[Dict[str, str]] = []
    with sem_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("incluida_en_los_13_con_barras") == "si"
                    and row.get("en_alcance_del_criterio_0_13") == "si"):
                universo.append({
                    "articulo": row["articulo"],
                    "escala_estadistica_documentada": row["escala_estadistica_documentada"],
                })
    n_doc = sum(1 for u in universo if u["escala_estadistica_documentada"] == "si")
    return {"universo": universo, "n_universo": len(universo),
            "n_documentadas": n_doc}


# ---------------------------------------------------------------------------
# V2 — celdas de EuIn2X2 (12 celdas) y certificados/exclusiones
# ---------------------------------------------------------------------------

V2_COTEJO = INPUTS_DIR / "tabla1_4bloques_cotejo.csv"
V2_BARRAS = INPUTS_DIR / "widom_barras_4bloques.csv"

# Correcciones de precisión primaria de V2 (especificación §5.1): el CSV
# `tabla1_4bloques_cotejo.csv` transcribió `5.8` y `0.9`, pero la fuente
# primaria imprime `5.80(2)` y `0.900(1)`. La clave es
# (compuesto, orientacion, metodo). Se conserva el valor racional (5.8 == 5.80,
# 0.9 == 0.900) y se restituye el número de decimales, que fija la banda.
CORRECCIONES_V2: Dict[Tuple[str, str, str], Dict[str, str]] = {
    ("EuIn2P2", "H||ab", "KF"): {"delta": "5.80"},
    ("EuIn2As2", "H||ab", "loglog"): {"gamma": "0.900"},
}


def cargar_celdas_v2() -> List[Ruta]:
    """Lee las 12 celdas evaluables (Ms, KF, log-log) de los 4 bloques, con la
    precisión primaria restituida (CORRECCIONES_V2, §5.1)."""
    filas: Dict[Tuple[str, str], Dict[str, str]] = {}
    with V2_COTEJO.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["compuesto"], row["orientacion"], row["metodo"])
            filas[key] = row
    celdas: List[Ruta] = []
    for (comp, orient, metodo), row in filas.items():
        if metodo not in ("Ms", "KF", "loglog"):
            continue
        correc = CORRECCIONES_V2.get((comp, orient, metodo), {})
        beta = correc.get("beta", (row.get("beta") or "").strip())
        sbeta = correc.get("sigma_beta", (row.get("sigma_beta") or "").strip())
        gamma = correc.get("gamma", (row.get("gamma") or "").strip())
        sgamma = correc.get("sigma_gamma", (row.get("sigma_gamma") or "").strip())
        delta = correc.get("delta", (row.get("delta") or "").strip())
        sdelta = correc.get("sigma_delta", (row.get("sigma_delta") or "").strip())
        if not (beta and sbeta and gamma and sgamma and delta and sdelta):
            continue
        celdas.append(Ruta(
            uid=f"{comp}_{orient}", metodo=metodo,
            beta=beta, sbeta=sbeta, gamma=gamma, sgamma=sgamma,
            delta=delta, sdelta=sdelta,
            extra={"compuesto": comp, "orientacion": orient},
        ))
    return celdas


# Certificados racionales (especificación §5.2): (compuesto, campo, método) ->
# (b_w, g_w, u_w, v_w, dW_frac, sW_frac).
CERTIFICADOS: List[Dict[str, Any]] = [
    {"celda": "P2_c_loglog", "b": ".249", "g": ".855", "u": ".002", "v": ".003",
     "dW": "368/83", "sW": "3/100", "rho_num": 2765111, "rho_den": 315400000},
    {"celda": "P2_ab_curvas", "b": ".225", "g": "1.067", "u": ".001", "v": ".00145",
     "dW": "1292/225", "sW": "12001/810000", "rho_num": 58225861, "rho_den": 59410560},
    {"celda": "As2_c_curvas", "b": ".244", "g": ".807", "u": ".003", "v": ".003",
     "dW": "1051/244", "sW": "3/100", "rho_num": 74235723, "rho_den": 82045000},
    {"celda": "As2_c_KF", "b": ".253", "g": ".819", "u": ".004", "v": ".005",
     "dW": "1072/253", "sW": "1/25", "rho_num": 7163886, "rho_den": 10278125},
    {"celda": "As2_c_loglog", "b": ".244", "g": ".818", "u": ".001505", "v": ".001495",
     "dW": "531/122", "sW": "35187/2381440", "rho_num": 34992757235, "rho_den": 35926160816},
    {"celda": "As2_ab_KF", "b": ".243", "g": ".887", "u": ".00355", "v": ".003",
     "dW": "1130/243", "sW": "1015411/23619600", "rho_num": 213470690893, "rho_den": 244854576000},
    {"celda": "As2_ab_loglog", "b": ".24645", "g": ".900", "u": ".001", "v": ".001",
     "dW": "7643/1643", "sW": "41723041/3239338800", "rho_num": 245317528570773, "rho_den": 420608000000000},
]

# Exclusiones racionales (especificación §5.3): (compuesto, campo, método) -> cota inferior, máximo.
EXCLUSIONES: List[Dict[str, Any]] = [
    {"celda": "P2_c_curvas", "cota": "758990/18987227", "max": "0.015"},
    {"celda": "P2_c_KF", "cota": "2392628/45353475", "max": "0.015"},
    {"celda": "P2_ab_KF", "cota": "70376/2074891", "max": "0.025"},
    {"celda": "P2_ab_loglog", "cota": "3763720/90115647", "max": "0.035"},
    {"celda": "As2_ab_curvas", "cota": "3188260/117888609", "max": "0.025"},
]


def _nombre_celda(compuesto: str, orientacion: str, metodo: str) -> str:
    comp_short = "P2" if compuesto == "EuIn2P2" else "As2"
    orient_short = "c" if orientacion == "H||c" else "ab"
    met_short = "curvas" if metodo == "Ms" else ("KF" if metodo == "KF" else "loglog")
    return f"{comp_short}_{orient_short}_{met_short}"


def cota_exterior_rectangular(c: "Ruta") -> Dict[str, Any]:
    """Cota exterior rectangular (monotonía de A y B, denominador b libre).

    Reproduce ``esquinas`` de ``calcular_propagacion.py``:
        amin = v_min/b_max, amax = v_max/b_min,
        bmin_b = g_min·u_min/b_max², bmax_b = g_max·u_max/b_min²,
        smin_c = separación entre [amin,amax] y [bmin_b,bmax_b] (0 si solapan),
        smax_c = amax + bmax_b.
    Es una relajación (permite b distinto en A y en B); el mínimo exacto con
    denominador b compartido lo da :func:`min_abs_AB_exact`.
    """
    beta = frac(c.beta)
    sbeta = frac(c.sbeta)
    gamma = frac(c.gamma)
    sgamma = frac(c.sgamma)
    h_b = c.half("beta")
    h_g = c.half("gamma")
    h_u = c.half("sbeta")
    h_v = c.half("sgamma")
    b_min, b_max = beta - h_b, beta + h_b
    g_min, g_max = gamma - h_g, gamma + h_g
    u_min = max(Fraction(0), sbeta - h_u)
    u_max = sbeta + h_u
    v_min = max(Fraction(0), sgamma - h_v)
    v_max = sgamma + h_v
    amin = v_min / b_max
    amax = v_max / b_min
    bmin_b = g_min * u_min / (b_max * b_max)
    bmax_b = g_max * u_max / (b_min * b_min)
    if bmin_b >= amax:
        smin_c = bmin_b - amax
    elif amin >= bmax_b:
        smin_c = amin - bmax_b
    else:
        smin_c = Fraction(0)
    smax_c = amax + bmax_b
    return {"amin": amin, "amax": amax, "bmin_b": bmin_b, "bmax_b": bmax_b,
            "smin_c": smin_c, "smax_c": smax_c}


def _verificar_certificado_contra_celda(c: "Ruta", cert: Dict[str, Any]) -> Dict[str, Any]:
    """Verifica el testigo (b,g,u,v,ρ) de un certificado contra las 6 bandas de
    su celda, en aritmética racional exacta (§5.2)."""
    beta = frac(c.beta)
    sbeta = frac(c.sbeta)
    gamma = frac(c.gamma)
    sgamma = frac(c.sgamma)
    delta = frac(c.delta)
    sdelta = frac(c.sdelta)
    h_b = c.half("beta")
    h_g = c.half("gamma")
    h_d = c.half("delta")
    h_u = c.half("sbeta")
    h_v = c.half("sgamma")
    h_s = c.half("sdelta")

    b_w = frac(cert["b"])
    g_w = frac(cert["g"])
    u_w = frac(cert["u"])
    v_w = frac(cert["v"])
    rho = Fraction(cert["rho_num"], cert["rho_den"])

    en_b = (beta - h_b) <= b_w <= (beta + h_b)
    en_g = (gamma - h_g) <= g_w <= (gamma + h_g)
    en_u = max(Fraction(0), sbeta - h_u) <= u_w <= (sbeta + h_u)
    en_v = max(Fraction(0), sgamma - h_v) <= v_w <= (sgamma + h_v)

    dW = 1 + g_w / b_w
    d_lo, d_hi = delta - h_d, delta + h_d
    dW_expect = frac(cert["dW"])
    dW_ok_exacto = dW == dW_expect
    en_d = d_lo <= dW <= d_hi

    A_w = v_w / b_w
    B_w = g_w * u_w / (b_w * b_w)
    sW_sq = A_w * A_w + B_w * B_w - 2 * rho * A_w * B_w
    sW_expect = frac(cert["sW"])
    sW_ok_exacto = sW_sq == sW_expect ** 2
    s_lo = max(Fraction(0), sdelta - h_s)
    s_hi = sdelta + h_s
    en_s = s_lo <= sW_expect <= s_hi

    rho_admisible = abs(rho) <= 1
    ok = (en_b and en_g and en_u and en_v and en_d and en_s
          and dW_ok_exacto and sW_ok_exacto and rho_admisible)
    return {
        "en_banda_b": en_b, "en_banda_g": en_g,
        "en_banda_u": en_u, "en_banda_v": en_v,
        # entradas racionales del testigo (b, g, u, v) tal como se escriben
        "b_w": b_w, "g_w": g_w, "u_w": u_w, "v_w": v_w,
        # delta calculada (dW = 1 + g_w/b_w) y barra calculada (sW)
        "dW": dW, "dW_ok": dW_ok_exacto, "dW_exacto": dW_ok_exacto, "en_banda_d": en_d,
        "sW": sW_expect, "sW_ok": sW_ok_exacto, "sW_exacto": sW_ok_exacto, "en_banda_s": en_s,
        # correlación racional del testigo
        "rho": rho, "rho_admisible": rho_admisible, "ok": ok,
    }


def _clasificar_celda_simultanea(c: "Ruta") -> Dict[str, Any]:
    """Clasificación simultánea (centro Y barra) de una celda, derivada de
    cálculos exactos: C por entradas centrales, X por cota infactible, R por
    testigo verificado. Nunca por pertenencia a una lista de nombres."""
    beta = frac(c.beta)
    sbeta = frac(c.sbeta)
    gamma = frac(c.gamma)
    sgamma = frac(c.sgamma)
    delta = frac(c.delta)
    sdelta = frac(c.sdelta)
    h_b = c.half("beta")
    h_g = c.half("gamma")
    h_d = c.half("delta")
    h_u = c.half("sbeta")
    h_v = c.half("sgamma")
    h_s = c.half("sdelta")

    b_min, b_max = beta - h_b, beta + h_b
    g_min, g_max = gamma - h_g, gamma + h_g
    u_min = max(Fraction(0), sbeta - h_u)
    u_max = sbeta + h_u
    v_min = max(Fraction(0), sgamma - h_v)
    v_max = sgamma + h_v

    # centro central
    dW = 1 + gamma / beta
    d_lo, d_hi = delta - h_d, delta + h_d
    centro_ok = d_lo <= dW <= d_hi

    # barra central
    A, B = coef_AB(beta, sbeta, gamma, sgamma)
    smin, smax = intervalo_central(A, B)
    s_lo = max(Fraction(0), sdelta - h_s)
    s_hi = sdelta + h_s
    barra_ok = smin <= s_hi and s_lo <= smax

    # cota exacta del centro sobre la caja
    dW_lo = 1 + g_min / b_max
    dW_hi = 1 + g_max / b_min
    centro_infactible = dW_hi < d_lo or dW_lo > d_hi

    # cotas exactas de la barra sobre la caja
    min_AB = min_abs_AB_exact(b_min, b_max, g_min, g_max, u_min, u_max, v_min, v_max)
    max_AB = max_AB_exact(b_min, g_max, u_max, v_max)
    barra_infactible = min_AB > s_hi or max_AB < s_lo

    nombre = _nombre_celda(c.extra["compuesto"], c.extra["orientacion"], c.metodo)
    cert = {e["celda"]: e for e in CERTIFICADOS}.get(nombre)

    if centro_ok and barra_ok:
        clase = "C"
    elif centro_infactible or barra_infactible:
        clase = "X"
    else:
        verif = _verificar_certificado_contra_celda(c, cert) if cert else None
        clase = "R" if (verif is not None and verif["ok"]) else "No_resuelto"

    return {
        "celda": nombre, "compuesto": c.extra["compuesto"],
        "orientacion": c.extra["orientacion"], "metodo": c.metodo,
        "clase": clase,
        "dW": dW, "d_lo": d_lo, "d_hi": d_hi, "centro_ok": centro_ok,
        "smin": smin, "smax": smax, "s_lo": s_lo, "s_hi": s_hi, "barra_ok": barra_ok,
        "dW_lo_caja": dW_lo, "dW_hi_caja": dW_hi, "centro_infactible": centro_infactible,
        "min_AB": min_AB, "max_AB": max_AB, "barra_infactible": barra_infactible,
        "testigo_verificado": (clase == "R"),
    }


def v2_simultaneo() -> Dict[str, Any]:
    """Clasifica las 12 celdas con el criterio simultáneo (centro Y barra).

    La clase de cada celda se deriva de sus cotas exactas y de la verificación
    del testigo correspondiente (sin asignación por lista de nombres).
    """
    resumen = [_clasificar_celda_simultanea(c) for c in cargar_celdas_v2()]
    conteo = {k: sum(1 for r in resumen if r["clase"] == k)
              for k in ("C", "R", "X", "No_resuelto")}
    return {"celdas": resumen, "conteo": conteo}


def verificar_certificados() -> List[Dict[str, Any]]:
    """Verifica los 7 certificados racionales contra las 6 bandas de su celda."""
    celdas = {_nombre_celda(c.extra["compuesto"], c.extra["orientacion"], c.metodo): c
              for c in cargar_celdas_v2()}
    out = []
    for cert in CERTIFICADOS:
        c = celdas[cert["celda"]]
        verif = _verificar_certificado_contra_celda(c, cert)
        out.append({"celda": cert["celda"], **verif})
    return out


def verificar_exclusiones() -> List[Dict[str, Any]]:
    """Recomputa las 5 cotas de exclusión de V2: mínimo exacto (b compartido) y
    cota exterior rectangular, y verifica la exclusión frente a la barra."""
    celdas = {_nombre_celda(c.extra["compuesto"], c.extra["orientacion"], c.metodo): c
              for c in cargar_celdas_v2()}
    out = []
    for e in EXCLUSIONES:
        c = celdas[e["celda"]]
        beta = frac(c.beta)
        sbeta = frac(c.sbeta)
        gamma = frac(c.gamma)
        sgamma = frac(c.sgamma)
        sdelta = frac(c.sdelta)
        h_b = c.half("beta")
        h_g = c.half("gamma")
        h_u = c.half("sbeta")
        h_v = c.half("sgamma")
        h_s = c.half("sdelta")
        b_min, b_max = beta - h_b, beta + h_b
        g_min, g_max = gamma - h_g, gamma + h_g
        u_min = max(Fraction(0), sbeta - h_u)
        u_max = sbeta + h_u
        v_min = max(Fraction(0), sgamma - h_v)
        v_max = sgamma + h_v
        m_AB = min_abs_AB_exact(b_min, b_max, g_min, g_max, u_min, u_max, v_min, v_max)
        rect = cota_exterior_rectangular(c)
        cota_ref = frac(e["cota"])
        max_ok = frac(e["max"])
        s_hi = sdelta + h_s
        out.append({
            "celda": e["celda"],
            "min_AB": m_AB,
            "cota_rectangular": rect["smin_c"],
            "cota_referencia": cota_ref,
            "cota_rectangular_coincide": rect["smin_c"] == cota_ref,
            "max_admisible": max_ok,
            "s_hi": s_hi,
            "excluida": m_AB > max_ok,
        })
    return out
