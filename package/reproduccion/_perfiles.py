# -*- coding: utf-8 -*-
"""V6 — perfiles continuos de β y γ, ponderación y perfiles térmicos.

Reimplementación autónoma y determinista del bloque V6 a partir de los motores
congelados (`perfil_an_core.py`, `perfil_objetivo_tc.py`) y de
the frozen project specification (private, not distributed) §10–§12.

Características exigidas por la especificación:

- Perfiles **realmente continuos** de β y γ (experimento y control S1), con
  cruces localizados por `scipy.optimize.brentq` y **reoptimización** de las
  variables libres en cada evaluación (sin interpolación de grilla).
- Jacobiano implícito analítico (verificado por diferencias finitas en tests)
  para acelerar `least_squares`.
- Solver vectorizado existente `solve_an_vec` (Newton protegido).
- Arranques próximos (continuación desde el óptimo conjunto y desde el último
  nodo evaluado).
- Comparación de ponderación por punto frente a ponderación igualitaria por
  isoterma (cada residuo multiplicado por n_j^{-1/2}).
- Perfil térmico discreto (grilla 19–31 K, paso 0.25 K) con continuación
  ascendente/descendente.

Ninguna cifra se escribe a mano: toda salida procede de una operación real.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq, least_squares, minimize_scalar

from ._comun import (
    an_calibration,
    canonicalize_isotherms,
    compute_internal_field_cgs,
    solve_an_vec,
    _empirical_second_diff_noise,
)

# ---------------------------------------------------------------------------
# Límites e inicializaciones prescritos (§9.2, §10.3)
# ---------------------------------------------------------------------------

# Vector de parámetros θ = [β, γ, log a, log b, Tc]
IDX_BETA, IDX_GAMMA, IDX_LOGA, IDX_LOGB, IDX_TC = 0, 1, 2, 3, 4
PARAM_IDX = {"beta": IDX_BETA, "gamma": IDX_GAMMA, "Tc": IDX_TC}

LB_FULL = np.array([0.05, 0.20, -40.0, -40.0, 19.0], dtype=np.float64)
UB_FULL = np.array([1.50, 3.00, 40.0, 40.0, 31.0], dtype=np.float64)

INITS_EXPONENTES = [(0.257, 0.864), (0.365, 1.386), (0.250, 1.000)]

TOL_HISTORICO = 1e-10
TOL_REFINADO = 1e-12
MAX_NFEV = 4000

QREL_UMBRAL = 1.10

# Residuo máximo del umbral para admitir una raíz refinada (§11: |Q_rel − 1.10| ≤ 1e-7).
TOL_RESIDUO_UMBRAL = 1e-7


# ---------------------------------------------------------------------------
# Solucionador AN y jacobiano implícito analítico
# ---------------------------------------------------------------------------

def residual_jac_an(theta: np.ndarray, T: np.ndarray, H: np.ndarray, M: np.ndarray):
    """Residuo r = M - M_AN y jacobiano dr/dθ por diferenciación implícita.

    f(M) = a·(T−Tc)/Tc + b·M^(1/β) − (H/M)^(1/γ) = 0.

    Con fM = ∂f/∂M > 0:
        dM/dθ_i = −(∂f/∂θ_i)/fM  ⇒  dr/dθ_i = (∂f/∂θ_i)/fM.

    Derivadas parciales (con p=1/β, q=1/γ):
        ∂f/∂β      = −b·M^p·ln(M)/β²
        ∂f/∂γ      =  (H/M)^q·ln(H/M)/γ²
        ∂f/∂(log a)=  a·(T−Tc)/Tc
        ∂f/∂(log b)=  b·M^p
        ∂f/∂Tc     = −a·T/Tc²
    """
    beta = float(theta[IDX_BETA])
    gamma = float(theta[IDX_GAMMA])
    a = float(math.exp(theta[IDX_LOGA]))
    b = float(math.exp(theta[IDX_LOGB]))
    tc = float(theta[IDX_TC])

    M_an = solve_an_vec(T, H, tc, beta, gamma, a, b)
    r = M - M_an

    p = 1.0 / beta
    q = 1.0 / gamma
    t = (T - tc) / tc
    Mp = M_an ** p                       # M^(1/β)
    Hq = H ** q                          # H^(1/γ)
    term_H = (H / M_an) ** q             # (H/M)^(1/γ)
    fM = (b / beta) * (M_an ** (p - 1.0)) + (1.0 / gamma) * Hq * (M_an ** (-q - 1.0))

    dfdbeta = -b * Mp * np.log(M_an) / (beta * beta)
    dfdgamma = term_H * np.log(H / M_an) / (gamma * gamma)
    dfdloga = a * t
    dfdlogb = b * Mp
    dfdtc = -a * T / (tc * tc)

    J = np.empty((len(r), 5), dtype=np.float64)
    J[:, IDX_BETA] = dfdbeta / fM
    J[:, IDX_GAMMA] = dfdgamma / fM
    J[:, IDX_LOGA] = dfdloga / fM
    J[:, IDX_LOGB] = dfdlogb / fM
    J[:, IDX_TC] = dfdtc / fM
    return r, J


def _build_rj(T, H, M, w, fijar, valor):
    """Construye (fun, jac, free_idx, unpack) para least_squares con parámetro fijo."""
    free_idx = [i for i in range(5) if PARAM_IDX.get(fijar) != i]

    def unpack(x):
        full = np.empty(5, dtype=np.float64)
        full[free_idx] = x
        if fijar is not None:
            full[PARAM_IDX[fijar]] = float(valor)
        return full

    def fun(x):
        full = unpack(x)
        r, _ = residual_jac_an(full, T, H, M)
        return w * r

    def jac(x):
        full = unpack(x)
        _, J = residual_jac_an(full, T, H, M)
        return w[:, None] * J[:, free_idx]

    return fun, jac, free_idx, unpack


def fit_an(
    ds: Dict[str, Any],
    fijar: Optional[str] = None,
    valor: Optional[float] = None,
    inits: Optional[Sequence[np.ndarray]] = None,
    tol: float = TOL_HISTORICO,
    max_nfev: int = MAX_NFEV,
) -> Optional[Dict[str, Any]]:
    """Ajusta AN por `least_squares` trf con jacobiano analítico.

    `inits` es una secuencia de vectores COMPLETOS (5 componentes) o None para
    usar las inicializaciones de calibración. Devuelve el mejor ajuste válido:
    una solución sólo se admite si `res.success` es verdadero y el resultado
    (parámetros, residuo y RSS) es finito. Si ninguna inicialización produce un
    ajuste convergente y finito, devuelve ``None`` (R1.3).
    """
    T = ds["T"]
    H = ds["H"]
    M = ds["M"]
    w = ds.get("w", np.ones_like(M))

    fun, jac, free_idx, unpack = _build_rj(T, H, M, w, fijar, valor)
    LB = LB_FULL[free_idx]
    UB = UB_FULL[free_idx]

    if inits is None:
        inits = calibrar_inits(ds, tc_libre=(fijar != "Tc"))

    best = None
    for x_full in inits:
        x_full = np.asarray(x_full, dtype=np.float64)
        if fijar is not None:
            x_full = x_full.copy()
            x_full[PARAM_IDX[fijar]] = float(valor)
        x0 = x_full[free_idx]
        try:
            res = least_squares(fun, x0, jac=jac, bounds=(LB, UB), method="trf",
                                ftol=tol, xtol=tol, gtol=tol, max_nfev=max_nfev)
        except Exception:
            continue
        # R1.3: exigir convergencia del optimizador interno. Una solución con
        # `success=False` o no finita no participa en la selección.
        if not bool(res.success):
            continue
        full = unpack(res.x)
        if not np.all(np.isfinite(full)):
            continue
        r = residual_jac_an(full, T, H, M)[0]
        if not np.all(np.isfinite(r)):
            continue
        rss = float(np.sum((w * r) ** 2))
        rss_unw = float(np.sum(r * r))
        if not (math.isfinite(rss) and math.isfinite(rss_unw)):
            continue
        if best is None or rss < best["rss"]:
            best = {
                "theta": full, "rss": rss, "rss_unw": rss_unw,
                "success": True, "nfev": int(res.nfev),
                "optimality": float(res.optimality),
            }
    return best


def calibrar_inits(ds: Dict[str, Any], tc_libre: bool = True) -> List[np.ndarray]:
    """Inicializaciones de calibración (a0,b0 desde máximos del dataset)."""
    Hmax = float(np.max(ds["H"]))
    Mmax = float(np.max(np.abs(ds["M"])))
    out = []
    for (b0, g0) in INITS_EXPONENTES:
        a0, b_0 = an_calibration(b0, g0, Hmax, Mmax)
        out.append(np.array([b0, g0, math.log(a0), math.log(b_0), 24.0], dtype=np.float64))
    return out


# ---------------------------------------------------------------------------
# Construcción de datasets (ventana térmica × ventana de campo)
# ---------------------------------------------------------------------------

def build_dataset(
    isos: Sequence[Dict[str, Any]],
    N_demag: float,
    rho: Optional[float],
    tmin: float,
    tmax: float,
    hmin: float,
    hmax: float = 40000.0,
    ponderacion: str = "punto",
) -> Dict[str, Any]:
    """Filtra isotermas por temperatura y campo interno; devuelve arrays y pesos.

    La ponderación "iso" multiplica cada residuo por n_j^{-1/2} (una isoterma
    con más puntos no recibe automáticamente mayor peso total). La ponderación
    "punto" usa w = 1.
    """
    canon = canonicalize_isotherms(isos)
    isos_f = []
    for iso in canon:
        if not (tmin - 1e-9 <= iso["T_K"] <= tmax + 1e-9):
            continue
        hi = compute_internal_field_cgs(iso["H_Oe"], iso["M"], N_demag, rho)
        mask = ((hi >= hmin - 1e-9) & (hi <= hmax + 1e-9)
                & (hi > 0.0) & (iso["M"] > 0.0))
        if int(np.sum(mask)) < 3:
            continue
        isos_f.append({"T_K": float(iso["T_K"]), "H_Oe": hi[mask], "M": iso["M"][mask]})

    T_list, H_list, M_list, w_list = [], [], [], []
    for iso in isos_f:
        n = int(len(iso["M"]))
        T_list.append(np.full(n, iso["T_K"]))
        H_list.append(iso["H_Oe"])
        M_list.append(iso["M"])
        w_list.append(np.full(n, 1.0 / math.sqrt(n)) if ponderacion == "iso" else np.ones(n))

    return {
        "T": np.concatenate(T_list), "H": np.concatenate(H_list),
        "M": np.concatenate(M_list), "w": np.concatenate(w_list),
        "n_iso": int(len(isos_f)), "n_pts": int(sum(len(x) for x in M_list)),
        "isos": isos_f,
    }


# ---------------------------------------------------------------------------
# Perfil continuo (brentq con reoptimización)
# ---------------------------------------------------------------------------

class _EvalPerfil:
    """Evalúa Q_rel(x) con reoptimización y cache de arranques próximos.

    Cada entrada de ``cache`` conserva ``theta``, ``rss``, ``q`` y los
    diagnósticos de convergencia del ajuste condicionado (``success``, ``nfev``,
    ``optimality``) para poder registrar la convergencia de la continuación
    hasta los extremos (R1.3). Un ajuste fallido o no finito (``fit_an``
    devuelve ``None``) se propaga como ``None`` y **no** entra en el cache.
    """

    def __init__(self, ds, param, rss_min, tol):
        self.ds = ds
        self.param = param
        self.rss_min = rss_min
        self.tol = tol
        self.cache: Dict[float, Dict[str, Any]] = {}

    def q(self, x: float, x0_hint: Optional[np.ndarray] = None) -> Optional[float]:
        if x in self.cache:
            return self.cache[x]["q"]
        if x0_hint is None and self.cache:
            nearest = min(self.cache, key=lambda k: abs(k - x))
            x0_hint = self.cache[nearest]["theta"]
        f = fit_an(self.ds, fijar=self.param, valor=x,
                   inits=[x0_hint] if x0_hint is not None else None, tol=self.tol)
        if f is None:
            return None
        q = f["rss"] / self.rss_min
        self.cache[x] = {
            "theta": f["theta"], "rss": f["rss"], "q": q,
            "success": bool(f["success"]), "nfev": int(f["nfev"]),
            "optimality": float(f["optimality"]),
        }
        return q


# ---------------------------------------------------------------------------
# Análisis puro del perfil muestreado (raíces, tangencias, componentes)
# ---------------------------------------------------------------------------

def _dedup_sorted(values: Sequence[float], tol: float) -> List[float]:
    """Deduplica valores ordenados fusionando los que distan menos de `tol`."""
    out: List[float] = []
    for v in sorted(float(x) for x in values):
        if not out or abs(v - out[-1]) > tol:
            out.append(v)
    return out


def _refinar_raiz(a: float, b: float, q_fn, umbral: float) -> Dict[str, Any]:
    """Refina la raíz de Q_rel(x)=umbral en [a,b] por `brentq`.

    Devuelve un dict ``{raiz, residuo_umbral, converged, motivo}``. Si la
    refinación falla (evaluador ausente, evaluación no finita, `brentq` sin
    convergencia o residuo del umbral fuera de tolerancia) devuelve
    ``converged=False`` y ``raiz=None``: **nunca fabrica un punto medio**.

    La raíz se admite sólo si se comprueba convergencia, finitud del objetivo y
    ``|Q_rel − umbral| ≤ TOL_RESIDUO_UMBRAL`` (§11). El fallo se propaga
    explícitamente para que el llamador marque el cruce como sin cerrar y no lo
    use para acreditar un ancho.
    """
    if q_fn is None:
        return {"raiz": None, "residuo_umbral": None, "converged": False,
                "motivo": "sin_evaluador"}

    def objetivo(x: float) -> float:
        q = q_fn(float(x))
        if q is None or not math.isfinite(q):
            raise RuntimeError("perfil no evaluable")
        return q - umbral

    try:
        raiz = float(brentq(objetivo, a, b, xtol=1e-10, rtol=1e-12, maxiter=100))
    except Exception as exc:
        return {"raiz": None, "residuo_umbral": None, "converged": False,
                "motivo": f"brentq_fallo:{type(exc).__name__}"}

    # comprobación de finitud y residuo del umbral antes de admitir la raíz
    try:
        qr = q_fn(raiz)
    except Exception:
        qr = None
    if qr is None or not math.isfinite(qr):
        return {"raiz": float(raiz), "residuo_umbral": None, "converged": False,
                "motivo": "residuo_no_finito"}
    residuo = float(qr - umbral)
    if abs(residuo) > TOL_RESIDUO_UMBRAL:
        return {"raiz": float(raiz), "residuo_umbral": residuo, "converged": False,
                "motivo": "residuo_fuera_tolerancia"}
    return {"raiz": float(raiz), "residuo_umbral": residuo, "converged": True,
            "motivo": None}


def _cruces_componentes(xs, qs, lo, hi, umbral=QREL_UMBRAL, q_fn=None, eps_nodo=1e-9):
    """Análisis puro de la muestra ordenada (xs, Q_rel), independiente del ajuste.

    ``qs`` admite NaN para evaluaciones fallidas. Devuelve ``raices`` (cruces de
    Q_rel=umbral, exactas en nodo o refinadas, deduplicadas), ``tangenciales``
    (mínimos locales que rozan el umbral sin cruzarlo), ``componentes`` (tramos de
    nodos válidos contiguos con Q_rel≤umbral, sin unir regiones separadas por
    evaluaciones fallidas), ``minimos_secundarios`` y ``contactos_limite``.

    Es la unidad que las pruebas negativas ejercitan con Q(x) analítico.
    """
    xs = np.asarray(xs, dtype=np.float64)
    qs = np.asarray(qs, dtype=np.float64)
    vacio = {"raices": [], "tangenciales": [], "componentes": [],
             "minimos_secundarios": [], "contactos_limite": [],
             "cruces_sin_cerrar": [], "componentes_detalle": []}
    if xs.size == 0:
        return vacio
    orden = np.argsort(xs)
    xs = xs[orden]
    qs = qs[orden]
    valid = np.isfinite(qs)
    f = qs - umbral

    # raíces exactas en nodos (Q_rel == umbral) y toques tangenciales
    nodo_raiz = [False] * len(xs)
    tangenciales_idx: List[int] = []
    for i in range(len(xs)):
        if valid[i] and abs(f[i]) <= eps_nodo:
            nodo_raiz[i] = True
    for i in range(1, len(xs) - 1):
        if not (valid[i] and valid[i - 1] and valid[i + 1]):
            continue
        if abs(f[i]) <= eps_nodo and qs[i] < qs[i - 1] and qs[i] < qs[i + 1]:
            tangenciales_idx.append(i)

    # cruces por cambio de signo entre nodos válidos consecutivos
    raices: List[float] = []
    cruces_sin_cerrar: List[Dict[str, Any]] = []
    for i in range(len(xs) - 1):
        if not (valid[i] and valid[i + 1]):
            continue
        if f[i] * f[i + 1] < 0.0:
            r = _refinar_raiz(xs[i], xs[i + 1], q_fn, umbral)
            if r["converged"]:
                raices.append(float(r["raiz"]))
            else:
                cruces_sin_cerrar.append({"a": float(xs[i]), "b": float(xs[i + 1]),
                                          "motivo": r["motivo"]})

    todas = [float(xs[i]) for i in range(len(xs)) if nodo_raiz[i]]
    todas.extend(raices)
    rango = hi - lo
    raices_dedup = _dedup_sorted(todas, tol=1e-7 * rango)

    # componentes: tramos de nodos válidos contiguos con Q_rel <= umbral
    dentro = [bool(valid[i] and qs[i] <= umbral and i not in tangenciales_idx)
              for i in range(len(xs))]
    runs: List[Tuple[int, int]] = []
    i = 0
    while i < len(xs):
        if dentro[i]:
            j = i
            while j + 1 < len(xs) and dentro[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1

    componentes: List[List[float]] = []
    componentes_detalle: List[Dict[str, Any]] = []

    def _borde_izq(s: int):
        if s == 0:
            return float(lo), "limite"
        if not valid[s - 1]:
            return float(xs[s]), "borde_fallo"   # pegado a una evaluación fallida (no refinable)
        if abs(f[s]) <= eps_nodo:
            return float(xs[s]), "nodo_exacto"
        r = _refinar_raiz(xs[s - 1], xs[s], q_fn, umbral)
        if r["converged"]:
            return float(r["raiz"]), "refinado"
        return float(xs[s]), "sin_refinar"       # extremo indeterminado: no acredita ancho

    def _borde_der(e: int):
        if e == len(xs) - 1:
            return float(hi), "limite"
        if not valid[e + 1]:
            return float(xs[e]), "borde_fallo"
        if abs(f[e]) <= eps_nodo:
            return float(xs[e]), "nodo_exacto"
        r = _refinar_raiz(xs[e], xs[e + 1], q_fn, umbral)
        if r["converged"]:
            return float(r["raiz"]), "refinado"
        return float(xs[e]), "sin_refinar"

    for (s, e) in runs:
        a, a_est = _borde_izq(s)
        b, b_est = _borde_der(e)
        componentes.append([float(a), float(b)])
        componentes_detalle.append({"a": float(a), "b": float(b),
                                    "a_estado": a_est, "b_estado": b_est})

    minimos: List[Dict[str, Any]] = []
    for i in range(1, len(xs) - 1):
        if not (valid[i] and valid[i - 1] and valid[i + 1]):
            continue
        if qs[i] < qs[i - 1] and qs[i] < qs[i + 1]:
            minimos.append({"x": float(xs[i]), "Q_rel": float(qs[i])})

    contactos: List[str] = []
    for (a, b) in componentes:
        if abs(a - lo) <= 1e-6 * rango:
            contactos.append("inferior")
        if abs(b - hi) <= 1e-6 * rango:
            contactos.append("superior")

    return {
        "raices": raices_dedup,
        "tangenciales": [float(xs[i]) for i in tangenciales_idx],
        "componentes": componentes,
        "componentes_detalle": componentes_detalle,
        "minimos_secundarios": minimos,
        "contactos_limite": sorted(set(contactos)),
        "cruces_sin_cerrar": cruces_sin_cerrar,
    }


def _refinar_minimo_secundario(q_fn, x0, q0, xs, qs, lo, hi) -> Dict[str, Any]:
    """Refina localmente un mínimo secundario detectado en la malla (R1.2).

    El bracket es ``[xs[i-1], xs[i+1]]`` (nodos adyacentes al mínimo muestreado
    ``x0=xs[i]``). Sólo se refina si ambos vecinos son evaluaciones finitas; en
    caso contrario se conserva el muestreo original con ``refinado=False``.
    """
    idx = int(np.searchsorted(xs, float(x0)))
    if 1 <= idx <= len(xs) - 2 and np.isfinite(qs[idx - 1]) and np.isfinite(qs[idx + 1]):
        lo_b = float(xs[idx - 1])
        hi_b = float(xs[idx + 1])
        if hi_b > lo_b:
            try:
                res = minimize_scalar(q_fn, bounds=(lo_b, hi_b), method="bounded",
                                      options={"xatol": 1e-12, "maxiter": 100})
                if res.success:
                    x_ref = float(res.x)
                    q_ref = float(res.fun)
                    if math.isfinite(q_ref) and q_ref <= float(q0):
                        return {"x": x_ref, "Q_rel": q_ref, "refinado": True}
            except Exception:
                pass
    return {"x": float(x0), "Q_rel": float(q0), "refinado": False}


def _refinar_cambio_rama(q_fn, x0: float, x1: float, n: int = 8) -> List[Dict[str, Any]]:
    """Re-muestrea finamente el tramo ``[x0, x1]`` para localizar un cambio de
    rama detectado (R1.2). Devuelve el tramo refinado ``(x, Q_rel)``.
    """
    pts = np.linspace(float(x0), float(x1), n + 1)
    tramo: List[Dict[str, Any]] = []
    for x in pts:
        q = q_fn(float(x))
        tramo.append({"x": float(x), "Q_rel": (float(q) if q is not None else None)})
    return tramo


def _resultado_vacio() -> Dict[str, Any]:
    return {"optimo": None, "rss_min": None, "intervalo": None, "W_10": None,
            "cruces": [], "tangenciales": [], "componentes": [],
            "minimos_secundarios": [], "contactos_limite": [],
            "verificacion_independiente": [], "cambios_rama": [],
            "cruces_sin_cerrar": [], "ancho_acreditado": False,
            "reinicio_conjunto": None,
            "dominio": None, "grid_x": [], "grid_q": []}


def perfil_continuo(
    ds: Dict[str, Any],
    param: str,
    lo: float,
    hi: float,
    tol: float = TOL_HISTORICO,
    tol_ref: float = TOL_REFINADO,
    q_rel_fn=None,
    n_malla: int = 81,
) -> Dict[str, Any]:
    """Perfil continuo de ``param`` con raíces exactas y exploración completa.

    Repara la determinación de componentes de V6 (R1):

    1. Incorpora raíces situadas **exactamente en nodos** y las deduplica.
    2. Resuelve contactos tangenciales, componentes desconectados y límites
       abiertos/alcanzados (``contactos_limite``).
    3. No une regiones separadas por evaluaciones fallidas (los tramos se rompen
       en nodos no evaluables).
     4. Contrasta la continuación con inicializaciones independientes en **cada
        nodo** (conforme a §10.3, no sólo en los puntos críticos) y registra
        discrepancias y diagnósticos de convergencia
        (``verificacion_independiente``).
     5. Detecta y **refina** mínimos secundarios (``minimize_scalar``) y cambios
        de rama de la continuación (heurística de salto relativo de θ,
        documentada en ``cambios_rama``, con re-muestreo local del tramo) sobre
        la **malla preliminar**, e inserta los puntos y tramos refinados válidos
        en la malla efectiva **antes** del contraste independiente y del análisis
        de componentes (R1.5), de modo que los componentes se recalculan sobre la
        malla enriquecida.
     6. Revisa el óptimo conjunto y **reinicia la optimización conjunta** si una
        evaluación perfilada mejora materialmente su RSS (``reinicio_conjunto``).
     7. Devuelve la malla explorada (``grid_x``, ``grid_q``) para exportación.
     8. Propaga los cruces sin cerrar (``cruces_sin_cerrar``) y sólo acredita el
        ancho ``W_10`` cuando ambos extremos del componente principal están
        determinados (``ancho_acreditado``).
     9. Exige convergencia del optimizador interno en cada ajuste (R1.3):
        ``fit_an`` sólo devuelve soluciones con ``success`` y finitas; la
        ausencia de soluciones válidas se propaga como ``None`` hasta el análisis
        de componentes, y la convergencia de la continuación y de los ajustes
        extremos se registra en ``verificacion_independiente`` y ``cruces``.

    ``q_rel_fn`` sustituye el objetivo del optimizador por un perfil Q_rel
    analítico (pruebas unitarias); en ese modo no se ejecuta ningún ajuste.

    Dominio exploratorio: la malla cubre íntegramente ``[lo, hi]`` (extremos
    incluidos). Los ``[lo, hi]`` son ventanas por escenario dentro de los límites
    físicos §9.2 (β∈[0.05,1.5], γ∈[0.2,3.0]). Si ``contactos_limite`` no está
    vacío, el dominio alcanzó el borde y no acredita exhaustividad hasta el
    límite físico: la búsqueda debe extenderse. No se afirma exhaustividad más
    allá del dominio ``[lo, hi]`` efectivamente explorado.
    """
    # 1. óptimo conjunto y evaluador del perfil
    if q_rel_fn is None:
        joint = fit_an(ds, fijar=None, tol=tol_ref)
        if joint is None:
            return _resultado_vacio()
        rss_min = joint["rss"]
        x_opt = float(joint["theta"][PARAM_IDX[param]])
        ev = _EvalPerfil(ds, param, rss_min, tol_ref)

        def q_at(x, hint=None):
            return ev.q(x, hint)

        def theta_at(x):
            e = ev.cache.get(x)
            return e["theta"] if e is not None else None

        def q_fresh(x):
            f = fit_an(ds, fijar=param, valor=x, inits=None, tol=tol_ref)
            if f is None:
                return None, None
            return f["rss"] / rss_min, f
    else:
        cache: Dict[float, float] = {}

        def q_at(x, hint=None):
            x = float(x)
            if x not in cache:
                cache[x] = float(q_rel_fn(x))
            return cache[x]

        def theta_at(x):
            return None

        def q_fresh(x):
            return q_at(x), None

        scan = np.linspace(lo, hi, max(n_malla, 201))
        vals = np.array([q_at(float(x)) for x in scan])
        k = int(np.argmin(vals))
        x_opt = float(scan[k])
        rss_min = float(vals[k])
        joint = None
        ev = None

    rango = hi - lo

    # 2. muestreo: continuación desde el óptimo + malla global completa
    muestras: Dict[float, Any] = {}
    muestras[x_opt] = q_at(x_opt)
    if q_rel_fn is None:
        h0 = max(1e-4, 0.01 * rango)
        ratio = 1.5
        for direccion in (-1, +1):
            theta_cur = joint["theta"]
            cur = x_opt
            step = h0
            while True:
                nxt = cur + direccion * step
                if direccion > 0 and nxt > hi + 1e-12:
                    break
                if direccion < 0 and nxt < lo - 1e-12:
                    break
                nxt = float(min(hi, max(lo, nxt)))
                q = q_at(nxt, theta_cur)
                if q is None:
                    break
                muestras[nxt] = q
                theta_cur = theta_at(nxt)
                cur = nxt
                step *= ratio

    for xm in np.linspace(lo, hi, n_malla):
        xm = float(xm)
        if xm not in muestras:
            muestras[xm] = q_at(xm)

    # 7. mínimos secundarios (fuera del óptimo): las semillas se calculan sobre
    #    la malla preliminar y se refinan localmente (R1.5). Los puntos
    #    refinados válidos se insertan en `muestras` ANTES del contraste
    #    independiente (#8) y del análisis final (#4), de modo que los cambios de
    #    signo, los cruces y los componentes se recalculan sobre la malla
    #    efectiva enriquecida.
    xs_pre = np.array(sorted(muestras.keys()), dtype=np.float64)
    qs_pre = np.array([muestras[x] if muestras[x] is not None else np.nan for x in xs_pre])
    analisis_pre = _cruces_componentes(xs_pre, qs_pre, lo, hi, umbral=QREL_UMBRAL, q_fn=None)
    minimos_secundarios: List[Dict[str, Any]] = []
    for m in analisis_pre["minimos_secundarios"]:
        if abs(m["x"] - x_opt) <= rango * 1e-3:
            continue
        ref = _refinar_minimo_secundario(q_at, m["x"], m["Q_rel"], xs_pre, qs_pre, lo, hi)
        minimos_secundarios.append(ref)
        if ref["refinado"]:
            muestras[float(ref["x"])] = float(ref["Q_rel"])

    # 9. cambios de rama (saltos relativos grandes de θ en la continuación),
    #    refinados re-muestreando el tramo (R1.5): los puntos válidos del tramo
    #    se insertan en `muestras` antes del análisis final.
    cambios_rama: List[Dict[str, Any]] = []
    if q_rel_fn is None and ev is not None and ev.cache:
        ordenados = sorted(ev.cache.items())
        for i in range(1, len(ordenados)):
            x0, e0 = ordenados[i - 1]
            x1, e1 = ordenados[i]
            t0 = e0["theta"]
            t1 = e1["theta"]
            salto = max(abs(t1[j] - t0[j]) / max(1.0, abs(t0[j])) for j in range(5))
            if salto > 0.5:
                tramo = _refinar_cambio_rama(q_at, float(x0), float(x1))
                cambios_rama.append({
                    "x_previo": float(x0), "x": float(x1),
                    "salto_rel": float(salto),
                    "tramo_refinado": tramo,
                })
                for pt in tramo:
                    if pt["Q_rel"] is not None:
                        muestras[float(pt["x"])] = float(pt["Q_rel"])

    # 8. contraste con inicializaciones independientes EN CADA NODO (§10.3)
    verificacion: List[Dict[str, Any]] = []
    if q_rel_fn is None:
        for x in sorted(muestras.keys()):
            q_cont = q_at(x)
            q_ind, f_ind = q_fresh(x)
            if q_cont is None and q_ind is None:
                continue
            rec: Dict[str, Any] = {
                "x": float(x),
                "Q_rel_continuacion": (float(q_cont) if q_cont is not None else None),
                "Q_rel_independiente": (float(q_ind) if q_ind is not None else None),
                "discrepancia": (float(q_cont - q_ind)
                                 if (q_cont is not None and q_ind is not None) else None),
                "coinciden": bool(q_cont is not None and q_ind is not None
                                  and abs(q_cont - q_ind) <= 1e-3 * max(1.0, abs(q_cont))),
            }
            # R1.3: convergencia del ajuste de continuación en este nodo.
            e_cont = ev.cache.get(x) if ev is not None else None
            if e_cont is not None:
                rec.update({
                    "success_continuacion": bool(e_cont["success"]),
                    "nfev_continuacion": int(e_cont["nfev"]),
                    "optimality_continuacion": float(e_cont["optimality"]),
                })
            if f_ind is not None:
                rec.update({
                    "rss_independiente": float(f_ind["rss"]),
                    "success_independiente": bool(f_ind["success"]),
                    "nfev_independiente": int(f_ind["nfev"]),
                    "optimality_independiente": float(f_ind["optimality"]),
                })
            verificacion.append(rec)
            # R1.4: incorporar una solución independiente válida que mejore el
            # RSS del nodo, para que el bloque #3 detecte la mejora y active el
            # reinicio conjunto.
            if f_ind is not None and (e_cont is None or f_ind["rss"] < e_cont["rss"]):
                ev.cache[x] = {
                    "theta": f_ind["theta"], "rss": float(f_ind["rss"]),
                    "q": float(f_ind["rss"]) / ev.rss_min,
                    "success": bool(f_ind["success"]), "nfev": int(f_ind["nfev"]),
                    "optimality": float(f_ind["optimality"]),
                }
                muestras[x] = ev.cache[x]["q"]

    # 3. revisar el óptimo conjunto si una evaluación perfilada mejora el RSS
    reinicio_conjunto: Optional[Dict[str, Any]] = None
    reinicio_inconsistente = False
    if q_rel_fn is None and ev.cache:
        x_best, e_best = min(ev.cache.items(), key=lambda kv: kv[1]["rss"])
        theta_best = e_best["theta"]
        rss_best = e_best["rss"]
        if rss_best < rss_min * (1.0 - 1e-6):
            rss_min_old = rss_min
            # reiniciar efectivamente la optimización conjunta desde la solución
            # perfilada que mejoró el RSS (R1.2)
            joint_r = fit_an(ds, fijar=None, inits=[theta_best], tol=tol_ref)
            if joint_r is not None and joint_r["rss"] < rss_best:
                reinicio_conjunto = {
                    "x_perfilado": float(x_best), "rss_perfilado": float(rss_best),
                    "rss_reiniciado": float(joint_r["rss"]),
                    "x_reiniciado": float(joint_r["theta"][PARAM_IDX[param]]),
                }
                rss_min = float(joint_r["rss"])
                x_opt = float(joint_r["theta"][PARAM_IDX[param]])
            else:
                reinicio_conjunto = {
                    "x_perfilado": float(x_best), "rss_perfilado": float(rss_best),
                    "rss_reiniciado": None, "x_reiniciado": None,
                }
                reinicio_inconsistente = True
                rss_min = float(rss_best)
                x_opt = float(x_best)
            ev.rss_min = rss_min
            # R1.4: incluir el óptimo (posiblemente actualizado) en la malla.
            if x_opt not in muestras:
                muestras[x_opt] = q_at(x_opt)
            for x in ev.cache:
                e = ev.cache[x]
                ev.cache[x] = {
                    "theta": e["theta"], "rss": e["rss"], "q": e["rss"] / rss_min,
                    "success": e["success"], "nfev": e["nfev"],
                    "optimality": e["optimality"],
                }
            for x in muestras:
                if x in ev.cache:
                    muestras[x] = ev.cache[x]["q"]
            # R1.4: renormalizar la verificación independiente al nuevo RSS.
            factor = rss_min_old / rss_min
            for rec in verificacion:
                if rec["Q_rel_continuacion"] is not None:
                    rec["Q_rel_continuacion"] = float(rec["Q_rel_continuacion"] * factor)
                if rec["Q_rel_independiente"] is not None:
                    rec["Q_rel_independiente"] = float(rec["Q_rel_independiente"] * factor)
                if rec["discrepancia"] is not None:
                    rec["discrepancia"] = float(rec["discrepancia"] * factor)

    # 4. malla ordenada (NaN = evaluación fallida) y análisis puro
    xs = np.array(sorted(muestras.keys()), dtype=np.float64)
    qs = np.array([muestras[x] if muestras[x] is not None else np.nan for x in xs])
    analisis = _cruces_componentes(xs, qs, lo, hi, umbral=QREL_UMBRAL, q_fn=q_at)
    raices = analisis["raices"]
    tangenciales = analisis["tangenciales"]

    # 5. cruces con Q_rel, residuo del umbral y convergencia del ajuste extremo
    cruces: List[Dict[str, Any]] = []
    for r in raices:
        qr = q_at(r)
        cruce = {
            "parametro": param, "raiz": float(r),
            "Q_rel": float(qr) if qr is not None else None,
            "residuo_umbral": float(qr - QREL_UMBRAL) if qr is not None else None,
        }
        # R1.3: registrar la convergencia del ajuste utilizado en el extremo.
        if q_rel_fn is None and ev is not None:
            e = ev.cache.get(r)
            if e is not None:
                cruce.update({
                    "success": bool(e["success"]),
                    "nfev": int(e["nfev"]),
                    "optimality": float(e["optimality"]),
                })
        cruces.append(cruce)

    # 6. componente principal (el que contiene el óptimo) y acreditación del ancho
    principal = None
    principal_detalle: Optional[Dict[str, Any]] = None
    for (a, b), det in zip(analisis["componentes"], analisis["componentes_detalle"]):
        if a - 1e-12 <= x_opt <= b + 1e-12:
            principal = [a, b]
            principal_detalle = det
            break
    W_10 = float(principal[1] - principal[0]) if principal is not None else None
    # R1.1: un extremo sin refinar (borde pegado a un fallo o refinación fallida)
    # no determina un ancho acreditado.
    ancho_acreditado = bool(
        principal_detalle is not None
        and principal_detalle["a_estado"] in ("limite", "nodo_exacto", "refinado")
        and principal_detalle["b_estado"] in ("limite", "nodo_exacto", "refinado")
        and not reinicio_inconsistente
    )

    return {
        "optimo": x_opt, "rss_min": rss_min,
        "intervalo": principal, "W_10": W_10,
        "ancho_acreditado": ancho_acreditado,
        "cruces": cruces, "tangenciales": tangenciales,
        "componentes": analisis["componentes"],
        "minimos_secundarios": minimos_secundarios,
        "contactos_limite": analisis["contactos_limite"],
        "verificacion_independiente": verificacion,
        "cambios_rama": cambios_rama,
        "cruces_sin_cerrar": analisis["cruces_sin_cerrar"],
        "reinicio_conjunto": reinicio_conjunto,
        "dominio": [float(lo), float(hi)],
        "grid_x": xs.tolist(), "grid_q": qs.tolist(),
    }


# ---------------------------------------------------------------------------
# Perfil térmico discreto
# ---------------------------------------------------------------------------

def perfil_tc_discreto(
    ds: Dict[str, Any],
    tc_grid: Optional[Sequence[float]] = None,
    sigma_by_iso: Optional[Sequence[float]] = None,
    tol: float = TOL_HISTORICO,
) -> Dict[str, Any]:
    """Perfil térmico discreto J_AN(Tc): minimiza RSS por nodo Tc (grilla).

    Reproduce `correr_perfil_an_1d`: tres inicializaciones fijas por nodo y
    continuación ascendente/descendente; selección del mínimo de las dos
    direcciones y las inicializaciones independientes. Además:

    - conserva **cada** intento individual de ajuste: las tres inicializaciones
      fijas por nodo y cada continuación ascendente/descendente **antes** del
      mínimo (incluidos los fallos), con origen, índice de inicio, parámetros
      iniciales/finales, éxito, RSS e indicador de selección (`candidatos`);
    - guarda el ajuste **ponderado por ruido** por nodo (chi2_red = chi2/(n−4))
      con sus parámetros ponderados, y el ajuste **ordinario** (RSS) por nodo;
    - marca el mínimo en borde y devuelve β̂, γ̂, RMSE y fracción convergida.
    """
    if tc_grid is None:
        tc_grid = [19.0 + 0.25 * k for k in range(49)]  # 19.00..31.00
    tc_grid = [float(t) for t in tc_grid]
    tcs = np.asarray(tc_grid, dtype=np.float64)
    n_pts = ds["n_pts"]

    # sigma por isoterma (empírico sobre las isotermas filtradas, salvo override)
    if sigma_by_iso is None:
        s = [_empirical_second_diff_noise(i["H_Oe"], i["M"]) for i in ds["isos"]]
        pos = [x for x in s if x > 0.0]
        med = float(np.median(pos)) if pos else 1e-6
        sigma_by_iso = [x if x > 0.0 else med for x in s]
    sig_pt = np.concatenate([np.full(len(i["M"]), float(sg)) for i, sg in zip(ds["isos"], sigma_by_iso)])
    ds_w = dict(ds)
    ds_w["w"] = 1.0 / sig_pt

    fixed_cache: Dict[int, List[Dict[str, Any]]] = {}
    candidatos: List[Dict[str, Any]] = []

    def _theta_bg(f):
        """(beta, gamma, a, b) desde el theta de un ajuste."""
        return (float(f["theta"][IDX_BETA]), float(f["theta"][IDX_GAMMA]),
                float(math.exp(f["theta"][IDX_LOGA])), float(math.exp(f["theta"][IDX_LOGB])))

    def _registrar(origen: str, k: int, indice_inicio, init: np.ndarray, f):
        """Conserva un candidato individual (éxito o fallo) antes de la selección.

        Registra cada `fit_an` (las tres inicializaciones fijas por nodo y cada
        continuación ascendente/descendente) **antes** del mínimo, incluidos los
        fallos (``f is None``). El criterio científico de selección no cambia:
        ``best_f``/``best_b``/``best`` se computan exactamente igual que antes.
        """
        cand_id = len(candidatos)
        rec = {
            "Tc": float(tcs[k]), "origen": origen,
            "indice_inicio": None if indice_inicio is None else int(indice_inicio),
            "beta0": float(init[IDX_BETA]), "gamma0": float(init[IDX_GAMMA]),
            "a0": float(math.exp(init[IDX_LOGA])), "b0": float(math.exp(init[IDX_LOGB])),
            "Tc0": float(tcs[k]),
            "seleccion": [],
        }
        if f is None:
            rec.update({"beta": None, "gamma": None, "a": None, "b": None,
                        "rss": None, "rss_unw": None, "success": None,
                        "nfev": None, "optimality": None, "fallo": True})
        else:
            f["_cand_id"] = cand_id
            beta, gamma, a, b = _theta_bg(f)
            rec.update({"beta": beta, "gamma": gamma, "a": a, "b": b,
                        "rss": f["rss"], "rss_unw": f["rss_unw"],
                        "success": bool(f["success"]), "nfev": int(f["nfev"]),
                        "optimality": float(f["optimality"]), "fallo": False})
        candidatos.append(rec)
        return f

    def _fixed(k):
        if k not in fixed_cache:
            fixed_cache[k] = []
            for i, init in enumerate(calibrar_inits(ds, tc_libre=False)):
                init_full = np.asarray(init, dtype=np.float64).copy()
                init_full[PARAM_IDX["Tc"]] = float(tcs[k])
                f = fit_an(ds, fijar="Tc", valor=tcs[k], inits=[init], tol=tol)
                _registrar("fijo", k, i, init_full, f)
                if f is not None:
                    fixed_cache[k].append(f)
        return list(fixed_cache[k])

    # continuación ascendente
    best_f: List[Dict[str, Any]] = []
    for k, tc in enumerate(tcs):
        cand = _fixed(k)
        if best_f and best_f[-1] is not None:
            init = best_f[-1]["theta"]
            f = fit_an(ds, fijar="Tc", valor=tc, inits=[init], tol=tol)
            _registrar("asc", k, k - 1, init, f)
            if f is not None:
                cand.append(f)
        best_f.append(min(cand, key=lambda d: d["rss"]) if cand else None)

    # continuación descendente
    best_b: List[Optional[Dict[str, Any]]] = [None] * len(tcs)
    for k in range(len(tcs) - 1, -1, -1):
        cand = _fixed(k)
        if k + 1 < len(tcs) and best_b[k + 1] is not None:
            init = best_b[k + 1]["theta"]
            f = fit_an(ds, fijar="Tc", valor=tcs[k], inits=[init], tol=tol)
            _registrar("desc", k, k + 1, init, f)
            if f is not None:
                cand.append(f)
        best_b[k] = min(cand, key=lambda d: d["rss"]) if cand else None

    def _marcar(fit, rol: str) -> None:
        """Marca el candidato seleccionado para un rol (asc/desc/global)."""
        if fit is not None and "_cand_id" in fit:
            rec = candidatos[fit["_cand_id"]]
            if rol not in rec["seleccion"]:
                rec["seleccion"].append(rol)

    for k in range(len(tcs)):
        _marcar(best_f[k], "asc")
        _marcar(best_b[k], "desc")

    nodos = []
    for k, tc in enumerate(tcs):
        cand = [d for d in (best_f[k], best_b[k]) if d is not None]
        if not cand:
            nodos.append(None)
            continue
        best = min(cand, key=lambda d: d["rss"])
        _marcar(best, "global")
        wfit = fit_an(ds_w, fijar="Tc", valor=tc, inits=[best["theta"]], tol=tol)
        chi2 = wfit["rss"] if wfit is not None else float("inf")
        beta, gamma, a, b = _theta_bg(best)
        nodo = {
            "Tc": float(tc), "rss": best["rss"], "rss_unw": best["rss_unw"],
            "beta": beta, "gamma": gamma, "a": a, "b": b,
            "success": best["success"], "chi2": float(chi2),
            "chi2_red": float(chi2 / (n_pts - 4)),
        }
        if wfit is not None:
            bw, gw, aw, bw_ = _theta_bg(wfit)
            nodo.update({"beta_w": bw, "gamma_w": gw, "a_w": aw, "b_w": bw_})
        else:
            nodo.update({"beta_w": None, "gamma_w": None, "a_w": None, "b_w": None})
        # candidato de cada continuación
        if best_f[k] is not None:
            bf, gf, af, bf_ = _theta_bg(best_f[k])
            nodo.update({"rss_asc": best_f[k]["rss"], "beta_asc": bf, "gamma_asc": gf})
        else:
            nodo.update({"rss_asc": None, "beta_asc": None, "gamma_asc": None})
        if best_b[k] is not None:
            bb, gb, ab, bb_ = _theta_bg(best_b[k])
            nodo.update({"rss_desc": best_b[k]["rss"], "beta_desc": bb, "gamma_desc": gb})
        else:
            nodo.update({"rss_desc": None, "beta_desc": None, "gamma_desc": None})
        nodos.append(nodo)

    rss = np.array([n["rss"] if n else float("inf") for n in nodos], dtype=np.float64)
    i = int(np.argmin(rss))
    q = rss / rss[i]
    chi2_red = np.array([n["chi2_red"] if n else float("inf") for n in nodos], dtype=np.float64)
    j = int(np.argmin(chi2_red))
    convergidos = sum(1 for n in nodos if n is not None)

    def _contig(thr):
        ok = q <= thr
        lo_k = i
        while lo_k - 1 >= 0 and ok[lo_k - 1]:
            lo_k -= 1
        hi_k = i
        while hi_k + 1 < len(q) and ok[hi_k + 1]:
            hi_k += 1
        return lo_k, hi_k

    lo10, hi10 = _contig(1.10)
    W_10 = float(tcs[hi10] - tcs[lo10])
    borde = bool(i == 0 or i == len(nodos) - 1)
    nodo_i = nodos[i]

    return {
        "nodos": nodos, "Tc_hat": float(tcs[i]), "W_10": W_10,
        "minimo_en_borde": borde, "rss_min": float(rss[i]),
        "rmse_min": float(math.sqrt(rss[i] / n_pts)) if nodo_i else None,
        "beta_hat": nodo_i["beta"] if nodo_i else None,
        "gamma_hat": nodo_i["gamma"] if nodo_i else None,
        "a_hat": nodo_i["a"] if nodo_i else None,
        "b_hat": nodo_i["b"] if nodo_i else None,
        "chi2_red_min": nodo_i["chi2_red"] if nodo_i else None,
        "chi2_red_ponderado_min": float(chi2_red[j]) if nodos[j] else None,
        "Tc_chi2_red_ponderado_min": float(tcs[j]),
        "n_iso": ds["n_iso"], "n_pts": n_pts,
        "frac_converged": float(convergidos / len(tcs)) if tcs.size else 0.0,
        "q": q.tolist(),
        "candidatos": candidatos,
    }


# ---------------------------------------------------------------------------
# Control S1 (generador real, N=0, configuración sintética histórica)
# ---------------------------------------------------------------------------

def generar_s1(
    isos_hc: Sequence[Dict[str, Any]],
    N_demag: float = 1.0 / 3.0,
    rho: Optional[float] = None,
    seed: int = 202612061,
) -> List[Dict[str, Any]]:
    """Control S1: verdad V-A, grilla G-exp, ruido semilla 202612061.

    Reproduce la receta de V5 (§9.4) y del control histórico: calibración V-A
    sobre máximos del archivo completo H∥c, campo interno experimental para N,
    M_AN sobre coordenadas internas, ruido de toda la isoterma original con
    `default_rng(seed)` antes del filtrado, correspondencia
    observación-observación y filtrado posterior por ventana.

    Con N=1/3 reproduce la tabla principal de §10.4; con N=0 reproduce la
    configuración sintética histórica.
    """
    h_max = max(float(np.max(iso["H_Oe"])) for iso in isos_hc)
    m_max = max(float(np.max(np.abs(iso["M"]))) for iso in isos_hc)
    a, b = an_calibration(0.257, 0.864, h_max, m_max)
    noise_by_T = {iso["T_K"]: _empirical_second_diff_noise(iso["H_Oe"], iso["M"]) for iso in isos_hc}
    rng = np.random.default_rng(int(seed))
    synth = []
    for iso in isos_hc:
        T = float(iso["T_K"])
        H_a = np.asarray(iso["H_Oe"], dtype=np.float64)
        M_a = np.asarray(iso["M"], dtype=np.float64)
        H_int = compute_internal_field_cgs(H_a, M_a, N_demag, rho)
        M_AN = solve_an_vec(np.full(len(H_a), T), H_int, 24.0, 0.257, 0.864, a, b)
        sig = float(noise_by_T.get(T, 0.0))
        noise = rng.normal(0.0, sig, size=len(M_a)) if sig > 0.0 else np.zeros_like(M_a)
        order = np.lexsort((M_AN + noise, H_int))
        entrada = {"T_K": T, "H_Oe": H_int[order], "M": (M_AN + noise)[order]}
        if "linea" in iso:
            L = np.asarray(iso["linea"], dtype=np.int64)
            entrada["linea"] = L[order]
        synth.append(entrada)
    synth.sort(key=lambda d: d["T_K"])
    return synth


def generar_s0(
    isos_hc: Sequence[Dict[str, Any]],
    N_demag: float = 1.0 / 3.0,
    rho: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Control S0 exacto: verdad V-A (0.257, 0.864, Tc=24) sin ruido.

    Misma receta que `generar_s1` (§9.4) pero sin el término de ruido: calibración
    V-A sobre los máximos del archivo completo H∥c, campo interno experimental para
    N, M_AN sobre coordenadas internas y reordenamiento por campo interno. Se usa
    como control determinista de recuperación (sin realización de ruido).
    """
    h_max = max(float(np.max(iso["H_Oe"])) for iso in isos_hc)
    m_max = max(float(np.max(np.abs(iso["M"]))) for iso in isos_hc)
    a, b = an_calibration(0.257, 0.864, h_max, m_max)
    synth = []
    for iso in isos_hc:
        T = float(iso["T_K"])
        H_a = np.asarray(iso["H_Oe"], dtype=np.float64)
        M_a = np.asarray(iso["M"], dtype=np.float64)
        H_int = compute_internal_field_cgs(H_a, M_a, N_demag, rho)
        M_AN = solve_an_vec(np.full(len(H_a), T), H_int, 24.0, 0.257, 0.864, a, b)
        order = np.lexsort((M_AN, H_int))
        entrada = {"T_K": T, "H_Oe": H_int[order], "M": M_AN[order]}
        if "linea" in iso:
            L = np.asarray(iso["linea"], dtype=np.int64)
            entrada["linea"] = L[order]
        synth.append(entrada)
    synth.sort(key=lambda d: d["T_K"])
    return synth


# ---------------------------------------------------------------------------
# Residuos firmados y tabla de dominio (V6)
# ---------------------------------------------------------------------------

def residuos_signed(ds: Dict[str, Any], Tc: float, beta: float, gamma: float, a: float, b: float
                    ) -> List[Dict[str, Any]]:
    """Residuos firmados r_i = M_exp − M_AN por punto, en el óptimo térmico Tc."""
    rows: List[Dict[str, Any]] = []
    for iso in ds["isos"]:
        T = np.full(len(iso["M"]), float(iso["T_K"]))
        M_AN = solve_an_vec(T, iso["H_Oe"], Tc, beta, gamma, a, b)
        r = np.asarray(iso["M"], dtype=np.float64) - M_AN
        for i in range(len(r)):
            rows.append({"T_K": float(iso["T_K"]), "H_Oe": float(iso["H_Oe"][i]),
                         "M_exp": float(iso["M"][i]), "M_AN": float(M_AN[i]),
                         "residuo": float(r[i])})
    return rows


def dominio_por_isoterma(isos_f: List[Dict[str, Any]], orient: str, tname: str, N: float,
                         wname: str, M_ref: float) -> List[Dict[str, Any]]:
    """Tabla de dominio por isoterma (réplica de ``cond03_3_tabla_dominio.csv``)."""
    rows: List[Dict[str, Any]] = []
    for iso in isos_f:
        M = np.asarray(iso["M"], dtype=np.float64)
        t_abs = abs((float(iso["T_K"]) - 24.0) / 24.0)
        rows.append({
            "orientacion": orient, "ventana_T": tname, "N": N, "ventana_H": wname,
            "T_K": float(iso["T_K"]), "t_abs": float(t_abs),
            "M_min_emu_g": float(np.min(M)), "M_max_emu_g": float(np.max(M)),
            "M_min_Msat": float(np.min(M) / M_ref), "M_max_Msat": float(np.max(M) / M_ref),
            "n_pts": int(len(M)),
        })
    return rows


# ---------------------------------------------------------------------------
# Orquestador V6 completo
# ---------------------------------------------------------------------------

def v6_completo(isos_hc, rho, N_demag=1.0 / 3.0) -> Dict[str, Any]:
    """Ejecuta el bloque V6 completo y devuelve el resultado estructurado.

    - Perfiles continuos β y γ (experimento N=1/3 y control S1 N=1/3), dos
      ventanas de campo, con exploración completa (componentes, mínimos
      secundarios, contactos con límites).
    - Óptimos conjuntos por punto y por isoterma (experimento).
    - **20 configuraciones térmicas históricas** (Hc y Hab × N=0 y 1/3 × dos
      ventanas térmicas × dos ventanas de campo; S0 y S1 N=0), con candidatos de
      ambas continuaciones, parámetros ordinarios y ponderados, mínimos de borde
      y residuos firmados en el óptimo.
    - Tabla de dominio por isoterma (réplica de ``cond03_3_tabla_dominio.csv``).
    """
    from . import _isotermas as IV
    isos_ab, _ = IV.load_isotherms(IV.ISO_CSV, cols=(4, 5, 6))
    H_WIN = [("20-40", 20000.0), ("30-40", 30000.0)]
    T_WIN = [("10-38", 10.0, 38.0), ("15.5-32.5", 15.5, 32.5)]
    N_VALS = [0.0, 1.0 / 3.0]

    M_ref_c = max(float(np.max(np.abs(iso["M"]))) for iso in isos_hc)
    M_ref_ab = max(float(np.max(np.abs(iso["M"]))) for iso in isos_ab)

    s1 = generar_s1(isos_hc, N_demag, rho)            # N=1/3 (tabla principal)
    s1_n0 = generar_s1(isos_hc, 0.0, None)            # N=0 (configuración histórica)
    s0_n0 = generar_s0(isos_hc, 0.0, None)            # S0 N=0
    noise_by_T = {iso["T_K"]: _empirical_second_diff_noise(iso["H_Oe"], iso["M"]) for iso in isos_hc}

    perfiles = {}       # continuos
    ponderaciones = {}  # óptimos por punto/isoterma
    termicos = {}       # discretos
    residuos_firmados: List[Dict[str, Any]] = []
    tabla_dominio: List[Dict[str, Any]] = []

    for nombre, hmin in H_WIN:
        ds_exp = build_dataset(isos_hc, N_demag, rho, 10.0, 38.0, hmin)
        ds_s1 = build_dataset(s1, 0.0, None, 10.0, 38.0, hmin)
        perfiles[nombre] = {
            "experimento": {
                "gamma": perfil_continuo(ds_exp, "gamma", 0.45, 1.35),
                "beta": perfil_continuo(ds_exp, "beta", 0.31, 0.40),
            },
            "S1": {
                "gamma": perfil_continuo(ds_s1, "gamma", 0.80, 0.95),
                "beta": perfil_continuo(ds_s1, "beta", 0.24, 0.28),
            },
        }
        # óptimos conjuntos (punto e isoterma)
        for ponderacion in ("punto", "iso"):
            dsp = build_dataset(isos_hc, N_demag, rho, 10.0, 38.0, hmin, ponderacion=ponderacion)
            j = fit_an(dsp, fijar=None, tol=TOL_REFINADO)
            ponderaciones.setdefault(nombre, {})[ponderacion] = {
                "Tc": float(j["theta"][IDX_TC]), "beta": float(j["theta"][IDX_BETA]),
                "gamma": float(j["theta"][IDX_GAMMA]),
                "a": float(math.exp(j["theta"][IDX_LOGA])), "b": float(math.exp(j["theta"][IDX_LOGB])),
                "rss": j["rss"],
            }

    # 20 configuraciones térmicas históricas (experimento Hc/Hab, 8 + 8)
    for orient, isos, M_ref in (("Hc", isos_hc, M_ref_c), ("Hab", isos_ab, M_ref_ab)):
        for tname, tmin, tmax in T_WIN:
            for N in N_VALS:
                rho_use = rho if N > 0.0 else None
                for wname, hmin in H_WIN:
                    ds = build_dataset(isos, N, rho_use, tmin, tmax, hmin)
                    key = f"{orient}/{tname}/N={N:.6f}/{wname}"
                    p = perfil_tc_discreto(ds)
                    termicos[key] = p
                    if p["Tc_hat"] is not None:
                        for r_ in residuos_signed(ds, p["Tc_hat"], p["beta_hat"],
                                                  p["gamma_hat"], p["a_hat"], p["b_hat"]):
                            residuos_firmados.append({"perfil": key, "Tc_opt": p["Tc_hat"], **r_})
                    tabla_dominio.extend(dominio_por_isoterma(ds["isos"], orient, tname, N, wname, M_ref))

    # S0 y S1 N=0 (10–38 K): 2 + 2
    for datos, synth in (("S0", s0_n0), ("S1", s1_n0)):
        for wname, hmin in H_WIN:
            ds = build_dataset(synth, 0.0, None, 10.0, 38.0, hmin)
            key = f"Synt/{datos}/10-38/N=0.000000/{wname}"
            sigma = [noise_by_T[i["T_K"]] for i in ds["isos"]]
            p = perfil_tc_discreto(ds, sigma_by_iso=sigma)
            termicos[key] = p
            if p["Tc_hat"] is not None:
                for r_ in residuos_signed(ds, p["Tc_hat"], p["beta_hat"],
                                          p["gamma_hat"], p["a_hat"], p["b_hat"]):
                    residuos_firmados.append({"perfil": key, "Tc_opt": p["Tc_hat"], **r_})

    return {
        "perfiles_continuos": perfiles,
        "ponderaciones": ponderaciones,
        "perfiles_termicos": termicos,
        "residuos_signed": residuos_firmados,
        "tabla_dominio": tabla_dominio,
        "n_iso_exp": {wn: build_dataset(isos_hc, N_demag, rho, 10.0, 38.0, hm)["n_iso"]
                      for wn, hm in H_WIN},
    }
