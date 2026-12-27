# -*- coding: utf-8 -*-
"""Predicción autoconsistente desde el campo aplicado.

Tres evaluaciones sobre la matriz de V5:
    historica       Partición, ajuste y predictor originales.
    reevaluacion    Mismas filas y parámetros, predictor implícito.
    prospectiva     Partición por Ha y ajuste implícito en entrenamiento.

Unidades CGS. Residuo = M observada - M predicha.
La diferencia térmica se define como libre menos fijo.

El remuestreo por bloque de adquisición conserva los ajustes y las
predicciones. Sus intervalos son condicionales al entrenamiento y a la
realización de los controles. No representan incertidumbre entre campañas.

La salida por fila se comprime mediante gzip determinista.
"""

from __future__ import annotations

import csv
import gzip
import io
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import _bloques as B
from . import _comun as C
from . import _isotermas as IV
from . import _perfiles as P


DATOS = C.OUTPUT_DIR / "datos"
V5 = DATOS / "v5"
SALIDA = DATOS / "aplicado"

VENTANAS = (
    ("10-38", 10.0, 38.0),
    ("15.5-32.5", 15.5, 32.5),
)
DIRECCIONES = (("A_to_B", "A", "B"), ("B_to_A", "B", "A"))
FACTORES = (0.0, 1.0 / 3.0)
TRATAMIENTOS = (24.0, None)
DATOS_TIPOS = ("experimento", "S0", "S1")
EVALUACIONES = ("historica", "reevaluacion", "prospectiva")

BETA_TRUE = 0.257
GAMMA_TRUE = 0.864
TC_TRUE = 24.0
SEMILLA_S1 = 202612061
SEMILLA_BOOT = 20261217
N_BOOT = 10000
ALFA = 0.05

EPS = np.finfo(np.float64).eps
TOL_CIERRE = 2.0e-10
MAX_ITER_RAIZ = 100

PARAMETROS = ("beta", "gamma", "a", "b", "Tc")
CLAVE = ("evaluacion", "datos", "N", "ventana_T", "direccion", "Tc_fijo")


def _exigir(condicion, mensaje):
    if not condicion:
        raise ValueError(mensaje)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for bloque in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloque)
    return h.hexdigest()


def _leer(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def _escribir(path, filas, columnas=None):
    filas = list(filas)
    if columnas is None:
        columnas = list(dict.fromkeys(k for fila in filas for k in fila))
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columnas, lineterminator="\n")
        w.writeheader()
        w.writerows(filas)


def _numero(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _theta(param):
    return np.array(
        [
            float(param["beta"]),
            float(param["gamma"]),
            math.log(float(param["a"])),
            math.log(float(param["b"])),
            float(param["Tc"]),
        ],
        dtype=np.float64,
    )


def _param(theta):
    return {
        "beta": float(theta[0]),
        "gamma": float(theta[1]),
        "a": math.exp(float(theta[2])),
        "b": math.exp(float(theta[3])),
        "Tc": float(theta[4]),
    }


def _coeficientes(theta):
    beta, gamma, loga, logb, tc = map(float, theta)
    _exigir(
        np.all(np.isfinite(theta)) and beta > 0 and gamma > 0 and tc > 0,
        "Parámetros AN no físicos",
    )
    return beta, gamma, math.exp(loga), math.exp(logb), tc


def _k(N, rho):
    N, rho = float(N), float(rho)
    _exigir(
        math.isfinite(N) and math.isfinite(rho) and N >= 0 and rho > 0,
        "Constantes desmagnetizantes no válidas",
    )
    return 4.0 * math.pi * rho * N


def _terminos(m, T, Ha, theta, k):
    beta, gamma, a, b, tc = _coeficientes(theta)
    p, q = 1.0 / beta, 1.0 / gamma
    at = a * (T - tc) / tc
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        u = Ha / m - k
        bm = b * np.power(m, p)
        uq = np.power(u, q)
        F = at + bm - uq
        Fm = (p * bm + q * (Ha / m) * np.power(u, q - 1.0)) / m
        escala = np.maximum(1.0, np.abs(at) + bm + uq)
    return F, Fm, escala, at, bm, u, uq


def resolver(T, Ha, theta, k):
    """Raíz física vectorizada. Devuelve m, estado, F y cierre relativo.

    No recibe magnetización observada. Para k>0 el límite superior
    abierto es Ha/k y F(0+)=-infinito. La igualdad en el extremo
    superior no constituye una raíz física.
    """
    T, Ha = np.broadcast_arrays(
        np.asarray(T, dtype=np.float64), np.asarray(Ha, dtype=np.float64)
    )
    forma = T.shape
    T, Ha = T.ravel(), Ha.ravel()
    k = float(k)
    _exigir(math.isfinite(k) and k >= 0.0, "k no válido")
    beta, gamma, a, b, tc = _coeficientes(theta)
    p, q = 1.0 / beta, 1.0 / gamma

    m = np.full(T.size, np.nan)
    estado = np.full(T.size, "entrada_no_valida", dtype="<U32")
    valido = np.isfinite(T) & np.isfinite(Ha) & (Ha > 0.0)
    idx = np.flatnonzero(valido)

    if idx.size and k == 0.0:
        m[idx] = C.solve_an_vec(T[idx], Ha[idx], tc, beta, gamma, a, b)
        estado[idx] = "ok"

    elif idx.size:
        t, h = T[idx], Ha[idx]
        at = a * (t - tc) / tc
        extremo = h / k
        with np.errstate(over="ignore", invalid="ignore"):
            limite = at + b * np.power(extremo, p)

        existe = limite > 0.0
        estado[idx[~existe]] = "sin_raiz_fisica"
        idx = idx[existe]
        h, at, extremo = h[existe], at[existe], extremo[existe]

        if idx.size:
            lo = np.zeros_like(h)
            hi = extremo.copy()

            # Escala del balance a temperatura crítica y cota inferior
            # espontánea. La iteración siempre conserva el intervalo.
            with np.errstate(over="ignore", invalid="ignore"):
                critica = np.exp((q * np.log(h) - math.log(b)) / (p + q))
                espontanea = np.power(np.maximum(-at / b, 0.0), beta)
                x = np.maximum(critica, espontanea)
            x = np.minimum(x, 0.9 * hi)
            x = np.where((x > lo) & (x < hi), x, 0.5 * hi)
            activos = np.arange(idx.size)
            estado[idx] = "no_convergente"

            for _ in range(MAX_ITER_RAIZ):
                if not activos.size:
                    break
                j = activos
                xx, hh = x[j], h[j]
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    u = hh / xx - k
                    bm = b * np.power(xx, p)
                    uq = np.power(u, q)
                    f = at[j] + bm - uq
                    fm = (p * bm + q * (hh / xx) * np.power(u, q - 1.0)) / xx
                    escala = np.maximum(1.0, np.abs(at[j]) + bm + uq)
                    paso = f / fm

                terminado = (
                    np.isfinite(f)
                    & np.isfinite(fm)
                    & (fm > 0.0)
                    & (u > 0.0)
                    & (np.abs(f) <= 32.0 * EPS * escala)
                )
                if np.any(terminado):
                    jj = j[terminado]
                    m[idx[jj]] = x[jj]
                    estado[idx[jj]] = "ok"

                seguir = ~terminado
                j = j[seguir]
                if not j.size:
                    break

                ff, pp = f[seguir], paso[seguir]
                positivo = (ff > 0.0) | np.isposinf(ff)
                negativo = (ff <= 0.0) | np.isneginf(ff)
                hi[j[positivo]] = x[j[positivo]]
                lo[j[negativo]] = x[j[negativo]]

                nuevo = x[j] - pp
                medio = lo[j] + 0.5 * (hi[j] - lo[j])
                protegido = (
                    np.isfinite(nuevo)
                    & (nuevo > lo[j])
                    & (nuevo < hi[j])
                    & (nuevo < extremo[j])
                    & (nuevo != x[j])
                )
                nuevo = np.where(protegido, nuevo, medio)
                agotado = (
                    (nuevo <= lo[j])
                    | (nuevo >= hi[j])
                    | (nuevo == x[j])
                )
                if np.any(agotado):
                    jj = j[agotado]
                    m[idx[jj]] = x[jj]
                    estado[idx[jj]] = "precision_limite"
                activos = j[~agotado]
                x[activos] = nuevo[~agotado]

            pendientes = estado[idx] == "no_convergente"
            m[idx[pendientes]] = x[pendientes]

    F, Fm, escala, _, _, u, _ = _terminos(m, T, Ha, theta, k)
    with np.errstate(invalid="ignore", divide="ignore"):
        cierre = np.abs(F) / escala

    calculado = np.isin(estado, ("ok", "precision_limite", "no_convergente"))
    fisico = (
        np.isfinite(m)
        & (m > 0.0)
        & np.isfinite(u)
        & (u > 0.0)
        & np.isfinite(Fm)
        & (Fm > 0.0)
        & ((Ha - k * m) > 0.0)
    )
    bueno = calculado & fisico & np.isfinite(cierre) & (cierre <= TOL_CIERRE)
    estado[bueno] = "ok"
    estado[calculado & ~fisico] = "fuera_dominio"
    estado[calculado & fisico & ~bueno] = "cierre_insuficiente"
    m[estado != "ok"] = np.nan

    return tuple(z.reshape(forma) for z in (m, estado, F, cierre))


def predecir(T, Ha, theta, k):
    """Predicción sin acceso a la respuesta experimental."""
    return resolver(T, Ha, theta, k)[0]


class _RaizInvalida(FloatingPointError):
    def __init__(self, estados):
        nombres, cantidades = np.unique(estados[estados != "ok"], return_counts=True)
        self.detalle = {str(s): int(n) for s, n in zip(nombres, cantidades)}
        super().__init__(json.dumps(self.detalle, sort_keys=True))


def residual_jac_aplicado(theta, T, Ha, M, k):
    """r=M-m y dr/dtheta=F_theta/F_m, con theta=(β,γ,log a,log b,Tc)."""
    T, Ha, M = np.broadcast_arrays(
        np.asarray(T, float), np.asarray(Ha, float), np.asarray(M, float)
    )
    T, Ha, M = T.ravel(), Ha.ravel(), M.ravel()
    m, estado, _, _ = resolver(T, Ha, theta, k)
    if np.any(estado != "ok"):
        raise _RaizInvalida(estado)

    beta, gamma, a, _, tc = _coeficientes(theta)
    _, fm, _, at, bm, u, uq = _terminos(m, T, Ha, theta, k)
    J = np.column_stack(
        (
            -bm * np.log(m) / beta**2,
            uq * np.log(u) / gamma**2,
            at,
            bm,
            -a * T / tc**2,
        )
    )
    J /= fm[:, None]
    r = M - m
    if not np.all(np.isfinite(J)) or not np.all(np.isfinite(r)):
        raise FloatingPointError("Residuo o jacobiano no finito")
    return r, J


def verificar_jacobiano(theta, T, Ha, M, k, eps=1.0e-6):
    """Contraste central independiente por columna, sin modificar el ajuste."""
    theta = np.asarray(theta, float)
    _, J = residual_jac_aplicado(theta, T, Ha, M, k)
    diferencias = np.empty_like(J)
    for j in range(theta.size):
        paso = float(eps) * max(1.0, abs(float(theta[j])))
        d = np.zeros_like(theta)
        d[j] = paso
        mp = predecir(T, Ha, theta + d, k).ravel()
        mm = predecir(T, Ha, theta - d, k).ravel()
        diferencias[:, j] = (mm - mp) / (2.0 * paso)
    _exigir(np.all(np.isfinite(diferencias)), "Diferencias finitas no físicas")
    err = np.abs(J - diferencias)
    escala = np.maximum(1.0, np.maximum(np.abs(J), np.abs(diferencias)))
    return {
        "max_abs": float(np.max(err)),
        "max_rel_escalado": float(np.max(err / escala)),
        "por_columna": {
            nombre: float(np.max(err[:, j] / escala[:, j]))
            for j, nombre in enumerate(("beta", "gamma", "log_a", "log_b", "Tc"))
        },
    }


def particionar(T, Ha, tmin, tmax):
    """Máscaras prospectivas. Ninguna operación depende de M."""
    T, Ha = np.broadcast_arrays(np.asarray(T, float), np.asarray(Ha, float))
    comun = np.isfinite(T) & np.isfinite(Ha) & (T >= tmin) & (T <= tmax)
    A = comun & (Ha >= 30000.0) & (Ha <= 40000.0)
    B_ = comun & (Ha >= 20000.0) & (Ha < 30000.0)
    _exigir(not np.any(A & B_), "Solapamiento de A y B")
    return {"A": A, "B": B_}


def _aplanar(isos):
    salida = defaultdict(list)
    for iso in isos:
        h = np.asarray(iso["H_Oe"], float)
        m = np.asarray(iso["M"], float)
        ids = np.asarray(iso["linea"], np.int64)
        _exigir(h.ndim == 1 and h.shape == m.shape == ids.shape, "Isoterma inválida")
        salida["T"].append(np.full(h.size, float(iso["T_K"])))
        salida["Ha"].append(h)
        salida["M"].append(m)
        salida["id"].append(ids)
        salida["bloque"].append(np.full(h.size, int(iso["bloque"]), np.int64))
    ds = {k: np.concatenate(v) for k, v in salida.items()}
    _exigir(np.unique(ds["id"]).size == ds["id"].size, "Identificador repetido")
    return ds


def _primarias(isos_hc):
    originales, _ = IV.load_isotherms_with_linea(IV.ISO_CSV, cols=(0, 1, 2))
    _exigir(_sha(IV.ISO_CSV) == IV.ISO_SHA, "SHA-256 primario inesperado")
    _exigir(len(originales) == len(isos_hc), "Número de isotermas distinto al primario")
    con_ids = []
    for fuente, entrada in zip(originales, isos_hc):
        _exigir(
            float(fuente["T_K"]) == float(entrada["T_K"])
            and np.array_equal(fuente["H_Oe"], entrada["H_Oe"]),
            "El orden, la temperatura o el campo difieren del archivo primario",
        )
        for campo in ("linea", "bloque"):
            if campo in entrada:
                _exigir(
                    np.array_equal(fuente[campo], entrada[campo]),
                    f"Identidad primaria incompatible en {campo}",
                )
        con_ids.append({**fuente, "M": np.asarray(entrada["M"], float)})
    return originales, _aplanar(originales), _aplanar(con_ids)


def _tomar(ds, idx):
    return {k: v[idx] for k, v in ds.items()}


def _orden(ds, mascara):
    idx = np.flatnonzero(mascara)
    # La identidad primaria deshace empates, independientemente de M.
    return idx[np.lexsort((ds["id"][idx], ds["Ha"][idx], ds["T"][idx]))]


def _comprobar_particion(train, test):
    a, b = train["id"], test["id"]
    _exigir(a.size and b.size, "Partición vacía")
    _exigir(np.unique(a).size == a.size and np.unique(b).size == b.size,
            "Identificadores repetidos en una partición")
    n = int(np.intersect1d(a, b).size)
    _exigir(n == 0, "Solapamiento de identificadores entre entrenamiento y prueba")
    return n


def _hash_ids(ids):
    return hashlib.sha256(np.sort(ids).astype("<i8").tobytes()).hexdigest()


def _clave_v5(fila):
    tc = fila["Tc_fijo"]
    return (
        fila["datos"], float(fila["N"]), fila["ventana_T"], fila["direccion"],
        None if tc in ("", "None") else float(tc),
    )


def _referencia_v5():
    rutas = {
        nombre: V5 / f"{nombre}.csv"
        for nombre in (
            "prediccion_bidireccional", "residuos_predictivos",
            "ajustes_por_inicio", "generacion_controles",
            "particiones", "ruido_por_isoterma",
        )
    }
    for ruta in rutas.values():
        _exigir(ruta.is_file(), f"Falta la referencia V5 generada: {ruta.name}")

    matriz, puntos, inicios = {}, defaultdict(list), defaultdict(list)
    for fila in _leer(rutas["prediccion_bidireccional"]):
        clave = _clave_v5(fila)
        _exigir(clave not in matriz, f"Configuración V5 repetida: {clave}")
        _exigir(fila["converged"] == "True", f"Referencia V5 no convergente: {clave}")
        matriz[clave] = fila

    for fila in _leer(rutas["residuos_predictivos"]):
        puntos[_clave_v5(fila)].append(
            (
                int(fila["obs_id"]), float(fila["isoterma_T"]),
                float(fila["H_int_Oe"]), float(fila["M_exp"]),
                float(fila["M_pred"]), float(fila["residuo"]),
            )
        )

    for fila in _leer(rutas["ajustes_por_inicio"]):
        inicios[_clave_v5(fila)].append(fila)

    esperadas = {
        (datos, N, ventana, direccion, tc)
        for datos in DATOS_TIPOS
        for N in FACTORES
        for ventana, _, _ in VENTANAS
        for direccion, _, _ in DIRECCIONES
        for tc in TRATAMIENTOS
    }
    _exigir(set(matriz) == set(puntos) == set(inicios) == esperadas,
            "Matriz V5 incompleta o inesperada")

    for clave, fila in matriz.items():
        registros = puntos[clave]
        _exigir(len(registros) == int(fila["n_test"]), f"n_test V5 distinto: {clave}")
        _exigir(len({r[0] for r in registros}) == len(registros),
                f"Identificadores V5 repetidos: {clave}")
        n0 = len(B.INITS_V5) * (1 if clave[-1] is not None
                                else 1 + len(B.TC_GRID_LIBRE))
        _exigir(len(inicios[clave]) == n0, f"Arranques V5 incompletos: {clave}")
        r = np.asarray([x[5] for x in registros])
        _exigir(
            np.isclose(np.sum(r * r), float(fila["rss"]), rtol=1e-12, atol=1e-24)
            and np.isclose(np.sqrt(np.mean(r * r)), float(fila["RMSE"]),
                           rtol=1e-12, atol=1e-15)
            and np.isclose(np.mean(r), float(fila["sesgo"]), rtol=1e-12, atol=1e-15),
            f"Métricas V5 incompatibles con sus residuos: {clave}",
        )

    return matriz, puntos, inicios, {p.name: _sha(p) for p in rutas.values()}


def _historicos(registros, primario, indice, k):
    idx = np.array([indice[r[0]] for r in registros], dtype=np.int64)
    ds = _tomar(primario, idx)
    arr = np.asarray([r[1:] for r in registros], dtype=float)
    _exigir(np.array_equal(ds["T"], arr[:, 0]), "Temperaturas V5 incompatibles")
    h_int = ds["Ha"] - k * ds["M"]
    _exigir(np.allclose(h_int, arr[:, 1], rtol=2e-15, atol=1e-10),
            "Campo interno V5 incompatible con la fila experimental primaria")
    _exigir(np.allclose(arr[:, 2] - arr[:, 3], arr[:, 4], rtol=1e-13, atol=1e-14),
            "Residuo V5 incompatible")
    return {
        **ds,
        "M": arr[:, 2],
        "H_v5": arr[:, 1],
        "pred_v5": arr[:, 3],
        "res_v5": arr[:, 4],
    }


def _inicios(train, tc_fijo):
    Hmax = float(np.max(train["Ha"]))
    Mmax = float(np.max(np.abs(train["M"])))
    _exigir(Hmax > 0.0 and Mmax > 0.0 and math.isfinite(Mmax),
            "Escalas de entrenamiento inválidas")
    tcs = [float(tc_fijo)] if tc_fijo is not None else [24.0, *B.TC_GRID_LIBRE]
    for beta, gamma in B.INITS_V5:
        a, b = C.an_calibration(beta, gamma, Hmax, Mmax)
        for tc in tcs:
            yield np.array([beta, gamma, math.log(a), math.log(b), tc], float)


class _Evaluador:
    """Comparte el cálculo de la raíz entre fun y jac de least_squares."""

    def __init__(self, train, k, tc_fijo):
        self.T = train["T"]
        self.Ha = train["Ha"]
        self.M = train["M"]
        self.k = k
        self.tc_fijo = tc_fijo
        self.x = None
        self.r = None
        self.J = None
        self.n_invalidas = 0
        self.fallos = defaultdict(int)

    def completo(self, x):
        return np.asarray(x, float) if self.tc_fijo is None else np.r_[x, self.tc_fijo]

    def evaluar(self, x):
        if self.x is not None and np.array_equal(self.x, x):
            return self.r, self.J
        theta = self.completo(x)
        try:
            r, J = residual_jac_aplicado(theta, self.T, self.Ha, self.M, self.k)
        except _RaizInvalida as exc:
            self.n_invalidas += 1
            for estado, n in exc.detalle.items():
                self.fallos[estado] += n
            # Un ensayo fuera del dominio físico se rechaza mediante una
            # penalización finita constante. Nunca es un ajuste admisible.
            r = np.full(self.M.size, 1.0e20)
            J = np.zeros((self.M.size, 5))
        self.x = np.array(x, copy=True)
        self.r, self.J = r, J[:, :len(x)]
        return self.r, self.J

    def fun(self, x):
        return self.evaluar(x)[0]

    def jac(self, x):
        return self.evaluar(x)[1]


def ajustar(train, k, tc_fijo):
    """Ajuste prospectivo multiarrranque usando solo datos de entrenamiento."""
    _exigir(np.all(np.isfinite(train["M"])), "M no finita en entrenamiento")
    npar = 5 if tc_fijo is None else 4
    lb, ub = P.LB_FULL[:npar], P.UB_FULL[:npar]
    registros = []
    mejor = None
    for numero, x0 in enumerate(_inicios(train, tc_fijo), start=1):
        ev = _Evaluador(train, k, tc_fijo)
        fila = {
            "inicio": numero,
            "beta0": float(x0[0]), "gamma0": float(x0[1]),
            "a0": math.exp(float(x0[2])), "b0": math.exp(float(x0[3])),
            "Tc0": float(x0[4]),
            "converged": False, "seleccionado": False,
            **dict.fromkeys(PARAMETROS),
            "rss_train": None, "nfev": None, "optimality": None,
            "status": None, "estado": "sin_ajuste",
            "ensayos_invalidos": 0, "fallos_raiz": "{}",
        }
        try:
            tol = P.TOL_HISTORICO
            res = least_squares(
                ev.fun, x0[:npar], jac=ev.jac, bounds=(lb, ub),
                method="trf", ftol=tol, xtol=tol, gtol=tol,
                max_nfev=P.MAX_NFEV,
            )
            theta = ev.completo(res.x)
            fila.update(
                nfev=int(res.nfev), optimality=_numero(res.optimality),
                status=int(res.status), estado="optimizador_no_convergente",
            )
            if np.all(np.isfinite(theta)):
                fila.update(_param(theta))
                # Recalcular sin penalización para admitir únicamente raíces físicas.
                r, _ = residual_jac_aplicado(
                    theta, train["T"], train["Ha"], train["M"], k
                )
                rss = float(np.sum(r * r))
                fila["rss_train"] = _numero(rss)
                if res.success and math.isfinite(rss):
                    fila.update(converged=True, estado="ok")
                    if mejor is None or rss < mejor["rss_train"]:
                        mejor = fila
        except (_RaizInvalida, FloatingPointError, OverflowError, ValueError,
                np.linalg.LinAlgError) as exc:
            fila["estado"] = f"{type(exc).__name__}: {exc}"
        fila["ensayos_invalidos"] = int(ev.n_invalidas)
        fila["fallos_raiz"] = json.dumps(dict(ev.fallos), sort_keys=True)
        registros.append(fila)

    if mejor is not None:
        mejor["seleccionado"] = True
    for fila in registros:
        fila["delta_rss_train"] = (
            fila["rss_train"] - mejor["rss_train"]
            if fila["converged"] and mejor is not None else None
        )
    return mejor, registros


def _arranques_v5(inicios, referencia, train):
    registros = []
    hmax = float(np.max(train["H_v5"]))
    mmax = float(np.max(np.abs(train["M"])))
    for numero, ini in enumerate(inicios, start=1):
        beta0, gamma0 = float(ini["beta0"]), float(ini["gamma0"])
        a0, b0 = C.an_calibration(beta0, gamma0, hmax, mmax)
        ok = ini["converged"] == "True" and ini["success"] == "True"
        fila = {
            "inicio": numero, "beta0": beta0, "gamma0": gamma0,
            "a0": a0, "b0": b0, "Tc0": float(ini["Tc0"]),
            "converged": ok, "seleccionado": False,
            **{p: float(ini[p]) if ini[p] else None for p in PARAMETROS},
            "rss_train": float(ini["rss"]) if ini["rss"] else None,
            "nfev": int(ini["nfev"]) if ini["nfev"] else None,
            "optimality": float(ini["optimality"]) if ini["optimality"] else None,
            "status": None, "estado": "ok" if ok else "fallo_V5",
            "ensayos_invalidos": None, "fallos_raiz": None,
        }
        registros.append(fila)

    validos = [f for f in registros if f["converged"] and f["rss_train"] is not None]
    _exigir(bool(validos), "V5 sin ajuste convergente")
    mejor = min(validos, key=lambda f: f["rss_train"])
    _exigir(all(mejor[p] == float(referencia[p]) for p in PARAMETROS),
            "El óptimo por inicio no coincide con los parámetros publicados por V5")
    mejor["seleccionado"] = True
    for fila in registros:
        fila["delta_rss_train"] = (
            fila["rss_train"] - mejor["rss_train"] if fila["converged"] else None
        )
    return mejor, registros


def _controles(train, test, k):
    """Generación prospectiva con calibración y ruido exclusivos del entrenamiento.

    La semilla por bloque y línea conserva el emparejamiento del ruido al
    cambiar N. Se usa el mismo generador para ambos tratamientos térmicos.
    """
    hmax = float(np.max(train["Ha"]))
    mmax = float(np.max(np.abs(train["M"])))
    _exigir(np.isfinite(mmax) and mmax > 0.0, "Escala de control inválida")
    a, b = C.an_calibration(BETA_TRUE, GAMMA_TRUE, hmax, mmax)
    verdad = {
        "beta": BETA_TRUE, "gamma": GAMMA_TRUE, "a": a, "b": b, "Tc": TC_TRUE,
    }
    theta = _theta(verdad)
    escalas = {}
    for bloque in np.unique(train["bloque"]):
        mask = train["bloque"] == bloque
        sigma, respaldo = C._empirical_second_diff_noise_detailed(
            train["Ha"][mask], train["M"][mask]
        )
        _exigir(math.isfinite(sigma) and sigma > 0.0,
                f"Sin escala de ruido de entrenamiento para bloque {bloque}")
        escalas[int(bloque)] = {
            "sigma": float(sigma), "respaldo": respaldo,
            "n_train_bloque": int(np.sum(mask)),
            "T_K": float(train["T"][mask][0]),
        }

    ambos = {}
    for dominio, ds in (("train", train), ("test", test)):
        exacta, estado, _, cierre = resolver(ds["T"], ds["Ha"], theta, k)
        if np.any(estado != "ok"):
            raise _RaizInvalida(estado)
        ruido = np.empty_like(exacta)
        sigma = np.empty_like(exacta)
        for bloque in np.unique(ds["bloque"]):
            bloque = int(bloque)
            _exigir(bloque in escalas, "Bloque de prueba sin escala de entrenamiento")
            mask = ds["bloque"] == bloque
            ids = ds["id"][mask]
            # Índice primario estable, independiente del orden y de M retenida.
            rng = np.random.default_rng(np.random.SeedSequence([SEMILLA_S1, bloque]))
            z = rng.standard_normal(int(np.max(ids)) + 1)
            sigma[mask] = escalas[bloque]["sigma"]
            ruido[mask] = sigma[mask] * z[ids]
        ambos[dominio] = {
            "S0": {**ds, "M": exacta, "M_sin_ruido": exacta,
                   "ruido": np.zeros_like(exacta), "sigma": np.zeros_like(exacta)},
            "S1": {**ds, "M": exacta + ruido, "M_sin_ruido": exacta,
                   "ruido": ruido, "sigma": sigma},
            "cierre_max": float(np.max(cierre)),
        }

    meta = {
        "beta_true": BETA_TRUE, "gamma_true": GAMMA_TRUE, "Tc_true": TC_TRUE,
        "a_true": a, "b_true": b, "Hmax_train": hmax, "Mmax_train": mmax,
        "seed": SEMILLA_S1,
        "cierre_generador_train": ambos["train"]["cierre_max"],
        "cierre_generador_test": ambos["test"]["cierre_max"],
    }
    return ambos, meta, escalas


def preparar_prospectiva(ds, tmin, tmax, direccion, k):
    """Interfaz para comprobar invariancia al modificar exclusivamente M de prueba."""
    dominios = particionar(ds["T"], ds["Ha"], tmin, tmax)
    mapa = {d: (a, b) for d, a, b in DIRECCIONES}
    a, b = mapa[direccion]
    train = _tomar(ds, _orden(ds, dominios[a]))
    test = _tomar(ds, _orden(ds, dominios[b]))
    _comprobar_particion(train, test)
    controles, meta, escalas = _controles(train, test, k)
    pares = {"experimento": (train, test)}
    for datos in ("S0", "S1"):
        pares[datos] = (controles["train"][datos], controles["test"][datos])
    return pares, meta, escalas


def _metricas(r):
    r = np.asarray(r, float)
    if not r.size or not np.all(np.isfinite(r)):
        return {"rss": None, "RMSE": None, "sesgo": None}
    return {
        "rss": float(np.sum(r * r)),
        "RMSE": float(np.sqrt(np.mean(r * r))),
        "sesgo": float(np.mean(r)),
    }


def _prediccion(ds, mejor, k, historica=False):
    n = ds["id"].size
    if mejor is None:
        nan = np.full(n, np.nan)
        return {
            "m": nan, "r": nan, "H_pred": nan, "F": nan, "cierre": nan,
            "estado": np.full(n, "sin_ajuste", dtype="<U32"),
        }

    theta = _theta(mejor)
    if historica:
        m = ds["pred_v5"].copy()
        r = ds["res_v5"].copy()
        F, _, escala, _, _, _, _ = _terminos(m, ds["T"], ds["H_v5"], theta, 0.0)
        cierre = np.abs(F) / escala
        estado = np.where(
            np.isfinite(cierre) & (cierre <= TOL_CIERRE) & (m > 0.0),
            "ok", "cierre_insuficiente",
        )
    else:
        m, estado, F, cierre = resolver(ds["T"], ds["Ha"], theta, k)
        r = ds["M"] - m
    return {
        "m": m, "r": r, "H_pred": ds["Ha"] - k * m,
        "F": F, "cierre": cierre, "estado": estado,
    }


def _pred_train_historica(train, mejor, k):
    theta = _theta(mejor)
    m, estado, F, cierre = resolver(train["T"], train["H_v5"], theta, 0.0)
    return {
        "m": m, "r": train["M"] - m, "H_pred": train["Ha"] - k * m,
        "F": F, "cierre": cierre, "estado": estado,
    }


def _reordenar(ds, destino):
    posiciones = {int(v): i for i, v in enumerate(ds["id"])}
    _exigir(len(posiciones) == len(destino["id"])
            and set(posiciones) == set(map(int, destino["id"])),
            "Las filas no coinciden")
    return np.asarray([posiciones[int(v)] for v in destino["id"]], dtype=np.int64)


def _mismo_entrenamiento(a, b):
    if not np.array_equal(np.sort(a["id"]), np.sort(b["id"])):
        return False
    idx = _reordenar(a, b)
    return all(np.array_equal(a[c][idx], b[c]) for c in ("T", "Ha", "M"))


def _equivalencia_v5(ds, pred, referencia):
    idx = _reordenar(referencia, ds)
    _exigir(np.array_equal(ds["M"], referencia["M"][idx]),
            "Respuestas distintas en el contraste N=0")
    dif = np.abs(pred["m"] - referencia["pred_v5"][idx])
    _exigir(
        np.all(np.isfinite(dif))
        and np.allclose(pred["m"], referencia["pred_v5"][idx],
                        rtol=5e-13, atol=5e-12),
        "Falla de equivalencia con V5 para N=0",
    )
    return float(np.max(dif))


def _remuestreo(bloques, fijo, libre):
    """Bootstrap pareado de bloques completos, con ponderación por filas."""
    bloques = np.asarray(bloques, np.int64)
    fijo, libre = np.asarray(fijo, float), np.asarray(libre, float)
    grupos, inv = np.unique(bloques, return_inverse=True)
    g = grupos.size
    base = {
        "n_isotermas": int(g), "n_pares": int(fijo.size),
        "n_boot": N_BOOT, "semilla": SEMILLA_BOOT, "alfa": ALFA,
        "delta_RMSE": None, "delta_sesgo": None,
        "delta_RMSE_inf": None, "delta_RMSE_sup": None,
        "delta_sesgo_inf": None, "delta_sesgo_sup": None,
        "RMSE_fijo_inf": None, "RMSE_fijo_sup": None,
        "RMSE_libre_inf": None, "RMSE_libre_sup": None,
        "sesgo_fijo_inf": None, "sesgo_fijo_sup": None,
        "sesgo_libre_inf": None, "sesgo_libre_sup": None,
        "estado": "incompleto",
    }
    if g < 2 or not np.all(np.isfinite(fijo)) or not np.all(np.isfinite(libre)):
        return base

    n = np.bincount(inv, minlength=g)
    sumas = np.stack(
        [
            np.bincount(inv, weights=x, minlength=g)
            for x in (fijo**2, libre**2, fijo, libre)
        ],
        axis=1,
    )
    rng = np.random.default_rng(SEMILLA_BOOT)
    sorteos = rng.integers(0, g, size=(N_BOOT, g))
    denominador = n[sorteos].sum(axis=1)
    momentos = sumas[sorteos].sum(axis=1) / denominador[:, None]
    rf, rl = np.sqrt(momentos[:, 0]), np.sqrt(momentos[:, 1])
    sf, sl = momentos[:, 2], momentos[:, 3]

    base.update(
        delta_RMSE=float(np.sqrt(np.mean(libre**2)) - np.sqrt(np.mean(fijo**2))),
        delta_sesgo=float(np.mean(libre) - np.mean(fijo)),
        estado="ok",
    )
    for nombre, valores in (
        ("delta_RMSE", rl - rf), ("delta_sesgo", sl - sf),
        ("RMSE_fijo", rf), ("RMSE_libre", rl),
        ("sesgo_fijo", sf), ("sesgo_libre", sl),
    ):
        inf, sup = np.quantile(valores, [ALFA / 2.0, 1.0 - ALFA / 2.0],
                               method="linear")
        base[nombre + "_inf"] = float(inf)
        base[nombre + "_sup"] = float(sup)
    return base


def _base(evaluacion, datos, N, ventana, direccion, tc):
    return dict(zip(CLAVE, (evaluacion, datos, N, ventana, direccion, tc)))


COLUMNAS_FILAS = [
    *CLAVE, "dominio", "banda", "obs_id", "bloque", "T_K", "H_aplicado_Oe",
    "H_particion_Oe", "H_interno_V5_Oe", "H_interno_predicho_Oe",
    "M_observada", "M_predicha", "residuo", "M_sin_ruido", "ruido", "sigma_train",
    *PARAMETROS, "F", "cierre_relativo", "estado_numerico",
]


def _exportar_filas(writer, base, dominio, banda, ds, pred, mejor):
    parametros = {p: mejor[p] if mejor is not None else None for p in PARAMETROS}
    comun = {**base, "dominio": dominio, "banda": banda, **parametros}
    historico = base["evaluacion"] != "prospectiva"
    h_part = ds["H_v5"] if historico else ds["Ha"]
    for i in range(ds["id"].size):
        writer.writerow({
            **comun,
            "obs_id": int(ds["id"][i]),
            "bloque": int(ds["bloque"][i]),
            "T_K": float(ds["T"][i]),
            "H_aplicado_Oe": float(ds["Ha"][i]),
            "H_particion_Oe": float(h_part[i]),
            "H_interno_V5_Oe": float(ds["H_v5"][i]) if historico else None,
            "H_interno_predicho_Oe": _numero(pred["H_pred"][i]),
            "M_observada": _numero(ds["M"][i]),
            "M_predicha": _numero(pred["m"][i]),
            "residuo": _numero(pred["r"][i]),
            "M_sin_ruido": _numero(ds["M_sin_ruido"][i]) if "M_sin_ruido" in ds else None,
            "ruido": _numero(ds["ruido"][i]) if "ruido" in ds else None,
            "sigma_train": _numero(ds["sigma"][i]) if "sigma" in ds else None,
            "F": _numero(pred["F"][i]),
            "cierre_relativo": _numero(pred["cierre"][i]),
            "estado_numerico": str(pred["estado"][i]),
        })


def ejecutar(isos_hc, rho):
    """Materializa los resultados en datos/aplicado y devuelve un resumen JSON."""
    rho = float(rho)
    _exigir(math.isfinite(rho) and rho > 0.0, "Densidad inválida")
    originales, primario, entrada = _primarias(isos_hc)
    referencias, puntos, inicios_v5, hashes_v5 = _referencia_v5()
    indice = {int(v): i for i, v in enumerate(primario["id"])}

    SALIDA.mkdir(parents=True, exist_ok=True)
    matriz, ajustes, pares, particiones, controles, fallos = [], [], [], [], [], []
    equivalencias = []
    n_filas = 0
    max_cierre = 0.0

    # Integración técnica v0.20 (T-20261218-v20p)
    # Los tres contextos se cierran antes de calcular sha256_salidas.
    # El encabezado gzip no incorpora nombre de archivo ni fecha variable.
    with (
        (SALIDA / "predicciones_por_fila.csv.gz").open("wb") as bruto,
        gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=bruto,
            compresslevel=9,
            mtime=0,
        ) as comprimido,
        io.TextIOWrapper(
            comprimido,
            encoding="utf-8",
            newline="",
        ) as f,
    ):
        writer = csv.DictWriter(f, fieldnames=COLUMNAS_FILAS, lineterminator="\n")
        writer.writeheader()

        for N in FACTORES:
            k = _k(N, rho)
            for ventana, tmin, tmax in VENTANAS:
                for direccion, banda_train, banda_test in DIRECCIONES:
                    inversa = "B_to_A" if direccion == "A_to_B" else "A_to_B"
                    prospectivos, meta, escalas = preparar_prospectiva(
                        entrada, tmin, tmax, direccion, k
                    )
                    for bloque, escala in sorted(escalas.items()):
                        controles.append({
                            "N": N, "ventana_T": ventana, "direccion": direccion,
                            "bloque": bloque, **meta, **escala,
                        })

                    for datos in DATOS_TIPOS:
                        train_p, test_p = prospectivos[datos]
                        buffer = defaultdict(dict)
                        for tc in TRATAMIENTOS:
                            clave = (datos, N, ventana, direccion, tc)
                            opuesta = (datos, N, ventana, inversa, tc)
                            ref = referencias[clave]
                            train_h = _historicos(puntos[opuesta], primario, indice, k)
                            test_h = _historicos(puntos[clave], primario, indice, k)
                            _exigir(train_h["id"].size == int(ref["n_train"]),
                                    "Entrenamiento V5 inconsistente")
                            _comprobar_particion(train_h, test_h)
                            if datos == "experimento":
                                for ds in (train_h, test_h):
                                    pos = np.array([indice[int(v)] for v in ds["id"]])
                                    _exigir(np.array_equal(ds["M"], primario["M"][pos]),
                                            "M experimental V5 incompatible con el primario")

                            mejor_h, arr_h = _arranques_v5(inicios_v5[clave], ref, train_h)
                            reutilizar = (
                                N == 0.0 and datos == "experimento"
                                and _mismo_entrenamiento(train_h, train_p)
                            )
                            if reutilizar:
                                mejor_p, arr_p = mejor_h, arr_h
                            else:
                                mejor_p, arr_p = ajustar(train_p, k, tc)

                            pred_h_train = _pred_train_historica(train_h, mejor_h, k)
                            pred_h_test = _prediccion(test_h, mejor_h, k, historica=True)
                            if N == 0.0:
                                pred_r_train = pred_h_train
                                pred_r_test = _prediccion(test_h, mejor_h, k)
                                equivalencias.append({
                                    **_base("reevaluacion", datos, N, ventana, direccion, tc),
                                    "max_abs_M": _equivalencia_v5(test_h, pred_r_test, test_h),
                                    "n": int(test_h["id"].size),
                                })
                            else:
                                pred_r_train = _prediccion(train_h, mejor_h, k)
                                pred_r_test = _prediccion(test_h, mejor_h, k)

                            if reutilizar:
                                # Los parámetros pueden compartirse por igualdad
                                # de entrenamiento. M de prueba nunca decide el ajuste.
                                it = _reordenar(train_h, train_p)
                                pred_p_train = {c: v[it] for c, v in pred_r_train.items()}
                                ip = _reordenar(test_h, test_p)
                                pred_p_test = {c: v[ip] for c, v in pred_r_test.items()}
                                pred_p_test["r"] = test_p["M"] - pred_p_test["m"]
                                if np.array_equal(test_p["M"], test_h["M"][ip]):
                                    equivalencias.append({
                                        **_base("prospectiva", datos, N, ventana, direccion, tc),
                                        "max_abs_M": _equivalencia_v5(test_p, pred_p_test, test_h),
                                        "n": int(test_p["id"].size),
                                    })
                            else:
                                pred_p_train = _prediccion(train_p, mejor_p, k)
                                pred_p_test = _prediccion(test_p, mejor_p, k)

                            configuraciones = (
                                ("historica", train_h, test_h, mejor_h, arr_h,
                                 pred_h_train, pred_h_test, "V5"),
                                ("reevaluacion", train_h, test_h, mejor_h, arr_h,
                                 pred_r_train, pred_r_test, "V5_sin_reajuste"),
                                ("prospectiva", train_p, test_p, mejor_p, arr_p,
                                 pred_p_train, pred_p_test,
                                 "V5_N0_entrenamiento_identico" if reutilizar
                                 else "implicito_train"),
                            )
                            for ev, train, test, mejor, arr, pred_train, pred_test, origen in configuraciones:
                                base = _base(ev, datos, N, ventana, direccion, tc)
                                solapamiento = _comprobar_particion(train, test)
                                particiones.append({
                                    **base, "banda_train": banda_train, "banda_test": banda_test,
                                    "n_train": int(train["id"].size),
                                    "n_test": int(test["id"].size),
                                    "n_solapamiento": solapamiento,
                                    "sha256_ids_train": _hash_ids(train["id"]),
                                    "sha256_ids_test": _hash_ids(test["id"]),
                                    "campo_particion": "Ha" if ev == "prospectiva" else "H_int_V5",
                                })
                                ajustes.extend({**base, "origen": origen, **x} for x in arr)
                                for dominio, banda, ds, pred in (
                                    ("train", banda_train, train, pred_train),
                                    ("test", banda_test, test, pred_test),
                                ):
                                    _exportar_filas(writer, base, dominio, banda, ds, pred, mejor)
                                    n_filas += int(ds["id"].size)
                                    malos = pred["estado"] != "ok"
                                    for j in np.flatnonzero(malos):
                                        fallos.append({
                                            **base, "dominio": dominio,
                                            "obs_id": int(ds["id"][j]),
                                            "estado": str(pred["estado"][j]),
                                            "F": _numero(pred["F"][j]),
                                            "cierre_relativo": _numero(pred["cierre"][j]),
                                        })
                                    buenos = ~malos
                                    if np.any(buenos):
                                        max_cierre = max(max_cierre, float(np.max(pred["cierre"][buenos])))

                                ok_test = ((pred_test["estado"] == "ok")
                                           & np.isfinite(pred_test["r"]))
                                completo = bool(np.all(ok_test))
                                metricas = _metricas(pred_test["r"]) if completo else _metricas([])
                                train_ok = ((pred_train["estado"] == "ok")
                                            & np.isfinite(pred_train["r"]))
                                train_met = _metricas(pred_train["r"]) if np.all(train_ok) else _metricas([])
                                row = {
                                    **base, "origen_ajuste": origen,
                                    **{p: mejor[p] if mejor is not None else None
                                       for p in PARAMETROS},
                                    "n_train": int(train["id"].size),
                                    "n_test": int(test["id"].size),
                                    "n_evaluado": int(np.sum(ok_test)),
                                    "n_fallos_test": int(np.sum(~ok_test)),
                                    "n_fallos_train": int(np.sum(~train_ok)),
                                    "n_solapamiento": solapamiento,
                                    "n_inicios": len(arr),
                                    "n_convergentes": sum(int(x["converged"]) for x in arr),
                                    "inicio_elegido": mejor["inicio"] if mejor is not None else None,
                                    "rss_ajuste": mejor["rss_train"] if mejor is not None else None,
                                    "rss_train_predictor": train_met["rss"],
                                    **metricas,
                                    "estado": "ok" if completo and np.all(train_ok) else "incompleto",
                                }
                                if ev == "prospectiva" and datos in ("S0", "S1"):
                                    for p in PARAMETROS:
                                        verdad = meta[p + "_true"]
                                        row[p + "_true"] = verdad
                                        row["error_" + p] = (
                                            row[p] - verdad if row[p] is not None else None
                                        )
                                matriz.append(row)
                                buffer[ev][tc] = (
                                    test["id"].copy(), test["bloque"].copy(),
                                    pred_test["r"].copy(),
                                )

                        for ev in EVALUACIONES:
                            ids_f, bloques_f, r_f = buffer[ev][24.0]
                            ids_l, bloques_l, r_l = buffer[ev][None]
                            _exigir(np.array_equal(ids_f, ids_l)
                                    and np.array_equal(bloques_f, bloques_l),
                                    "Tratamientos térmicos sobre filas distintas")
                            pares.append({
                                "evaluacion": ev, "datos": datos, "N": N,
                                "ventana_T": ventana, "direccion": direccion,
                                **_remuestreo(bloques_f, r_f, r_l),
                            })

    esperado = (
        len(EVALUACIONES) * len(DATOS_TIPOS) * len(FACTORES)
        * len(VENTANAS) * len(DIRECCIONES) * len(TRATAMIENTOS)
    )
    _exigir(len(matriz) == esperado, "Matriz aplicada incompleta")
    _exigir(len(pares) * 2 == esperado, "Contrastes térmicos incompletos")
    _exigir(len({tuple(x[c] for c in CLAVE) for x in matriz}) == esperado,
            "Configuraciones duplicadas")

    _escribir(SALIDA / "matriz.csv", matriz)
    _escribir(SALIDA / "ajustes_por_inicio.csv", ajustes)
    _escribir(SALIDA / "particiones.csv", particiones)
    _escribir(SALIDA / "contrastes_termicos.csv", pares)
    _escribir(SALIDA / "generacion_controles.csv", controles)
    _escribir(SALIDA / "equivalencia_N0.csv", equivalencias)
    _escribir(
        SALIDA / "fallos_numericos.csv", fallos,
        [*CLAVE, "dominio", "obs_id", "estado", "F", "cierre_relativo"],
    )

    from reproduccion import _contraste as CT
    contrastes, omisiones = CT.calcular(SALIDA / "predicciones_por_fila.csv.gz", pares)
    _escribir(SALIDA / "contraste_direcciones.csv", contrastes)
    _escribir(SALIDA / "omisiones_isotermas.csv", omisiones)
    from reproduccion import _reajuste
    detalle, inicios_reajuste, sintesis = _reajuste.calcular(entrada, rho, omisiones, matriz)
    _escribir(SALIDA / "reajuste_omisiones.csv", detalle)
    _escribir(SALIDA / "reajuste_arranques.csv", inicios_reajuste)
    _escribir(SALIDA / "reajuste_resumen.csv", sintesis)
    archivos = (
        "matriz.csv", "ajustes_por_inicio.csv", "particiones.csv",
        "contrastes_termicos.csv", "contraste_direcciones.csv", "omisiones_isotermas.csv",
        "reajuste_omisiones.csv", "reajuste_arranques.csv", "reajuste_resumen.csv", "generacion_controles.csv",
        "equivalencia_N0.csv", "fallos_numericos.csv", "predicciones_por_fila.csv.gz",
    )
    resumen = {
        "version": "0.19",
        "reajuste": sintesis,
        "contraste_direcciones": contrastes,
        "n_contrastes_direcciones": len(contrastes),
        "n_omisiones_isotermas": len(omisiones),
        "rho_g_cm3": rho,
        "sha256_primario": _sha(IV.ISO_CSV),
        "sha256_V5": hashes_v5,
        "sha256_salidas": {nombre: _sha(SALIDA / nombre) for nombre in archivos},
        "n_isotermas_primarias": len(originales),
        "n_configuraciones": len(matriz),
        "n_configuraciones_completas": sum(x["estado"] == "ok" for x in matriz),
        "n_filas_exportadas": n_filas,
        "n_contrastes": len(pares),
        "n_fallos_numericos": len(fallos),
        "n_arranques_no_convergentes_prospectivos": sum(
            x["evaluacion"] == "prospectiva" and not x["converged"] for x in ajustes
        ),
        "max_solapamiento": max(x["n_solapamiento"] for x in particiones),
        "max_cierre_relativo_valido": max_cierre,
        "max_abs_equivalencia_N0": max(x["max_abs_M"] for x in equivalencias),
        "n_equivalencias_N0": len(equivalencias),
        "convencion_residuo": "M_observada-M_predicha",
        "convencion_delta": "libre-fijo",
        "remuestreo": {
            "unidad": "bloque_primario_de_isoterma",
            "replicas": N_BOOT,
            "semilla": SEMILLA_BOOT,
            "alfa": ALFA,
            "intervalo": "percentiles_lineales",
            "ajustes_fijos": True,
            "pareado_por_isoterma": True,
            "alcance": (
                "Condicional a las predicciones y al entrenamiento. "
                "Excluye incertidumbre del ajuste y variación entre campañas. "
                "Las direcciones y ventanas comparten observaciones."
            ),
        },
        "controles": {
            "historicos": (
                "Generados por V5 sobre campo interno experimental. "
                "La reevaluación conserva su respuesta y usa Ha primario."
            ),
            "prospectivos": (
                "Generación implícita desde Ha con a,b y sigma calibrados "
                "exclusivamente en entrenamiento. Ruido añadido después de la raíz."
            ),
            "semilla_S1": SEMILLA_S1,
            "beta_true": BETA_TRUE,
            "gamma_true": GAMMA_TRUE,
            "Tc_true": TC_TRUE,
        },
        "experimento": [x for x in matriz if x["datos"] == "experimento"],
        "contrastes_experimento": [x for x in pares if x["datos"] == "experimento"],
        "recuperacion_S0_prospectiva": [
            x for x in matriz if x["datos"] == "S0" and x["evaluacion"] == "prospectiva"
        ],
        "control_S1_prospectivo": [
            x for x in matriz if x["datos"] == "S1" and x["evaluacion"] == "prospectiva"
        ],
    }
    texto = json.dumps(resumen, ensure_ascii=False, indent=2, sort_keys=True,
                       allow_nan=False)
    (SALIDA / "resumen.json").write_text(texto + "\n", encoding="utf-8", newline="\n")
    return resumen
