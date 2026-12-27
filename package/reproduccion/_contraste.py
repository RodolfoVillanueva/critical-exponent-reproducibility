"""Contraste experimental por campo aplicado, sin reajuste ni escritura."""
import csv
import gzip
import math
from collections import defaultdict
from itertools import product

import numpy as np

D = ("A_to_B", "B_to_A")
H = ("24.0", "")
V = {"10-38": (10, 38, 14), "15.5-32.5": (15.5, 32.5, 9)}
N = (0.0, 1 / 3)
B, SEED = 10000, 20261217


def exigir(ok, clave):
    if not ok:
        raise ValueError(f"Contraste invalido: {clave}")


def leer(ruta):
    grupos = defaultdict(dict)
    obs = {}
    with gzip.open(ruta, "rt", encoding="utf-8-sig", newline="") as f:
        for j, x in enumerate(csv.DictReader(f), 2):
            if (x["evaluacion"], x["datos"]) != ("prospectiva", "experimento"):
                continue
            n, v = float(x["N"]), x["ventana_T"]
            d, h, z = x["direccion"], x["Tc_fijo"], x["dominio"]
            exigir(n in N and v in V and d in D and h in H and z in ("train", "test"), j)
            i, b = int(x["obs_id"]), int(x["bloque"])
            t, a, m, p, r, e = map(float, (x["T_K"], x["H_aplicado_Oe"],
                x["M_observada"], x["M_predicha"], x["residuo"], x["cierre_relativo"]))
            exigir(x["estado_numerico"] == "ok" and 0 <= e <= 2e-10, j)
            exigir(all(map(math.isfinite, (m, p, r))) and
                   math.isclose(m - p, r, rel_tol=0, abs_tol=1e-12), j)
            banda = d[0] if z == "train" else d[-1]
            exigir(x["banda"] == banda and float(x["H_particion_Oe"]) == a, j)
            exigir(V[v][0] <= t <= V[v][1] and
                   (30000 <= a <= 40000 if banda == "A" else 20000 <= a < 30000), j)
            dato = (b, t, a, m)
            exigir(obs.setdefault(i, dato) == dato, j)
            g = grupos[n, v, d, h, z]
            exigir(i not in g, j)
            g[i] = (b, r)
    return grupos


def diferencias(rmse):
    ab = rmse[..., 1] - rmse[..., 0]
    ba = rmse[..., 3] - rmse[..., 2]
    return ab, ba, ab - ba


def calcular(ruta, pares=None):
    grupos = leer(ruta)
    resumen, omisiones = [], []
    for n, v in product(N, V):
        base = dict(evaluacion="prospectiva", datos="experimento", N=n, ventana_T=v)
        columnas, bloques = [], None
        for d, h in product(D, H):
            inv = D[1 - D.index(d)]
            tr = grupos[n, v, d, h, "train"]
            te = grupos[n, v, d, h, "test"]
            exigir(tr and te and tr.keys().isdisjoint(te), (base, d, h))
            exigir(tr.keys() == grupos[n, v, inv, h, "test"].keys(), (base, d, h))
            exigir(te.keys() == grupos[n, v, d, H[0], "test"].keys() ==
                   grupos[0., v, d, h, "test"].keys(), (base, d, h))
            por_bloque = defaultdict(list)
            for i in sorted(te):
                b, r = te[i]
                por_bloque[b].append(r * r)
            ids = sorted(por_bloque)
            if bloques is None:
                bloques = ids
            exigir(ids == bloques and len(ids) == V[v][2], (base, d, h, ids))
            columnas.append([(math.fsum(por_bloque[b]), len(por_bloque[b])) for b in ids])

        q, num = np.asarray(columnas, float).T
        g = len(bloques)
        idx = np.arange(g)
        sorteos = np.random.default_rng(SEED).integers(g, size=(B, g))

        def evaluar(sel):
            den = num[sel].sum(axis=1)
            rmse = np.sqrt(q[sel].sum(axis=1) / den)
            exigir(np.isfinite(rmse).all(), base)
            ab, ba, c = diferencias(rmse)
            exigir(np.array_equal(diferencias(rmse[:, [2, 3, 0, 1]])[2], -c), base)
            exigir(not diferencias(rmse[:, [0, 0, 2, 2]])[2].any(), base)
            return den, rmse, np.column_stack((ab, ba, c))

        tot, rms, punto = evaluar(idx[None, :])
        replicas = evaluar(sorteos)[2]
        lo, hi = np.percentile(replicas, [2.5, 97.5], axis=0, method="linear")
        if pares is not None:
            for k, d in enumerate(D):
                ref = [x for x in pares if all(x[y] == w for y, w in base.items())
                       and x["direccion"] == d]
                exigir(len(ref) == 1 and ref[0]["estado"] == "ok", (base, d))
                x = ref[0]
                exigir(x["n_pares"] == tot[0, 2*k] and x["n_isotermas"] == g, d)
                np.testing.assert_allclose([punto[0,k], lo[k], hi[k]],
                    [x["delta_RMSE"], x["delta_RMSE_inf"], x["delta_RMSE_sup"]],
                    rtol=0, atol=1e-12)

        den, _, sin = evaluar(np.stack([idx[idx != i] for i in idx]))
        ab, ba, c = map(float, punto[0])
        cambio = sin[:, 2] - c
        signos = np.sign(sin[:, 2]) != np.sign(c)
        for i, b in enumerate(bloques):
            omisiones.append(dict(**base, bloque_omitido=b,
                n_AB=int(den[i,0]), n_BA=int(den[i,2]),
                delta_AB=float(sin[i,0]), delta_BA=float(sin[i,1]),
                C_sin=float(sin[i,2]), cambio_C=float(cambio[i]),
                cambia_signo=bool(signos[i])))
        j = int(np.argmax(abs(cambio)))
        resumen.append(dict(**base, n_isotermas=g, n_boot=B, semilla=SEED,
            n_AB=int(tot[0,0]), n_BA=int(tot[0,2]),
            RMSE_AB_fijo=float(rms[0,0]), RMSE_AB_libre=float(rms[0,1]),
            RMSE_BA_fijo=float(rms[0,2]), RMSE_BA_libre=float(rms[0,3]),
            delta_AB=ab, delta_BA=ba, C=c, C_inf=float(lo[2]), C_sup=float(hi[2]),
            C_sin_min=float(sin[:,2].min()), C_sin_max=float(sin[:,2].max()),
            cambios_signo=int(signos.sum()), bloque_influyente=bloques[j],
            max_abs_cambio=float(abs(cambio[j]))))
    return resumen, omisiones
