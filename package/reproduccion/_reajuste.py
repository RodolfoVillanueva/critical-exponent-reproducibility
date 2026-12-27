"""S47. Influencia por omisión simultánea con reajuste prospectivo.

Entrada exclusivamente en memoria. Sin escritura, remuestreo ni acceso
a ajustes globales para inicializar o seleccionar soluciones.

Devuelve
    resultados: una fila por configuración y bloque omitido.
    arranques: todos los intentos de los cuatro ajustes por omisión.
    resumen: una fila por configuración experimental.

Las referencias completas se usan únicamente para comprobar S46 y
cuantificar desplazamientos respecto del ajuste sin omisiones.
"""

from __future__ import annotations

import json
import math

import numpy as np


# Criterios de diagnóstico explícitos, independientes de los resultados.
RTOL_RSS = 1.0e-8
ATOL_RSS = 1.0e-10
ATOL_REFERENCIA = 1.0e-10
RTOL_COTA = 1.0e-8
PROXIMIDAD_TC_K = 0.1


def _json(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    )


def _exigir(condicion, mensaje):
    if not condicion:
        raise ValueError(f"S47: {mensaje}")


def _igual(x, y, contexto):
    _exigir(
        x is not None and y is not None
        and math.isclose(
            float(x), float(y),
            rel_tol=0.0, abs_tol=ATOL_REFERENCIA,
        ),
        f"referencia incompatible en {contexto}: {x!r}, {y!r}",
    )


def _indice(filas, campos):
    salida = {}
    for fila in filas:
        clave = tuple(fila[c] for c in campos)
        _exigir(clave not in salida, f"clave duplicada {clave}")
        salida[clave] = fila
    return salida


def _cotas(A, ajuste, tc_fijo):
    """Diagnóstico en las coordenadas internas del optimizador."""
    if ajuste is None or any(
        ajuste.get(p) is None for p in A.PARAMETROS
    ):
        return None

    n = 5 if tc_fijo is None else 4
    x = A._theta(ajuste)[:n]
    lb = np.asarray(A.P.LB_FULL[:n], float)
    ub = np.asarray(A.P.UB_FULL[:n], float)
    nombres = ("beta", "gamma", "log_a", "log_b", "Tc")
    activas = []

    for nombre, valor, inferior, superior in zip(nombres, x, lb, ub):
        if abs(valor - inferior) <= RTOL_COTA * max(1.0, abs(inferior)):
            activas.append(nombre + "_inf")
        if abs(valor - superior) <= RTOL_COTA * max(1.0, abs(superior)):
            activas.append(nombre + "_sup")

    return _json(activas)


def _diagnostico(A, ds, mejor, k):
    """Comprueba todas las filas sin excluir raíces fallidas."""
    pred = A._prediccion(ds, mejor, k)
    r = pred["r"]
    cierre = pred["cierre"]

    valido = (
        (pred["estado"] == "ok")
        & np.isfinite(r)
        & np.isfinite(pred["m"])
        & (pred["m"] > 0.0)
        & np.isfinite(pred["H_pred"])
        & (pred["H_pred"] > 0.0)
        & np.isfinite(cierre)
        & (cierre >= 0.0)
        & (cierre <= A.TOL_CIERRE)
    )

    fallos = []
    for j in np.flatnonzero(~valido):
        estado = str(pred["estado"][j])
        if estado == "ok":
            estado = "control_fisico_o_numerico"
        fallos.append({
            "obs_id": int(ds["id"][j]),
            "bloque": int(ds["bloque"][j]),
            "estado": estado,
            "cierre_relativo": A._numero(cierre[j]),
            "F": A._numero(pred["F"][j]),
        })

    completo = bool(np.all(valido))
    metricas = A._metricas(r if completo else [])

    return {
        "ok": completo,
        "n_fallos": len(fallos),
        "fallos": _json(fallos),
        "cierre_max": (
            float(np.max(cierre[valido])) if np.any(valido) else None
        ),
        "rss": metricas["rss"],
        "RMSE": metricas["RMSE"],
    }, r


def _extremos(salida, filas, campo):
    """Extremos con todos los bloques empatados, sin redondeo previo."""
    validas = [x for x in filas if x.get(campo) is not None]
    salida["n_" + campo] = len(validas)

    for sufijo, funcion in (("min", min), ("max", max)):
        nombre = f"{campo}_{sufijo}"
        valor = funcion(x[campo] for x in validas) if validas else None
        salida[nombre] = valor
        salida[nombre + "_bloques"] = _json([
            x["bloque_omitido"] for x in validas
            if x[campo] == valor
        ])


def _temperatura(A, fila, banda, mejor, referencia):
    nombre = "Tc_" + banda
    inferior = float(A.P.LB_FULL[4])
    superior = float(A.P.UB_FULL[4])

    fila[nombre + "_completo"] = float(referencia["Tc"])
    fila[nombre] = None
    fila["cambio_" + nombre] = None
    fila["abs_cambio_" + nombre] = None
    fila[nombre + "_dist_inf"] = None
    fila[nombre + "_dist_sup"] = None
    fila[nombre + "_dist_cota"] = None
    fila[nombre + "_contacto"] = None
    fila[nombre + "_proxima"] = None

    if mejor is None:
        return

    tc = float(mejor["Tc"])
    _exigir(inferior <= tc <= superior, f"{nombre} fuera de cotas")

    di = tc - inferior
    ds = superior - tc
    cambio = tc - fila[nombre + "_completo"]

    fila[nombre] = tc
    fila["cambio_" + nombre] = cambio
    fila["abs_cambio_" + nombre] = abs(cambio)
    fila[nombre + "_dist_inf"] = di
    fila[nombre + "_dist_sup"] = ds
    fila[nombre + "_dist_cota"] = min(di, ds)
    fila[nombre + "_contacto"] = (
        "inferior" if di <= RTOL_COTA * max(1.0, abs(inferior))
        else "superior" if ds <= RTOL_COTA * max(1.0, abs(superior))
        else "ninguna"
    )
    fila[nombre + "_proxima"] = min(di, ds) <= PROXIMIDAD_TC_K


def _referencias(A, dominios, refs, s46, k, clave):
    """Reconstruye el punto completo y las omisiones congeladas."""
    residuos = {}
    rmse = {}

    for direccion, a, b in A.DIRECCIONES:
        train, test = dominios[a], dominios[b]
        A._comprobar_particion(train, test)

        for tc in A.TRATAMIENTOS:
            ref = refs[direccion, tc]
            _exigir(ref["estado"] == "ok", f"ajuste completo {clave}")
            _exigir(
                ref["n_train"] == len(train["id"])
                and ref["n_test"] == len(test["id"]),
                f"tamaño completo {clave}, {direccion}, {tc}",
            )

            if tc is not None:
                _igual(ref["Tc"], tc, (clave, direccion, "Tc_fijo"))

            dt, _ = _diagnostico(A, train, ref, k)
            de, r = _diagnostico(A, test, ref, k)

            _exigir(dt["ok"] and de["ok"], f"raíces completas {clave}")
            _igual(
                dt["rss"], ref["rss_train_predictor"],
                (clave, direccion, tc, "rss_train_predictor"),
            )
            _igual(
                de["RMSE"], ref["RMSE"],
                (clave, direccion, tc, "RMSE"),
            )

            residuos[direccion, tc] = r
            rmse[direccion, tc] = de["RMSE"]

    def contraste(valores):
        ab = valores["A_to_B", None] - valores["A_to_B", 24.0]
        ba = valores["B_to_A", None] - valores["B_to_A", 24.0]
        return ab, ba, ab - ba

    ab0, ba0, c0 = contraste(rmse)

    for bloque, original in sorted(s46.items()):
        congelados = {}

        for direccion, _, banda in A.DIRECCIONES:
            test = dominios[banda]
            conservar = test["bloque"] != bloque
            etiqueta = "AB" if direccion == "A_to_B" else "BA"

            _exigir(
                int(np.sum(conservar)) == original["n_" + etiqueta],
                f"denominador S46 {clave}, {bloque}, {direccion}",
            )

            for tc in A.TRATAMIENTOS:
                r = residuos[direccion, tc][conservar]
                congelados[direccion, tc] = A._metricas(r)["RMSE"]

        ab, ba, c = contraste(congelados)

        for campo, valor in (
            ("delta_AB", ab), ("delta_BA", ba),
            ("C_sin", c), ("cambio_C", c - c0),
        ):
            _igual(valor, original[campo], (clave, bloque, campo))

        _exigir(
            bool(np.sign(c) != np.sign(c0))
            == bool(original["cambia_signo"]),
            f"signo S46 {clave}, {bloque}",
        )

    return ab0, ba0, c0


def _ajuste(A, train, test, k, tc, base, arranques):
    """Un multiarranque independiente, sin parámetros iniciales externos."""
    mejor, registros = A.ajustar(train, k, tc)

    esperados = sum(1 for _ in A._inicios(train, tc))
    _exigir(
        len(registros) == esperados,
        f"multiarranque incompleto {base}",
    )

    admisibles = [
        x for x in registros
        if x["converged"] and x["estado"] == "ok"
        and x["rss_train"] is not None
        and math.isfinite(x["rss_train"])
        and all(
            x[p] is not None and math.isfinite(x[p])
            for p in A.PARAMETROS
        )
    ]

    elegido = min(
        admisibles, key=lambda x: x["rss_train"], default=None,
    )

    _exigir(mejor is elegido, f"selección por RSS {base}")
    _exigir(
        sum(bool(x["seleccionado"]) for x in registros)
        == int(mejor is not None),
        f"selección múltiple {base}",
    )

    for intento in registros:
        arranques.append({
            **base,
            **intento,
            "cotas_activas": _cotas(A, intento, tc),
        })

    dt, _ = _diagnostico(A, train, mejor, k)
    de, _ = _diagnostico(A, test, mejor, k)

    rss = [x["rss_train"] for x in admisibles]
    temperaturas = [x["Tc"] for x in admisibles]

    if mejor is not None and dt["ok"]:
        _exigir(
            math.isclose(
                dt["rss"], mejor["rss_train"],
                rel_tol=RTOL_RSS, abs_tol=ATOL_RSS,
            ),
            f"RSS del predictor seleccionado {base}",
        )

    valido_train = mejor is not None and dt["ok"]
    valido = valido_train and de["ok"]

    diagnostico = {
        "estado": (
            "sin_ajuste_admisible" if mejor is None
            else "fallo_train" if not dt["ok"]
            else "fallo_test" if not de["ok"]
            else "ok"
        ),
        "n_inicios": len(registros),
        "n_convergentes": len(admisibles),
        "n_no_convergentes": len(registros) - len(admisibles),
        "inicio_elegido": mejor["inicio"] if mejor is not None else None,
        "rss_train": dt["rss"] if valido_train else None,
        "RMSE": de["RMSE"] if valido else None,
        "rss_convergente_min": min(rss) if rss else None,
        "rss_convergente_max": max(rss) if rss else None,
        "dispersion_rss": max(rss) - min(rss) if rss else None,
        "dispersion_Tc": (
            max(temperaturas) - min(temperaturas)
            if temperaturas else None
        ),
        "cotas_activas": _cotas(A, mejor, tc),
        "n_fallos_train": dt["n_fallos"],
        "n_fallos_test": de["n_fallos"],
        "fallos_train": dt["fallos"],
        "fallos_test": de["fallos"],
        "cierre_max_train": dt["cierre_max"],
        "cierre_max_test": de["cierre_max"],
        "ensayos_invalidos": sum(
            int(x["ensayos_invalidos"]) for x in registros
        ),
        **{
            p: mejor[p] if mejor is not None else None
            for p in A.PARAMETROS
        },
    }

    return diagnostico, mejor if valido_train else None


def calcular(ds, rho, omisiones, matriz):
    """Reajusta cada omisión experimental prospectiva de S46.

    ds debe ser la entrada aplanada devuelta por _primarias.
    omisiones y matriz deben conservar los tipos originales en memoria.
    """
    from . import _aplicado as A

    _exigir(A.TRATAMIENTOS == (24.0, None), "tratamientos inesperados")
    _exigir(
        A.DIRECCIONES == (
            ("A_to_B", "A", "B"),
            ("B_to_A", "B", "A"),
        ),
        "direcciones inesperadas",
    )
    _exigir(
        tuple(map(float, (A.P.LB_FULL[4], A.P.UB_FULL[4])))
        == (19.0, 31.0),
        "cotas térmicas inesperadas",
    )

    campos = ("id", "bloque", "T", "Ha", "M")
    _exigir(all(c in ds for c in campos), "entrada incompleta")
    _exigir(
        all(
            np.ndim(ds[c]) == 1 and len(ds[c]) == len(ds["id"])
            for c in campos
        ),
        "dimensiones incompatibles",
    )
    _exigir(
        np.unique(ds["id"]).size == len(ds["id"]),
        "identificadores originales repetidos",
    )

    def experimental(x):
        return (
            x["evaluacion"] == "prospectiva"
            and x["datos"] == "experimento"
        )

    completos = _indice(
        [x for x in matriz if experimental(x)],
        ("N", "ventana_T", "direccion", "Tc_fijo"),
    )
    _exigir(all(experimental(x) for x in omisiones), "S46 ajena al diseño")
    congeladas = _indice(
        omisiones, ("N", "ventana_T", "bloque_omitido"),
    )

    esperadas = {
        (n, v, d, tc)
        for n in A.FACTORES
        for v, _, _ in A.VENTANAS
        for d, _, _ in A.DIRECCIONES
        for tc in A.TRATAMIENTOS
    }
    _exigir(set(completos) == esperadas, "matriz completa incompatible")

    resultados, arranques, resumen = [], [], []
    usadas = set()
    planes = []

    # Primero se comprueban todas las referencias congeladas.
    # No se ejecuta ningún reajuste durante esta fase.
    for n in A.FACTORES:
        k = A._k(n, rho)

        for ventana, tmin, tmax in A.VENTANAS:
            clave = (n, ventana)
            mascaras = A.particionar(ds["T"], ds["Ha"], tmin, tmax)
            dominios = {
                b: A._tomar(ds, A._orden(ds, mascaras[b]))
                for b in ("A", "B")
            }
            A._comprobar_particion(dominios["A"], dominios["B"])

            bloques = {
                b: set(map(int, dominios[b]["bloque"]))
                for b in ("A", "B")
            }
            _exigir(
                bloques["A"] == bloques["B"] and len(bloques["A"]) > 1,
                f"soporte de bloques {clave}",
            )

            s46 = {
                int(b): x
                for (nn, vv, b), x in congeladas.items()
                if (nn, vv) == clave
            }
            _exigir(set(s46) == bloques["A"], f"bloques S46 {clave}")
            usadas.update((n, ventana, b) for b in s46)

            refs = {
                (d, tc): completos[n, ventana, d, tc]
                for d, _, _ in A.DIRECCIONES
                for tc in A.TRATAMIENTOS
            }
            punto = _referencias(A, dominios, refs, s46, k, clave)
            planes.append((n, ventana, k, dominios, refs, s46, punto))

    _exigir(usadas == set(congeladas), "omisiones S46 sin correspondencia")

    for n, ventana, k, dominios, refs, s46, punto in planes:
        ab0, ba0, c0 = punto
        base = {
            "evaluacion": "prospectiva",
            "datos": "experimento",
            "N": n,
            "ventana_T": ventana,
        }
        grupo = []

        for bloque, original in sorted(s46.items()):
            # La omisión precede a cualquier inicialización o ajuste.
            retenidos = {}
            retirados = {}

            for banda, completo in dominios.items():
                omitir = completo["bloque"] == bloque
                retenidos[banda] = A._tomar(
                    completo, np.flatnonzero(~omitir),
                )
                retirados[banda] = A._tomar(
                    completo, np.flatnonzero(omitir),
                )

                restante = retenidos[banda]
                fuera = retirados[banda]

                _exigir(
                    len(fuera["id"]) > 0
                    and not np.any(restante["bloque"] == bloque)
                    and not np.intersect1d(
                        restante["id"], fuera["id"],
                    ).size
                    and np.array_equal(
                        np.sort(np.r_[restante["id"], fuera["id"]]),
                        np.sort(completo["id"]),
                    ),
                    f"identidad de omisión {base}, {bloque}, {banda}",
                )

            A._comprobar_particion(retenidos["A"], retenidos["B"])
            temperaturas = np.unique(np.r_[
                retirados["A"]["T"], retirados["B"]["T"],
            ])
            _exigir(
                temperaturas.size == 1,
                f"bloque con temperaturas distintas {base}, {bloque}",
            )

            identidad = {
                **base,
                "bloque_omitido": bloque,
                "T_omitida_K": float(temperaturas[0]),
            }
            fila = {
                **identidad,
                "delta_AB_completo": ab0,
                "delta_BA_completo": ba0,
                "C_completo": c0,
                "delta_AB_S46": original["delta_AB"],
                "delta_BA_S46": original["delta_BA"],
                "C_S46": original["C_sin"],
                "cambio_C_S46": original["cambio_C"],
            }

            for banda in ("A", "B"):
                ids = retenidos[banda]["id"]
                fuera = retirados[banda]["id"]

                fila["n_" + banda] = int(len(ids))
                fila["n_omitidas_" + banda] = int(len(fuera))
                fila["sha256_ids_" + banda] = A._hash_ids(ids)
                fila["sha256_omitidas_" + banda] = A._hash_ids(fuera)
                fila["ids_omitidas_" + banda] = _json(
                    sorted(map(int, fuera)),
                )

            motivos = []
            for direccion, a, b in A.DIRECCIONES:
                etiqueta = a + b
                train, test = retenidos[a], retenidos[b]
                A._comprobar_particion(train, test)

                fila["n_" + etiqueta] = int(len(test["id"]))
                _exigir(
                    fila["n_" + etiqueta] == original["n_" + etiqueta],
                    f"filas de evaluación S46 {identidad}, {direccion}",
                )

                ajustes = {}
                ids_train = train["id"].copy()
                ids_test = test["id"].copy()

                for tc in A.TRATAMIENTOS:
                    tratamiento = "libre" if tc is None else "fijo"
                    nombre = etiqueta + "_" + tratamiento

                    contexto = {
                        **identidad,
                        "direccion": direccion,
                        "banda_train": a,
                        "banda_test": b,
                        "Tc_fijo": tc,
                        "tratamiento": tratamiento,
                        "n_train": int(len(ids_train)),
                        "n_test": int(len(ids_test)),
                        "sha256_ids_train": A._hash_ids(ids_train),
                        "sha256_ids_test": A._hash_ids(ids_test),
                    }

                    diag, mejor = _ajuste(
                        A, train, test, k, tc, contexto, arranques,
                    )
                    _exigir(
                        np.array_equal(ids_train, train["id"])
                        and np.array_equal(ids_test, test["id"]),
                        f"filas alteradas entre tratamientos {contexto}",
                    )

                    ajustes[tc] = diag
                    fila.update({
                        campo + "_" + nombre: valor
                        for campo, valor in diag.items()
                    })

                    if diag["estado"] != "ok":
                        motivos.append(nombre + ":" + diag["estado"])

                    if tc is None:
                        _temperatura(
                            A, fila, a, mejor, refs[direccion, None],
                        )

                fijo, libre = ajustes[24.0], ajustes[None]
                rf, rl = fijo["rss_train"], libre["rss_train"]
                anidado = None
                diferencia = None
                tolerancia = None

                if rf is not None and rl is not None:
                    diferencia = rl - rf
                    tolerancia = ATOL_RSS + RTOL_RSS * abs(rf)
                    anidado = diferencia <= tolerancia
                    if not anidado:
                        motivos.append(etiqueta + ":anidamiento_RSS")

                fila["rss_libre_menos_fijo_" + etiqueta] = diferencia
                fila["tolerancia_RSS_" + etiqueta] = tolerancia
                fila["anidamiento_" + etiqueta] = anidado

                fila["delta_" + etiqueta] = (
                    libre["RMSE"] - fijo["RMSE"]
                    if libre["RMSE"] is not None
                    and fijo["RMSE"] is not None
                    and anidado is True
                    else None
                )

            fila["separacion_Tc_completo"] = (
                fila["Tc_A_completo"] - fila["Tc_B_completo"]
            )
            fila["separacion_Tc"] = (
                fila["Tc_A"] - fila["Tc_B"]
                if fila["Tc_A"] is not None and fila["Tc_B"] is not None
                else None
            )
            fila["cambio_separacion_Tc"] = (
                fila["separacion_Tc"] - fila["separacion_Tc_completo"]
                if fila["separacion_Tc"] is not None else None
            )

            fila["estado"] = "incompleto" if motivos else "ok"
            fila["motivos"] = _json(motivos)
            fila["C_reajuste"] = None
            fila["cambio_C"] = None
            fila["abs_cambio_C"] = None
            fila["efecto_reajuste"] = None
            fila["abs_efecto_reajuste"] = None
            fila["cambia_signo"] = None
            fila["cambia_signo_vs_S46"] = None

            if not motivos:
                c = fila["delta_AB"] - fila["delta_BA"]
                efecto = c - fila["C_S46"]

                fila["C_reajuste"] = c
                fila["cambio_C"] = c - c0
                fila["abs_cambio_C"] = abs(c - c0)
                fila["efecto_reajuste"] = efecto
                fila["abs_efecto_reajuste"] = abs(efecto)
                fila["cambia_signo"] = bool(np.sign(c) != np.sign(c0))
                fila["cambia_signo_vs_S46"] = bool(
                    np.sign(c) != np.sign(fila["C_S46"]),
                )

                _igual(
                    fila["cambio_C"],
                    fila["cambio_C_S46"] + efecto,
                    (identidad, "descomposición de influencia"),
                )

            resultados.append(fila)
            grupo.append(fila)

        validas = [x for x in grupo if x["estado"] == "ok"]

        agregado = {
            **base,
            "estado": "ok" if len(validas) == len(grupo) else "incompleto",
            "n_omisiones": len(grupo),
            "n_completas": len(validas),
            "n_incompletas": len(grupo) - len(validas),
            "bloques_incompletos": _json([
                x["bloque_omitido"] for x in grupo
                if x["estado"] != "ok"
            ]),
            "delta_AB_completo": ab0,
            "delta_BA_completo": ba0,
            "C_completo": c0,
            "Tc_A_completo": grupo[0]["Tc_A_completo"],
            "Tc_B_completo": grupo[0]["Tc_B_completo"],
            "separacion_Tc_completo": grupo[0]["separacion_Tc_completo"],
            "cambios_signo": sum(
                int(x["cambia_signo"]) for x in validas
            ),
            "cambios_signo_vs_S46": sum(
                int(x["cambia_signo_vs_S46"]) for x in validas
            ),
            "n_incumplimientos_anidamiento": sum(
                x["anidamiento_" + d] is False
                for x in grupo for d in ("AB", "BA")
            ),
            "Tc_cota_inferior_K": float(A.P.LB_FULL[4]),
            "Tc_cota_superior_K": float(A.P.UB_FULL[4]),
            "proximidad_Tc_K": PROXIMIDAD_TC_K,
            "rtol_cota": RTOL_COTA,
            "rtol_rss": RTOL_RSS,
            "atol_rss": ATOL_RSS,
            "atol_referencia": ATOL_REFERENCIA,
            "tol_cierre": A.TOL_CIERRE,
            "referencia_S46_verificada": True,
        }

        for campo in (
            "delta_AB", "delta_BA", "C_reajuste",
            "cambio_C", "abs_cambio_C",
            "efecto_reajuste", "abs_efecto_reajuste",
        ):
            _extremos(agregado, validas, campo)

        _extremos(agregado, grupo, "C_S46")

        # Se conserva la sensibilidad de cada temperatura disponible
        # aunque falle otro miembro de la comparación predictiva.
        for banda in ("A", "B"):
            nombre = "Tc_" + banda
            for campo in (
                nombre, "cambio_" + nombre,
                "abs_cambio_" + nombre, nombre + "_dist_cota",
            ):
                _extremos(agregado, grupo, campo)

            agregado[nombre + "_bloques_contacto"] = _json([
                x["bloque_omitido"] for x in grupo
                if x[nombre + "_contacto"] in ("inferior", "superior")
            ])
            agregado[nombre + "_bloques_proximos"] = _json([
                x["bloque_omitido"] for x in grupo
                if x[nombre + "_proxima"] is True
            ])

        _extremos(agregado, grupo, "separacion_Tc")
        _extremos(agregado, grupo, "cambio_separacion_Tc")

        resumen.append(agregado)

    _exigir(
        len(resultados) == len(omisiones),
        "cantidad de omisiones distinta de S46",
    )

    return resultados, arranques, resumen
