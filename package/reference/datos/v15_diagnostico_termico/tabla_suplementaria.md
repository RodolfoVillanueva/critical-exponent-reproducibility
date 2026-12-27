# Diagnóstico térmico (v0.20, Mejora 10) — tabla suplementaria

## Diferencias ascendente–descendente (máximas absolutas por configuración)

| Configuración | max\|Δγ\| | max\|Δβ\| | max\|ΔRSS\| |
|---|---:|---:|---:|
| Hc/10-38/N=0.000000/20-40 | 7.752e-07 | 1.346e-07 | 5.634e-10 |
| Hc/10-38/N=0.000000/30-40 | 4.374e-07 | 5.128e-08 | 2.046e-11 |
| Hc/10-38/N=0.333333/20-40 | 4.502e-07 | 4.510e-08 | 1.629e-10 |
| Hc/10-38/N=0.333333/30-40 | 4.650e-07 | 6.384e-08 | 7.233e-12 |

## Mínimos discretos y óptimos continuos

| Configuración | T_c discreto (K) | RSS discreto | T_c continuo (K) | RSS continuo | continuo ≤ discreto |
|---|---:|---:|---:|---:|---|
| N=0.000000, 20-40 | 23.25 | 291.060165750 | 23.203309216754548 | 291.045475714 | True |
| N=0.000000, 30-40 | 28.75 | 30.578533079 | 28.695122742830847 | 30.567742528 | True |
| N=0.333333, 20-40 | 25.5 | 234.839489670 | 25.45256706605018 | 234.813972030 | True |
| N=0.333333, 30-40 | 29.5 | 29.962715294 | 29.5401584061796 | 29.956292594 | True |

## Cambios de signo de D_gamma (intervalos entre nodos, sin raíz interpolada)

| N | intervalo | D_gamma izquierdo | D_gamma derecho |
|---|---|---:|---:|
| 0.000000 | 26.5–26.75 K | 0.002925 | -0.000978 |
| 0.333333 | 27.25–27.5 K | 0.002820 | -0.000861 |

## Coincidencia a 24 K frente al ajuste fijo

| Configuración | Δγ | Δβ | ΔRSS rel. | γ_ok | β_ok | rss_ok |
|---|---:|---:|---:|---|---|---|
| N=0.000000, 20-40 | -2.010e-09 | -3.948e-10 | 1.537e-15 | True | True | True |
| N=0.000000, 30-40 | 1.076e-07 | 1.445e-08 | 1.213e-13 | True | True | True |
| N=0.333333, 20-40 | -1.574e-08 | -2.410e-09 | 6.842e-15 | True | True | True |
| N=0.333333, 30-40 | 2.073e-07 | 2.520e-08 | 1.954e-13 | True | True | True |

## Coste descriptivo de imponer 24 K

R_w(24 K) divide el RSS del nodo de 24 K por el menor RSS entre los nodos convergentes de la misma configuración. El mínimo es discreto y se distingue del óptimo continuo.

| N | Ventana (kOe) | Mínimo discreto (K) | R_w(24 K) |
|---:|---|---:|---:|
| 0.000000 | 20-40 | 23.25 | 1.0165 |
| 0.000000 | 30-40 | 28.75 | 2.2027 |
| 0.333333 | 20-40 | 25.50 | 1.0790 |
| 0.333333 | 30-40 | 29.50 | 2.6512 |
