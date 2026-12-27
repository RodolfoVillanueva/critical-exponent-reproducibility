# Campaña de controles emparejados (oleada 2B) — v0.20

## Configuración
- numpy=2.5.1  scipy=1.18.0
- sha256 isotermas_fig1.csv = 2a49b796978ac95f14369ebf51d5ce7b2f56a9d1f1a69abd31ef910d750ad254
- Tc focal = 24.0 K
- bloques inferiores = [5, 6, 7, 8, 9, 10, 11]
- bloques superiores = [13, 14, 15, 16, 17, 18]
- generador = numpy.random.Generator(numpy.random.PCG64(numpy.random.SeedSequence(clave)))
- ρ(E2) = 0.5  tol_recuperación=0.0005

- identidad 20-40: n_iso=14 n_pts=3425 hash_ids=8f59074842e143af T/H/M/w_exacto=True/True/True/True
- identidad 30-40: n_iso=14 n_pts=1703 hash_ids=56c0ee257ed897a6 T/H/M/w_exacto=True/True/True/True

## Controles exactos
- P0: recuperación global = True
- P0b: recuperación global = True

## Escala empírica por isoterma (antes de recortar ventanas)
- bloque=1 T_K=1.9969 sigma=0.0137426 respaldo=campos_ge_10000 n_tripletas=556
- bloque=2 T_K=3.99959 sigma=0.0145386 respaldo=campos_ge_10000 n_tripletas=542
- bloque=3 T_K=6.00161 sigma=0.0118996 respaldo=campos_ge_10000 n_tripletas=546
- bloque=4 T_K=8.00139 sigma=0.0111823 respaldo=campos_ge_10000 n_tripletas=542
- bloque=5 T_K=10.0014 sigma=0.0106558 respaldo=campos_ge_10000 n_tripletas=542
- bloque=6 T_K=12.0022 sigma=0.0111127 respaldo=campos_ge_10000 n_tripletas=215
- bloque=7 T_K=14.0002 sigma=0.0116454 respaldo=campos_ge_10000 n_tripletas=210
- bloque=8 T_K=16.0005 sigma=0.013558 respaldo=campos_ge_10000 n_tripletas=219
- bloque=9 T_K=18.0008 sigma=0.00860087 respaldo=campos_ge_10000 n_tripletas=269
- bloque=10 T_K=20.0018 sigma=0.0120358 respaldo=campos_ge_10000 n_tripletas=214
- bloque=11 T_K=22.0011 sigma=0.00995062 respaldo=campos_ge_10000 n_tripletas=263
- bloque=12 T_K=24.0007 sigma=0.00870377 respaldo=campos_ge_10000 n_tripletas=351
- bloque=13 T_K=26.0008 sigma=0.0107677 respaldo=campos_ge_10000 n_tripletas=251
- bloque=14 T_K=28.0003 sigma=0.010226 respaldo=campos_ge_10000 n_tripletas=252
- bloque=15 T_K=30.0002 sigma=0.0135157 respaldo=campos_ge_10000 n_tripletas=269
- bloque=16 T_K=32.0001 sigma=0.010574 respaldo=campos_ge_10000 n_tripletas=267
- bloque=17 T_K=34.0002 sigma=0.00965404 respaldo=campos_ge_10000 n_tripletas=243
- bloque=18 T_K=36.0005 sigma=0.0101261 respaldo=campos_ge_10000 n_tripletas=246
- bloque=19 T_K=38.0002 sigma=0.00900338 respaldo=campos_ge_10000 n_tripletas=228
- bloque=20 T_K=40.0002 sigma=0.00987799 respaldo=campos_ge_10000 n_tripletas=226
- bloque=21 T_K=42.0004 sigma=0.00789876 respaldo=campos_ge_10000 n_tripletas=211

## P1 (n=128)
  D_beta_map                   media=-0.000679339 desv=0.00213456 mediana=-0.000278324 q05=-0.00304936 q95=0.000639682 errMC=0.000189411 n=127/128
  D_gamma_map                  media=-0.00659764 desv=0.0256794 mediana=-0.00237441 q05=-0.0346107 q95=0.0094363 errMC=0.00227868 n=127/128
  D_beta_global                media=-1.42239e-07 desv=6.39628e-06 mediana=-1.93736e-07 q05=-1.01951e-05 q95=8.85038e-06 errMC=5.65357e-07 n=128/128
  D_gamma_global               media=-1.82361e-06 desv=3.16115e-05 mediana=-4.56916e-06 q05=-4.60359e-05 q95=5.59244e-05 errMC=2.79409e-06 n=128/128
  contraste_D_beta             media=-0.000679173 desv=0.00213469 mediana=-0.000276344 q05=-0.00305259 q95=0.000642061 errMC=0.000189423 n=127/128
  contraste_D_gamma            media=-0.00659597 desv=0.0256833 mediana=-0.00234142 q05=-0.0346271 q95=0.00950272 errMC=0.00227902 n=127/128
  freq_D_beta_map              freq_pos=0.2205 [0.2188,0.2266] errMC_bin=0.03679 n=127/128
  freq_D_gamma_map             freq_pos=0.2913 [0.2891,0.2969] errMC_bin=0.04032 n=127/128
  freq_D_beta_global           freq_pos=0.4688 [0.4688,0.4688] errMC_bin=0.04411 n=128/128
  freq_D_gamma_global          freq_pos=0.4297 [0.4297,0.4297] errMC_bin=0.04376 n=128/128
  freq_contraste_D_beta        freq_pos=0.2126 [0.2109,0.2188] errMC_bin=0.03631 n=127/128
  freq_contraste_D_gamma       freq_pos=0.2913 [0.2891,0.2969] errMC_bin=0.04032 n=127/128
  freq_disc_signo_beta         freq_pos=0.4961 [0.4922,0.5] errMC_bin=0.04437 n=127/128
  freq_disc_signo_gamma        freq_pos=0.5197 [0.5156,0.5234] errMC_bin=0.04433 n=127/128
  contrastes disponibles: 86/128
  poblaciones (denominador común): convergentes=127 admisible_historica=121 principal_soporte_exacto=86 admisibles(historica∩soporte)=84 perdida_soporte=41
    [convergentes n=127/128] contraste_D_gamma media=-0.00659597 errMC=0.00227902 | contraste_D_beta media=-0.000679173 errMC=0.000189423
    [admisible_historica n=121/128] contraste_D_gamma media=-0.00512363 errMC=0.000979187 | contraste_D_beta media=-0.000541322 errMC=8.40814e-05
    [principal_soporte_exacto n=86/128] contraste_D_gamma media=-0.0106365 errMC=0.00241024 | contraste_D_beta media=-0.00101317 errMC=0.000203603
    [admisible_historica_soporte_exacto n=84/128] contraste_D_gamma media=-0.00789923 errMC=0.00118474 | contraste_D_beta media=-0.000783152 errMC=0.000102888
    [perdida_soporte n=41/128] contraste_D_gamma media=0.00187919 errMC=0.00470462 | contraste_D_beta media=2.13991e-05 errMC=0.000383677
  fallos MAP: no_convergentes=1/256 no_admisibles=49 no_soporte_exacto=43
  fallos MAP (motivos): {'no_convergencia': 1, 'no_convergio': 1, 'r2_chi_bajo': 7, 'residuo_punto_fijo_excesivo': 1, 'soporte_no_exacto': 43}
  fallos global: no_convergentes=0/256 ambiguos=0 limite=0
  errores P1 marginales (media firmada / RMSE):
    map 20-40: err_beta_media=-0.000558728 rmse_beta=0.000914292 err_gamma_media=-0.00762298 rmse_gamma=0.0124638
    map 30-40: err_beta_media=-0.00123759 rmse_beta=0.00231793 err_gamma_media=-0.0142004 rmse_gamma=0.0271622
    global 20-40: err_beta_media=2.75179e-07 rmse_beta=4.64584e-06 err_gamma_media=-2.12875e-06 rmse_gamma=2.4243e-05
    global 30-40: err_beta_media=1.3294e-07 rmse_beta=7.30034e-06 err_gamma_media=-3.95236e-06 rmse_gamma=3.81752e-05
  errores P1 sobre índices COMUNES (n=86/128, principal_soporte_exacto):
    map 20-40: rmse_beta=0.000493439 rmse_gamma=0.00670141
    map 30-40: rmse_beta=0.00240063 rmse_gamma=0.0281003
    global 20-40: rmse_beta=4.89381e-06 rmse_gamma=2.49768e-05
    global 30-40: rmse_beta=7.38782e-06 rmse_gamma=3.67883e-05

## E1 (n=256)
  D_beta_map                   media=0.00288456 desv=0.00132615 mediana=0.00286395 q05=0.000645568 q95=0.00512736 errMC=8.28844e-05 n=256/256
  D_gamma_map                  media=0.088547 desv=0.00454948 mediana=0.0885755 q05=0.0810968 q95=0.0964318 errMC=0.000284343 n=256/256
  D_beta_global                media=-0.00326364 desv=7.13983e-05 mediana=-0.00326678 q05=-0.00337888 q95=-0.003142 errMC=4.46239e-06 n=256/256
  D_gamma_global               media=0.0367167 desv=0.000512303 mediana=0.0367058 q05=0.0358961 q95=0.0375888 errMC=3.20189e-05 n=256/256
  contraste_D_beta             media=0.0061482 desv=0.00132448 mediana=0.00613656 q05=0.00388446 q95=0.0084222 errMC=8.278e-05 n=256/256
  contraste_D_gamma            media=0.0518303 desv=0.00454143 mediana=0.0518795 q05=0.0442797 q95=0.0596362 errMC=0.000283839 n=256/256
  freq_D_beta_map              freq_pos=0.9766 [0.9766,0.9766] errMC_bin=0.009456 n=256/256
  freq_D_gamma_map             freq_pos=1 [1,1] errMC_bin=0 n=256/256
  freq_D_beta_global           freq_pos=0 [0,0] errMC_bin=0 n=256/256
  freq_D_gamma_global          freq_pos=1 [1,1] errMC_bin=0 n=256/256
  freq_contraste_D_beta        freq_pos=1 [1,1] errMC_bin=0 n=256/256
  freq_contraste_D_gamma       freq_pos=1 [1,1] errMC_bin=0 n=256/256
  freq_disc_signo_beta         freq_pos=0.9766 [0.9766,0.9766] errMC_bin=0.009456 n=256/256
  freq_disc_signo_gamma        freq_pos=0 [0,0] errMC_bin=0 n=256/256
  contrastes disponibles: 256/256
  poblaciones (denominador común): convergentes=256 admisible_historica=256 principal_soporte_exacto=256 admisibles(historica∩soporte)=256 perdida_soporte=0
    [convergentes n=256/256] contraste_D_gamma media=0.0518303 errMC=0.000283839 | contraste_D_beta media=0.0061482 errMC=8.278e-05
    [admisible_historica n=256/256] contraste_D_gamma media=0.0518303 errMC=0.000283839 | contraste_D_beta media=0.0061482 errMC=8.278e-05
    [principal_soporte_exacto n=256/256] contraste_D_gamma media=0.0518303 errMC=0.000283839 | contraste_D_beta media=0.0061482 errMC=8.278e-05
    [admisible_historica_soporte_exacto n=256/256] contraste_D_gamma media=0.0518303 errMC=0.000283839 | contraste_D_beta media=0.0061482 errMC=8.278e-05
    [perdida_soporte n=0/256] contraste_D_gamma media=None errMC=None | contraste_D_beta media=None errMC=None
  fallos MAP: no_convergentes=0/512 no_admisibles=0 no_soporte_exacto=0
  fallos MAP (motivos): {}
  fallos global: no_convergentes=0/512 ambiguos=0 limite=0

## E2 (n=256)
  D_beta_map                   media=0.00288526 desv=0.0022545 mediana=0.00286849 q05=-0.00104544 q95=0.00675314 errMC=0.000140906 n=256/256
  D_gamma_map                  media=0.0885341 desv=0.00772852 mediana=0.088662 q05=0.075993 q95=0.101697 errMC=0.000483033 n=256/256
  D_beta_global                media=-0.00326352 desv=0.000123173 mediana=-0.00327159 q05=-0.00345411 q95=-0.00304722 errMC=7.69829e-06 n=256/256
  D_gamma_global               media=0.0367296 desv=0.000883755 mediana=0.0367079 q05=0.0353037 q95=0.0382758 errMC=5.52347e-05 n=256/256
  contraste_D_beta             media=0.00614878 desv=0.00224948 mediana=0.00614905 q05=0.00224828 q95=0.0100272 errMC=0.000140592 n=256/256
  contraste_D_gamma            media=0.0518045 desv=0.00769444 mediana=0.0516622 q05=0.0393658 q95=0.0652804 errMC=0.000480902 n=256/256
  freq_D_beta_map              freq_pos=0.8945 [0.8945,0.8945] errMC_bin=0.0192 n=256/256
  freq_D_gamma_map             freq_pos=1 [1,1] errMC_bin=0 n=256/256
  freq_D_beta_global           freq_pos=0 [0,0] errMC_bin=0 n=256/256
  freq_D_gamma_global          freq_pos=1 [1,1] errMC_bin=0 n=256/256
  freq_contraste_D_beta        freq_pos=1 [1,1] errMC_bin=0 n=256/256
  freq_contraste_D_gamma       freq_pos=1 [1,1] errMC_bin=0 n=256/256
  freq_disc_signo_beta         freq_pos=0.8945 [0.8945,0.8945] errMC_bin=0.0192 n=256/256
  freq_disc_signo_gamma        freq_pos=0 [0,0] errMC_bin=0 n=256/256
  contrastes disponibles: 256/256
  poblaciones (denominador común): convergentes=256 admisible_historica=256 principal_soporte_exacto=256 admisibles(historica∩soporte)=256 perdida_soporte=0
    [convergentes n=256/256] contraste_D_gamma media=0.0518045 errMC=0.000480902 | contraste_D_beta media=0.00614878 errMC=0.000140592
    [admisible_historica n=256/256] contraste_D_gamma media=0.0518045 errMC=0.000480902 | contraste_D_beta media=0.00614878 errMC=0.000140592
    [principal_soporte_exacto n=256/256] contraste_D_gamma media=0.0518045 errMC=0.000480902 | contraste_D_beta media=0.00614878 errMC=0.000140592
    [admisible_historica_soporte_exacto n=256/256] contraste_D_gamma media=0.0518045 errMC=0.000480902 | contraste_D_beta media=0.00614878 errMC=0.000140592
    [perdida_soporte n=0/256] contraste_D_gamma media=None errMC=None | contraste_D_beta media=None errMC=None
  fallos MAP: no_convergentes=0/512 no_admisibles=0 no_soporte_exacto=0
  fallos MAP (motivos): {}
  fallos global: no_convergentes=0/512 ambiguos=0 limite=0
