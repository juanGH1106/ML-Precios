# Diccionario de la base final — `panel_semestre.parquet`

> Generada por `codes/05_panel.py`. Última actualización: 2026-12-08 (diccionario ampliado del ITBI; semestres; `fila_modelo`).

## Qué es cada fila
- **Una celda de 200 × 200 m × un semestre**, 2011–2022.
- 39.052 celdas × 24 semestres = **937.248 filas**, 86 columnas.
- Están **todas** las combinaciones, también las celdas sin delitos ni ventas (cuentan como cero).
- El nivel temporal se cambia con `NIVEL` en `comun.py`. Como robustez está también `panel_trimestre.parquet`: las
  mismas columnas, por trimestre (1.874.496 filas). Los números de estas tablas son los del semestre.

## Reglas importantes
- **Lo que se predice** es el crimen del semestre (`crimen_total`: todos los delitos, sin separar por tipo).
- **Las variables para predecir miran solo el pasado**: en la fila del semestre *t* usan los
  semestres *t-1, t-2…*, nunca el *t*. Las de GeoSampa se miden al 1 de enero del año.
- **2013 y 2017:** el crimen está **vacío** (no en cero), porque la base viene incompleta.
- **Para entrenar y evaluar, usar `fila_modelo == True`** (663.884 filas, 17 semestres).
- **Efectos fijos de celda:** `id_celda`. Las variables de GeoSampa son solo las que cambian en el tiempo.

En las tablas: **% vacío** = proporción de filas sin dato en toda la base; **Media** y **Máx** en
toda la base.

## 1. Identificación
| Variable | Tipo | Descripción |
|---|---|---|
| `id_celda` | texto | Identificador de la celda (ej. `c1645_f36945` = columna 1645, fila 36945 de la grilla). Sirve como efecto fijo y para unir con `grilla_200m.gpkg` |
| `share_dentro_municipio` | 0–1 | Parte de la celda dentro del municipio (menor a 1 en el borde). Media 0,97 |
| `periodo` | texto | Semestre, ej. `2015S2` |
| `periodo_idx` | entero | Número de semestre consecutivo: 0 = 2011S1, …, 23 = 2022S2 |
| `anio` | entero | Año |
| `sub_periodo` | entero | Semestre del año (1 o 2) |

## 2. Crimen del semestre (lo que se predice)
Fuente: SPSafe (`crimen_sp_geo.parquet`), por **fecha del hecho**. Sin coordenadas por defecto ni
delitos de comisarías del interior. 16,7% vacío (= 2013 y 2017).

| Variable | Descripción | Media | Máx |
|---|---|---|---|
| `crimen_total` | **Variable principal**: todos los delitos (`es_delito = True`; quedan afuera solo los registros administrativos y "morte suspeita") | 2,73 | 837 |
| `crimen_faltante` | `True` en 2013 y 2017 (crimen vacío) | — | — |

No se separa por tipo de delito: la SSP cambia las etiquetas de los tipos entre años (ej. en 2016 cae
el robo de vehículo y suben en igual medida otros robos y hurtos), pero el total queda estable.
Robos y hurtos son el 98% de los delitos. Ver `data/A_DISCUTIR.md` (decidido 2026-12-07).

## 3. Ventas del semestre (solo para describir: NO usar para predecir el mismo semestre)
Fuente: ITBI (`itbi_ventas.parquet`), solo compraventas, por **fecha de la transacción**.

| Variable | Descripción | Media | Máx |
|---|---|---|---|
| `ventas` | Compraventas en la celda en el semestre | 1,28 | 1.055 |
| `ventas_reventa` | Compraventas que no son obra nueva | 1,18 | 1.055 |
| `ventas_obra_nueva` | Ventas "en lote madre": departamentos nuevos registrados con el SQL del terreno (10+ ventas del mismo SQL en el año) | 0,10 | 623 |
| `ventas_por_manzana` | Ventas que solo se pudieron ubicar por manzana (menos precisas) | 0,14 | 623 |
| `volumen_ventas` | Precio × cantidad: suma de lo pagado en las compraventas del semestre, en **millones de R$ nominales**. Cero si no hubo ventas | 0,63 | 1.060 |

## 4. Crimen pasado (para predecir)
| Variable | Descripción | % vacío | Media |
|---|---|---|---|
| `crimen_total_lag1` | `crimen_total` del semestre anterior. **La usan los modelos** | 20,8% | 2,72 |
| `crimen_total_lag2` | `crimen_total` de dos semestres atrás. **La usan los modelos**; cuando está vacía (2011, 2014 y 2018), repiten `crimen_total_lag1` | 25,0% | 2,71 |
| `crimen_total_lag_anio` | `crimen_total` del mismo semestre del año anterior (en semestres, igual a `crimen_total_lag2`) | 25,0% | 2,71 |
| `crimen_total_ult12m` | Suma de `crimen_total` en los 2 semestres anteriores. Vacío si alguno es de 2013/2017 o es el inicio de 2011 | 33,3% | 5,42 |

## 5. Mercado inmobiliario pasado (las señales del ITBI, para predecir)
`ventas_lag1` y `volumen_ventas_lag1` las usan los scatters. Las demás usan los 12 meses anteriores y están vacías en
2011 (no hay 12 meses previos). **Las de los modelos están más abajo.**

| Variable | Descripción | % vacío | Media |
|---|---|---|---|
| `ventas_lag1` | Compraventas del semestre anterior. Vacío solo en 2011S1 | 4,2% | 1,25 |
| `volumen_ventas_lag1` | `volumen_ventas` del semestre anterior (control). Vacío solo en 2011S1 | 4,2% | 0,60 |
| `ventas_ult12m` | Compraventas en los últimos 12 meses | 8,3% | 2,47 |
| `ventas_reventa_ult12m` | Ídem, solo reventas | 8,3% | 2,33 |
| `ventas_obra_nueva_ult12m` | Ídem, solo obra nueva (lote madre) | 8,3% | 0,14 |
| `ventas_cambio_ult12m` | Ventas de los últimos 12 meses menos las de los 12 meses anteriores | 16,7% | 0,12 |
| `log_precio_m2_mediana_ult12m` | Mediana del log del precio por m² (R$, nominal) de las reventas de los últimos 12 meses. Sin el 1% más bajo y más alto de cada año. Vacío si no hubo reventas con precio | 70,5% | 7,51 (≈ R$ 1.820/m²) |
| `n_precios_ult12m` | Cuántas ventas entran en esa mediana (para saber qué tan confiable es) | 0% | 2,10 |

Ojo: `log_precio_m2_mediana_ult12m` es **nominal** (sin ajustar por inflación), está vacío en ~70% de las filas e
incluye ventas de una parte del inmueble, que tienen un precio por m² muy bajo.

**Variables de los modelos** (decidido 2026-12-08). Usan también el ITBI de 2010, así que 2011 está completo.
Transacciones del **semestre anterior**, por tipo de transacción y de inmueble (nunca vacías; cero si no hubo):

| Media por celda | `..._vivienda_lag1` | `..._comercio_lag1` | `..._otro_lag1` |
|---|---|---|---|
| `compraventa_...` | 0,928 | 0,107 | 0,230 |
| `remate_...` (remate o ejecución por deuda) | 0,028 | 0,004 | 0,005 |
| `otras_...` (dación, permuta, etc.) | 0,066 | 0,027 | 0,026 |

"Otro" incluye obra nueva, cocheras, terrenos e industrias. Las tres de `compraventa` suman `ventas_lag1`.

| Variable | Descripción | % vacío | Media |
|---|---|---|---|
| `precio_vivienda_rel_ult12m` | Precio por m² de las viviendas de la celda **relativo a la ciudad**: mediana, en los últimos 12 meses, del log del precio menos la mediana de la ciudad en ese semestre. 0 = igual que la ciudad; 0,10 ≈ 10% más cara. Solo compraventas del inmueble completo, sin obra nueva ni el 1% más bajo y más alto de cada año | 71,1% | −0,27 |

**Diccionario ampliado del ITBI** (2026-12-08): 38 variables del **semestre anterior**. Las usan `11_modelos.py` y
`12_mineria_itbi.py`. Son cantidades por celda (cero si no hubo), salvo cuatro que quedan vacías cuando no hay ventas:
`share_credito` (74% vacío), `prestamo_precio` (87%), `dispersion_precio` (87%) y `precio_vs_oficial` (74%).

| Grupo | Variable | Descripción | Media |
|---|---|---|---|
| Crédito | `itbi_credito_lag1` | Compraventas con algún monto financiado | 0,386 |
| Crédito | `itbi_credito_alto_lag1` | Compraventas con préstamo de más del 80% del precio | 0,075 |
| Crédito | `itbi_mcmv_lag1` | Compraventas con crédito del programa de vivienda social *Minha Casa Minha Vida* | 0,013 |
| Crédito | `itbi_share_credito_lag1` | Parte de las compraventas que tuvo crédito (0–1) | 0,267 |
| Crédito | `itbi_prestamo_precio_lag1` | Préstamo dividido precio, promedio de las ventas con crédito | 0,662 |
| Precio | `itbi_baratas_lag1` | Viviendas en el 25% más barato de la ciudad ese período (por m²) | 0,208 |
| Precio | `itbi_caras_lag1` | Viviendas en el 25% más caro | 0,208 |
| Precio | `itbi_dispersion_precio_lag1` | Desvío estándar del precio relativo de las viviendas vendidas en la celda | 0,543 |
| Precio | `itbi_bajo_oficial_lag1` | Compraventas pagadas muy por debajo del valor oficial de referencia (menos del 70% de lo habitual ese período) | 0,280 |
| Precio | `itbi_precio_vs_oficial_lag1` | Precio pagado / valor oficial, relativo a la ciudad (log, mediana) | -0,031 |
| Precio | `itbi_volumen_lag1` | Total pagado, medido en ventas medianas de la ciudad ese período | 2,242 |
| Tipo de transacción | `itbi_remates_lag1` | Remates judiciales o extrajudiciales | 0,016 |
| Tipo de transacción | `itbi_ejecuciones_lag1` | El acreedor se queda con el inmueble | 0,021 |
| Tipo de transacción | `itbi_dacion_lag1` | Daciones en pago | 0,024 |
| Tipo de transacción | `itbi_permutas_lag1` | Permutas | 0,016 |
| Tipo de transacción | `itbi_cesion_lag1` | Cesiones de derechos de compra | 0,026 |
| Tipo de transacción | `itbi_herencia_divorcio_lag1` | Excesos en particiones por herencia o divorcio y cesiones hereditarias | 0,011 |
| Tipo de transacción | `itbi_empresas_lag1` | Integración de capital, fusiones, cierres de empresas | 0,004 |
| Tipo de transacción | `itbi_sentencias_lag1` | Adjudicación compulsiva y otras sentencias | 0,003 |
| Tipo de transacción | `itbi_otros_actos_lag1` | Demás actos onerosos | 0,032 |
| Tipo de inmueble | `itbi_departamentos_lag1` | Compraventas de departamentos | 0,654 |
| Tipo de inmueble | `itbi_casas_lag1` | De casas | 0,270 |
| Tipo de inmueble | `itbi_flats_lag1` | De flats | 0,017 |
| Tipo de inmueble | `itbi_locales_lag1` | De locales | 0,028 |
| Tipo de inmueble | `itbi_oficinas_lag1` | De oficinas y consultorios | 0,062 |
| Tipo de inmueble | `itbi_cocheras_lag1` | De cocheras | 0,109 |
| Tipo de inmueble | `itbi_terrenos_lag1` | De terrenos | 0,026 |
| Tipo de inmueble | `itbi_industrias_lag1` | De industrias, talleres y depósitos | 0,008 |
| Tipo de inmueble | `itbi_obra_nueva_lag1` | Ventas en lote madre | 0,076 |
| Tipo de vivienda | `itbi_viv_chicas_lag1` | Viviendas de menos de 60 m² | 0,080 |
| Tipo de vivienda | `itbi_viv_grandes_lag1` | De más de 200 m² | 0,162 |
| Tipo de vivienda | `itbi_viv_nuevas_lag1` | De hasta 5 años | 0,202 |
| Tipo de vivienda | `itbi_viv_viejas_lag1` | De 40 años o más | 0,186 |
| Tipo de vivienda | `itbi_viv_calidad_baja_lag1` | De las 2 categorías de construcción más bajas del IPTU (de 6) | 0,163 |
| Tipo de vivienda | `itbi_viv_calidad_alta_lag1` | De las 3 categorías más altas del IPTU (de 6) | 0,175 |
| Operación | `itbi_contado_lag1` | Compraventas sin crédito | 0,879 |
| Operación | `itbi_parte_inmueble_lag1` | Compraventas de una parte del inmueble | 0,117 |
| Operación | `itbi_reventa_rapida_lag1` | El mismo inmueble ya se había vendido en los 2 años anteriores | 0,101 |

## 6. Entorno urbano que cambia en el tiempo (GeoSampa, al 1 de enero de cada año)
Fuente: `variables_geosampa.parquet` (`codes/07_variables_geosampa.py`). Sin vacíos.

| Variable | Descripción | Media | Máx |
|---|---|---|---|
| `dist_estacion_m` | Distancia (m) del centro de la celda a la estación de metro o tren abierta más cercana | 6.620 | 31.100 |
| `n_estaciones` | Estaciones dentro de la celda | 0,003 | 5 |
| `estacion_nueva_1km_ult_anio` | `True` si abrió una estación a menos de 1 km durante el año anterior | 0,4% | — |
| `dist_corredor_colectivo_m` | Distancia (m) al corredor exclusivo de colectivo más cercano en operación | 5.180 | 21.000 |
| `n_shoppings` | Shoppings abiertos en la celda | 0,001 | 1 |
| `share_parques` | Parte de la celda que es parque (0–1) | 0,09 | 1 |
| `share_favelas` | Parte de la celda que es favela (0–1), según año de implantación | 0,016 | 1 |
| `n_domicilios_favela` | Viviendas en favelas de la celda | 10 | 17.200 |
| `share_zeis` | Parte de la celda en Zona Especial de Interés Social. Hasta 2014, ley de 2004; desde 2015, Plan Director 2014 | 0,11 | 1 |
| `share_eje_estructuracion` | Parte de la celda en ejes de transformación urbana (densificación junto al transporte), desde 2015 | 0,02 | 1 |

Las fechas de apertura de estaciones se cargaron a mano (`data/raw/inauguraciones_estaciones.csv`);
algunas están sin verificar.

## 7. Indicadoras
| Variable | Descripción |
|---|---|
| `pandemia` | `True` en 2020 y 2021. Los modelos no la usan: llevan una dummy solo de 2020, que sale de `anio` |
| `fila_modelo` | `True` si hay crimen del semestre **y** del anterior. **Usar estas filas para entrenar y evaluar** (70,8%). También las usan los scatters |
| `fila_utilizable` | `True` si hay crimen del semestre **y** de los 12 meses anteriores completo (58,3%). Ya no se usa |
