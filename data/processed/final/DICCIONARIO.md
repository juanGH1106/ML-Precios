# Diccionario de la base final — `panel_trimestre.parquet`

> Generada por `codes/05_panel.py`. Última actualización: 2026-12-08 (`ventas_lag1` y `volumen_ventas`).

## Qué es cada fila
- **Una celda de 200 × 200 m × un trimestre**, 2011–2022.
- 39.052 celdas × 48 trimestres = **1.874.496 filas**, 36 columnas.
- Están **todas** las combinaciones, también las celdas sin delitos ni ventas (cuentan como cero).
- El nivel temporal se cambia con `NIVEL` en `05_panel.py` (ej. `panel_semestre.parquet`).

## Reglas importantes
- **Lo que se predice** es el crimen del trimestre (`crimen_total`: todos los delitos, sin separar por tipo).
- **Las variables para predecir miran solo el pasado**: en la fila del trimestre *t* usan los
  trimestres *t-1, t-2…*, nunca el *t*. Las de GeoSampa se miden al 1 de enero del año.
- **2013 y 2017:** el crimen está **vacío** (no en cero), porque la base viene incompleta.
- **Para entrenar y evaluar, usar `fila_utilizable == True`** (1.093.456 filas, 28 trimestres).
- **Efectos fijos de celda:** `id_celda`. Las variables de GeoSampa son solo las que cambian en el tiempo.

En las tablas: **% vacío** = proporción de filas sin dato en toda la base; **Media** y **Máx** en
toda la base.

## 1. Identificación
| Variable | Tipo | Descripción |
|---|---|---|
| `id_celda` | texto | Identificador de la celda (ej. `c1645_f36945` = columna 1645, fila 36945 de la grilla). Sirve como efecto fijo y para unir con `grilla_200m.gpkg` |
| `share_dentro_municipio` | 0–1 | Parte de la celda dentro del municipio (menor a 1 en el borde). Media 0,97 |
| `periodo` | texto | Trimestre, ej. `2015T3` |
| `periodo_idx` | entero | Número de trimestre consecutivo: 0 = 2011T1, …, 47 = 2022T4 |
| `anio` | entero | Año |
| `sub_periodo` | entero | Trimestre del año (1 a 4). Sirve para estacionalidad |

## 2. Crimen del trimestre (lo que se predice)
Fuente: SPSafe (`crimen_sp_geo.parquet`), por **fecha del hecho**. Sin coordenadas por defecto ni
delitos de comisarías del interior. 16,7% vacío (= 2013 y 2017).

| Variable | Descripción | Media | Máx |
|---|---|---|---|
| `crimen_total` | **Variable principal**: todos los delitos (`es_delito = True`; quedan afuera solo los registros administrativos y "morte suspeita") | 1,36 | 733 |
| `crimen_faltante` | `True` en 2013 y 2017 (crimen vacío) | — | — |

No se separa por tipo de delito: la SSP cambia las etiquetas de los tipos entre años (ej. en 2016 cae
el robo de vehículo y suben en igual medida otros robos y hurtos), pero el total queda estable.
Robos y hurtos son el 98% de los delitos. Ver `data/A_DISCUTIR.md` (decidido 2026-12-07).

## 3. Ventas del trimestre (solo para describir: NO usar para predecir el mismo trimestre)
Fuente: ITBI (`itbi_ventas.parquet`), solo compraventas, por **fecha de la transacción**.

| Variable | Descripción | Media | Máx |
|---|---|---|---|
| `ventas` | Compraventas en la celda en el trimestre | 0,64 | 1.040 |
| `ventas_reventa` | Compraventas que no son obra nueva | 0,59 | 1.040 |
| `ventas_obra_nueva` | Ventas "en lote madre": departamentos nuevos registrados con el SQL del terreno (10+ ventas del mismo SQL en el año) | 0,05 | 551 |
| `ventas_por_manzana` | Ventas que solo se pudieron ubicar por manzana (menos precisas) | 0,07 | 551 |
| `volumen_ventas` | Precio × cantidad: suma de lo pagado en las compraventas del trimestre, en **millones de R$ nominales**. Cero si no hubo ventas | 0,31 | 1.058 |

## 4. Crimen pasado (para predecir)
| Variable | Descripción | % vacío | Media |
|---|---|---|---|
| `crimen_total_lag1` | `crimen_total` del trimestre anterior | 18,8% | 1,36 |
| `crimen_total_lag_anio` | `crimen_total` del mismo trimestre del año anterior | 25,0% | 1,36 |
| `crimen_total_ult12m` | Suma de `crimen_total` en los 4 trimestres anteriores. Vacío si alguno es de 2013/2017 o es el inicio de 2011 | 37,5% | 5,43 |

## 5. Mercado inmobiliario pasado (las señales del ITBI, para predecir)
**Predictora principal: `ventas_lag1`** (decidido 2026-12-08). En los modelos se le resta el promedio de
ventas por trimestre de la celda (efecto fijo).
Las demás usan los 4 trimestres anteriores (12 meses) y están vacías en 2011 (no hay 12 meses previos).

| Variable | Descripción | % vacío | Media |
|---|---|---|---|
| `ventas_lag1` | Compraventas del trimestre anterior. Vacío solo en 2011T1 | 2,1% | 0,63 |
| `volumen_ventas_lag1` | `volumen_ventas` del trimestre anterior (control). Vacío solo en 2011T1 | 2,1% | 0,31 |
| `ventas_ult12m` | Compraventas en los últimos 12 meses | 8,3% | 2,48 |
| `ventas_reventa_ult12m` | Ídem, solo reventas | 8,3% | 2,33 |
| `ventas_obra_nueva_ult12m` | Ídem, solo obra nueva (lote madre) | 8,3% | 0,15 |
| `ventas_cambio_ult12m` | Ventas de los últimos 12 meses menos las de los 12 meses anteriores | 16,7% | 0,12 |
| `log_precio_m2_mediana_ult12m` | Mediana del log del precio por m² (R$, nominal) de las reventas de los últimos 12 meses. Sin el 1% más bajo y más alto de cada año. Vacío si no hubo reventas con precio | 70,5% | 7,52 (≈ R$ 1.850/m²) |
| `n_precios_ult12m` | Cuántas ventas entran en esa mediana (para saber qué tan confiable es) | 0% | 2,13 |

Ojo: el precio es **nominal** (sin ajustar por inflación) y está vacío en ~70% de las filas.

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
| `pandemia` | `True` en 2020 y 2021 |
| `fila_utilizable` | `True` si hay crimen del trimestre **y** crimen de los 12 meses anteriores completo. Usar estas filas para entrenar y evaluar (58,3%) |
