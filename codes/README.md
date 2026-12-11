# Scripts del proyecto

Los scripts están numerados en el orden en que se corren. Todos se corren desde la raíz del repo,
por ejemplo: `python codes/00_grilla.py`.

> Este archivo se actualiza cada vez que se agrega o se cambia un script.
> Última actualización: 2026-12-11 (`17_logit.py`: el logit de elección de celda de Ignacio; el gráfico de con y sin ITBI pasó a `comun_modelos.py`; `16_robo_y_hurto.py`: robos y hurtos por separado); 2026-12-10 (`15_errores_espaciales.py`: dónde de la ciudad mejora o empeora la predicción con el ITBI, pedido de Ignacio); 2026-12-09 (`14_construccion.py`: ¿la construcción nueva del IPTU ayuda a predecir?; `preparar` de `comun_modelos.py` acepta otras variables); 2026-12-08 (`13_arboles.py` y `comun_modelos.py`; `12_mineria_itbi.py` y diccionario ampliado del ITBI; todo en semestres y con dummy de 2020; `11_modelos.py`; variables de los modelos en `05_panel.py`; clasificación del ITBI en `comun.py`; `09_scatter_efectos_fijos.py`; `10_scatter_por_tipo.py`, con cruces de transacción e inmueble y el cuadro de candidatas; `08_mapas_calor.py` también imprime las estadísticas descriptivas).

## Resumen

| Script | Qué hace | Necesita antes | Produce (en `data/processed/`) | Tiempo |
|---|---|---|---|---|
| `comun.py` | Definiciones compartidas (no se corre solo) | — | — | — |
| `00_grilla.py` | Arma la grilla de 200 × 200 m sobre el municipio | límite IBGE en `data/raw/limites/` | `grilla_200m.gpkg` | ~1 min |
| `01_crimen_spsafe.py` | Limpia la base de crimen SPSafe y ubica cada delito en la grilla | `00_grilla.py` y los CSV de SPSafe | `crimen_sp_geo.parquet`, `crimen_sin_coordenadas.parquet`, `crimen_cobertura_por_anio.csv`, `crimen_tipos.csv` | ~10 min |
| `02_descargar_geosampa.py` | Descarga de GeoSampa (fuente oficial) los lotes fiscales y las manzanas fiscales | conexión a internet | En `data/raw/GeoSampa/`: `lotes_fiscais.gpkg`, `quadras_fiscais.gpkg` | ~20–40 min |
| `03_iptu.py` | Limpia el catastro del IPTU 2011–2022 (una fila por inmueble, con su nº de condominio) | ZIPs del IPTU bajados a mano de GeoSampa | `iptu/iptu_AAAA.parquet` (uno por año), `iptu/iptu_resumen.csv` | ~20 min |
| `04_itbi.py` | Limpia las ventas del ITBI 2006–2022 y ubica cada venta en la grilla (edificio → lote → manzana) | `00`, `02`, `03` y los Excel del ITBI | `itbi_ventas.parquet`, `itbi_cobertura_por_anio.csv`, `itbi_ventas_por_celda.csv` | ~10 min (la 1ª vez) |
| `05_panel.py` | Arma la base final: panel celda × período (semestre por defecto) con crimen, variables del pasado (crimen, ventas, precio) y variables de GeoSampa | `00`, `01`, `04` (y `07` si existe) | `final/panel_<nivel>.parquet` | ~3 min |
| `06_descargar_geosampa_capas.py` | Descarga de GeoSampa las capas auxiliares que cambian en el tiempo (estaciones, corredores, shoppings, parques, favelas, ZEIS, ejes) | conexión a internet | En `data/raw/GeoSampa/capas/`: un `.gpkg` por capa | ~2 min |
| `07_variables_geosampa.py` | Convierte esas capas en variables por celda × año (medidas al 1 de enero) | `00`, `06` y `data/raw/inauguraciones_estaciones.csv` | `variables_geosampa.parquet` | ~3 min |
| `08_mapas_calor.py` | Mapa de calor de delitos y compraventas (promedio anual 2011–2022 por celda, escala logarítmica) y estadísticas descriptivas para la presentación | `00`, `05` | En `Presentacion/nueva/figuras/`: `mapa_calor_delitos_ventas.pdf` y `.png` | ~20 s |
| `09_scatter_efectos_fijos.py` | Dos scatters de delitos contra ventas del semestre anterior: sacando el efecto fijo de cada celda y la dummy de 2020, y además controlando por el volumen de transacciones (FWL) | `05` | En `Presentacion/nueva/figuras/`: `scatter_efectos_fijos` y `scatter_fwl_volumen` (`.pdf` y `.png`) | ~20 s |
| `10_scatter_por_tipo.py` | El mismo scatter, con un color por tipo de transacción (compraventa, remate, ejecución…) y por tipo de inmueble (vivienda, cochera, terreno…); viviendas por transacción y remates por inmueble | `04`, `05` | En `Presentacion/nueva/figuras/`: `scatter_tipo_transaccion`, `scatter_tipo_inmueble`, `scatter_vivienda_por_transaccion` y `scatter_remate_por_inmueble` (`.pdf` y `.png`) | ~30 s |
| `11_modelos.py` | Elige el mejor modelo lineal: mejor conjunto, Lasso y Ridge con 56 candidatas, comparados con una predicción sin modelo | `05` (o nada: el panel está en git) | En `modelos/`: `comparacion`, `mejor_conjunto`, `lasso_ridge` y `coeficientes` (`_semestre.csv`). Figuras `mejor_conjunto_semestre` y `lasso_ridge_semestre` | ~40 s |
| `12_mineria_itbi.py` | Data mining: prueba de a una las 54 variables del ITBI para ver si alguna se relaciona con los delitos del semestre siguiente | `05` (o nada: el panel está en git) | `modelos/mineria_itbi_semestre.csv` y la figura `mineria_itbi_semestre` | ~20 s |
| `comun_modelos.py` | Lo que comparten los modelos: filas, variables, años de prueba, preparación y medidas (no se corre solo). `preparar(anio, candidatas)` puede preparar otras variables (lo usa `14`). `grafico_con_y_sin()` dibuja el gráfico de todos los modelos con y sin ITBI (lo usan `13` y `17`) | — | — | — |
| `13_arboles.py` | Random Forest y gradient boosting, con y sin datos inmobiliarios | `11` | `modelos/arboles_semestre.csv`, `modelos/arboles_configuraciones_semestre.csv` y la figura `con_y_sin_itbi_semestre` | ~50 min |
| `14_construccion.py` | ¿La construcción nueva (del IPTU) ayuda a predecir el crimen? Lasso, Random Forest y gradient boosting con y sin construcción, y placebo | `03`, `04` (puntos de lotes en `data/interim/`), `05` | `construccion_celda_anio.parquet`; en `modelos/`: `construccion_semestre.csv` y `construccion_configuraciones_semestre.csv`; figura `con_y_sin_construccion_semestre` | ~5 min (~15 la 1ª vez) |
| `15_errores_espaciales.py` | Error del Random Forest celda por celda, con y sin ITBI y con placebo: mapas, distribución del cambio y grupos de celdas | `05` | `modelos/predicciones_rf_semestre.parquet`, `modelos/errores_por_celda_semestre.csv`; figuras `mapa_errores_rf`, `distribucion_errores_rf`, `errores_por_grupo_rf` | ~15 min la 1ª vez (después ~1 min) |
| `16_robo_y_hurto.py` | Los mismos modelos, prediciendo robos y hurtos por separado (con el crimen pasado del mismo tipo) | `01`, `05` | `modelos/robo_y_hurto_lineales_semestre.csv` y `modelos/robo_y_hurto_arboles_semestre.csv` | ~1 min (lineales) + ~40 min (Random Forest) |
| `17_logit.py` | El modelo económico de Ignacio: logit de elección de celda (= Poisson con efecto fijo de celda y de semestre), solo con crimen pasado, con ITBI y placebo. Redibuja el gráfico de con y sin ITBI sumando el logit | `05` (y `11` y `13` para el gráfico) | `modelos/logit_semestre.csv`; figura `con_y_sin_itbi_semestre` | ~2 min |

---

## `comun.py`
Tiene lo que comparten todos los scripts, para que no haya diferencias entre bases:
- **Rutas** de las carpetas (`data/raw`, `data/interim`, `data/processed`), del límite del municipio y
  de los crudos grandes (`CARPETA_SPSAFE`, `CARPETA_ITBI`, `CARPETA_GEOSAMPA`, `CARPETA_IPTU_ZIPS`,
  `CARPETA_CAPAS`). Son relativas a la raíz del repo: el código corre igual en cualquier compu.
  **Ninguna ruta se escribe en los scripts**: si un archivo cambia de lugar, se cambia acá.
- **Tiempo:** `NIVEL` (semestre; se puede cambiar para un solo script con la variable de entorno `NIVEL_TP`; para probar con trimestres se cambia acá y se corren 05, 09, 10 y 11), `ANIO_DUMMY`
  (2020) y `ANIO_GUARDADO` (2022). `PANEL` es la base final de ese nivel.
- **Parámetros de la grilla:** tamaño de celda (`TAMANIO_CELDA = 200` metros) y proyección en metros
  (`CRS_METROS = 31983`, SIRGAS 2000 / UTM 23S).
- **`coordenadas_a_celda(x, y)`**: dice en qué columna y fila de la grilla cae un punto en metros.
- **`id_celda(col, fila)`**: arma el identificador de la celda (ej. `c1645_f36945`).
- **`DICCIONARIO_ITBI`**: nombres y grupos de las 38 variables del diccionario ampliado.
- **`clasificar_itbi`**: le pone a cada transacción su tipo de transacción y de inmueble (la usan `05` y `10`).
- **`sacar_efecto_fijo`** y **`relacion`**: restan el promedio de cada celda y el efecto de la dummy de 2020, y calculan la pendiente, su error
  estándar y la correlación (las usan `09` y `10`).

Si se cambia el tamaño de la celda acá, hay que volver a correr todos los scripts.

## `00_grilla.py`
1. Lee el límite oficial del municipio de São Paulo (IBGE, 1.521 km²) y lo pasa a metros.
2. Arma todas las celdas de 200 m del rectángulo que contiene al municipio. Las celdas arrancan en
   múltiplos de 200 m, así que cualquier punto cae siempre en la misma celda.
3. Se queda con las celdas que tocan el municipio: **39.052 celdas**.
4. Para cada celda guarda: `id_celda`, `col`, `fila`, `share_dentro_municipio` (proporción del área
   dentro del municipio; menor a 1 en el borde), `lat_centro`, `lon_centro` y la geometría.

**Resultado:** `grilla_200m.gpkg` (se puede abrir en QGIS).

## `01_crimen_spsafe.py`
Lee los CSV de SPSafe 2006–2022 de `data/raw/SPSafe/csv/` (`CARPETA_SPSAFE` en `comun.py`).
1. **Lee cada año** solo con las columnas útiles (tipo de delito, fechas, coordenadas, dirección,
   delegacía, si hubo vehículo/celular).
2. **Valida coordenadas:** las que están fuera del estado de SP o vacías se marcan como faltantes.
3. **Una fila por delito:** la base original tiene una fila por persona u objeto. Un delito se
   identifica con año + nº de BO + delegacía + tipo de delito. Guarda cuántas filas tenía
   (`n_filas_origen`) y si involucró vehículo o celular.
4. **Fechas:** día y hora del hecho; también fechas de denuncia y de registro del BO.
5. **Filtro de São Paulo:** se queda con los puntos dentro del límite del municipio.
6. **Clasifica el tipo de delito:** convierte los ~550 textos de `NATUREZA_APURADA` en grupos
   (`delito_grupo`), objeto (`delito_objeto`), `violento`, `es_delito` y `ato_infracional`.
   Las reglas están en `REGLAS_GRUPO`, al principio del script.
7. **Delegacías de la capital:** las que tienen al menos 50% de sus delitos con coordenadas dentro de
   SP. Sirve para separar los delitos de la capital que no tienen coordenadas.
8. **Grilla:** asigna cada delito a su celda de 200 m.
9. **Guarda** los resultados y borra los archivos temporales de `data/interim/`.

**Resultados:**
| Archivo | Contenido |
|---|---|
| `crimen_sp_geo.parquet` | Base principal: delitos dentro de SP con coordenada, celda, fecha y tipo (2.378.798 filas) |
| `crimen_sin_coordenadas.parquet` | Delitos de la capital sin coordenadas, con dirección (976.448 filas) |
| `crimen_cobertura_por_anio.csv` | Cuántos registros quedan en cada paso, por año |
| `crimen_tipos.csv` | Clasificación de cada tipo de delito, para revisar a mano |

Lista completa de variables: ver el README principal.
Problemas encontrados en los datos: ver `data/A_DISCUTIR.md`.

## `02_descargar_geosampa.py`
Descarga dos capas del servicio oficial de mapas de la Prefeitura
(`https://wfs.geosampa.prefeitura.sp.gov.br`). Son solo datos geográficos, no programas.
- **`lote_cidadao`** (~1,69 millones de lotes): polígono de cada lote fiscal con su SQL
  (`cd_setor_fiscal`, `cd_quadra_fiscal`, `cd_lote`, `cd_digito_sql`), número de condominio
  (`cd_condominio`), situación (activo/cancelado), uso, área de terreno y área construida.
  **Incluye lotes cancelados**, lo que ayuda a ubicar ventas viejas cuyo SQL ya no existe.
- **`quadra_fiscal`** (~64 mil manzanas): polígono de cada manzana fiscal (setor + quadra). Es el
  respaldo para las ventas que no encuentran su lote.

Pasos:
1. Le pregunta al servidor cuántos registros tiene cada capa.
2. Baja de a 30.000 registros (el máximo que entrega el servidor), en orden fijo, en coordenadas
   en metros (EPSG:31983). Si se corta, al volver a correrlo retoma desde lo que falta.
3. Junta todas las partes, chequea que no falte ninguna y guarda un GeoPackage por capa.
4. Borra las partes temporales.

Los archivos quedan en `data/raw/GeoSampa/`, que no va a git porque son grandes.

## `03_iptu.py`
Lee los ZIPs del IPTU de `data/raw/GeoSampa/IPTU/` (`IPTU_2011.zip` … `IPTU_2022.zip`).
**Se bajan a mano** de GeoSampa (capa Lote → "Saiba mais sobre a camada" → botón "IPTU"): el sitio
bloquea la descarga automática.
1. **Lee de a pedazos** (cada CSV pesa 700–900 MB y la compu tiene poca memoria libre).
2. **Columnas por posición:** el orden es igual todos los años, pero algunos nombres cambian.
   El script verifica algunos encabezados y avisa si un año viene distinto.
3. **Números en dos formatos:** 2011–2015 usan coma decimal (`808,00`); desde 2016, punto con ceros
   adelante (`0003340.00`). La codificación del texto también cambia (2022 viene en latin-1).
4. **SQL** a 11 dígitos (igual que en el ITBI), partido en `setor`, `quadra`, `lote`.
5. **Condominio:** `NUMERO DO CONDOMINIO` = `00-0` si no es edificio. Si no, arma
   `clave_condominio` = setor + quadra + nº de condominio, que es la clave del edificio en el mapa de lotes.
6. Guarda un parquet por año en `data/processed/iptu/`. Si un año ya está, lo saltea.

Variables: `sql`, `setor`, `quadra`, `lote`, `condominio`, `es_condominio`, `clave_condominio`,
`fraccion_ideal`, áreas (terreno, construida, ocupada), valores fiscales del m² (terreno, construcción),
`anio_construccion`, `pavimentos`, `testada`, `tipo_uso`, `tipo_padrao`, `tipo_terreno`,
`factor_obsolescencia`, `codlog`, `numero_puerta`, `cep`, `anio_iptu`.

**Resultado:** de 3,03 millones de inmuebles (2011) a 3,59 millones (2022), sin SQL repetidos;
de 26.662 a 35.689 edificios en condominio.

## `04_itbi.py`
Lee los Excel del ITBI de `data/raw/ITBI/` (2006–2022; el nombre del archivo no importa: el mes
y el año salen del nombre de cada hoja).
1. **Lectura:** solo las hojas de meses (`JAN-2011`, …); la hoja = mes en que se **pagó** el impuesto
   (`anio_pago`, `mes_pago`). Columnas **por posición** (desde 2019 la col. 27 está mal nombrada "ACC").
   Lo leído se guarda en `data/interim/itbi_leido.parquet` para no releer los Excel.
2. **Limpieza:** SQL a 11 dígitos; fechas y montos a número; `es_compraventa` (naturaleza
   "1.Compra e venda"); `precio_m2` = valor / área construida; año y mes de la **transacción**
   (puede ser anterior al pago: hay ventas desde 1994).
3. **Ventas en lote madre** (`venta_en_lote_madre`): 10 o más ventas del mismo SQL en el mismo año
   (`n_ventas_mismo_sql_anio`). Son departamentos nuevos (en pozo) registrados con el SQL del
   terreno original. Se marcan, no se borran; su `precio_m2` queda vacío porque el área es la del
   terreno. Ver `data/A_DISCUTIR.md`.
4. **Puntos:** un punto interior de cada lote, de cada edificio (setor + quadra + condominio) y de
   cada manzana (setor + quadra, juntando subquadras). Se guardan en `data/interim/`.
5. **Unidad → edificio con el IPTU:** busca cada SQL del ITBI en los 12 años del IPTU. Si un SQL
   cambió de edificio entre años (1.231 casos), usa el año más reciente.
6. **Ubicación** (`precision_ubicacion`): `condominio` → `lote` → `manzana` → `sin_ubicar`.
   `manzana_celdas_max`: cuántas celdas puede tocar como máximo la manzana (por su rectángulo).
7. **Celda** (`id_celda`) y `en_grilla` (si la celda está en la grilla del municipio).

**Resultados:**
| Archivo | Contenido |
|---|---|
| `itbi_ventas.parquet` | Una fila por guía de ITBI (1.976.822), con ubicación y celda |
| `itbi_cobertura_por_anio.csv` | Por año de transacción: ventas por precisión de ubicación, compraventas, ventas en lote madre |
| `itbi_ventas_por_celda.csv` | Compraventas 2011–2022 por celda-período (mes/trimestre/semestre/año): promedio, % con cero, % con 5 o más |

**Ubicación lograda (2011–2018):** ~70% por edificio, ~25% por lote, ~2–4% por manzana, ~0% sin ubicar.
Desde 2019 sube "manzana" (33% en 2022), casi todo por las ventas en lote madre.

## `05_panel.py`
Arma la base final: **una fila por celda × período**. El nivel temporal es un parámetro (`NIVEL`, en
`comun.py`: `mes`, `trimestre`, `semestre` o `anio`); por defecto **semestre** (decidido 2026-12-08).
Con semestre: 39.052 celdas × 24 semestres = 937.248 filas.
1. **Esqueleto:** todas las celdas × todos los períodos 2011–2022 (también las celdas sin nada → cero).
2. **Crimen del período** (lo que se predice):
   - Se excluyen las **coordenadas por defecto**: puntos exactos con 100 o más delitos y al menos 40%
     de calles distintas (16 puntos, casi todos de 2011–2014). También todos los delitos de las
     50 comisarías del interior que caen mayormente en esos puntos. En total: 23.632 delitos.
   - `crimen_total` (principal) = **todos los delitos** (`es_delito = True`), sin separar por tipo:
     la SSP cambia las etiquetas de los tipos entre años, pero el total es estable (decidido 2026-12-07).
   - 2013 y 2017 quedan **vacíos** (`crimen_faltante`), no en cero.
3. **Ventas del período** (compraventas): `ventas`, `ventas_reventa`, `ventas_obra_nueva` (lote
   madre), `ventas_por_manzana`, `volumen_ventas` (precio × cantidad, millones de R$). Sirven para describir; NO para predecir el mismo período.
4. **Variables para predecir: solo el pasado** (períodos t-1, t-2…; nunca el período t):
   - Crimen: `crimen_total_lag1` (período anterior), `crimen_total_lag_anio` (mismo período del año
     anterior), `crimen_total_ult12m` (suma de los últimos 12 meses; vacío si la ventana toca 2013/2017).
   - Ventas: `ventas_lag1` (período anterior), `volumen_ventas_lag1` (control), `ventas_ult12m`, `ventas_reventa_ult12m`, `ventas_obra_nueva_ult12m`,
     `ventas_cambio_ult12m` (últimos 12 meses menos los 12 anteriores).
   - Precio: `log_precio_m2_mediana_ult12m` = mediana del log del precio por m² de las **reventas**
     de los últimos 12 meses (se descarta el 1% más bajo y más alto de cada año);
     `n_precios_ult12m` = cuántas ventas entran en esa mediana.
   La ventana se cambia con `VENTANA_MESES`.
   - **Para los modelos (decidido 2026-12-08):** `crimen_total_lag2` (dos períodos atrás); transacciones del período
     anterior en 9 columnas, {compraventa, remate, otras} × {vivienda, comercio, otro}; y
     `precio_vivienda_rel_ult12m`, el precio por m² de las viviendas relativo a la ciudad. Usan también el ITBI de 2010.
   - **Diccionario ampliado del ITBI** (Paso 5f): 38 variables del período anterior, `itbi_..._lag1`: crédito, precio, tipo de
     transacción, de inmueble y de vivienda, y operación. Las describe `final/DICCIONARIO.md`.
5. **Variables de GeoSampa** (si existe `variables_geosampa.parquet`): se pegan por celda y año.
6. **Indicadoras:** `pandemia` (2020–2021), `fila_modelo` (hay crimen actual y del período anterior:
   **la usan los modelos y los scatters**) y `fila_utilizable` (hay crimen de los 12 meses anteriores; ya no se usa).

**Resultado con semestre:** `fila_modelo` tiene 663.884 filas (17 semestres). Exigiendo 12 meses serían 14: se
perderían 2011, 2014 y 2018 enteros. Hay precio en ~30–35% de las celdas.

## `06_descargar_geosampa_capas.py`
Descarga de GeoSampa (mismo servidor que `02`) **solo las capas que cambian en el tiempo**, porque
el modelo usa efectos fijos de celda (lo fijo queda absorbido). La lista está en `CAPAS`, al
principio del script: estaciones de metro y tren, corredores de colectivo, shoppings, parques,
favelas, ZEIS (ley 2004 y Plan Director 2014) y ejes de estructuración (Plan Director 2014).
Las capas chicas se bajan de una vez; las grandes, por partes ordenadas. Saltea las ya bajadas.

## `07_variables_geosampa.py`
Variables por **celda × año**, medidas al **1 de enero** de cada año (una estación inaugurada en
septiembre de 2018 cuenta desde 2019), para no usar información del futuro.
| Variable | Qué mide | Celdas que cambian 2011–2022 |
|---|---|---|
| `dist_estacion_m` | Distancia (m) del centro de la celda a la estación de metro/tren abierta más cercana | 15.984 |
| `n_estaciones` | Estaciones dentro de la celda | 31 |
| `estacion_nueva_1km_ult_anio` | Abrió una estación a menos de 1 km durante el año anterior | 1.505 |
| `dist_corredor_colectivo_m` | Distancia al corredor de colectivo en operación más cercano | 4.859 |
| `n_shoppings` | Shoppings abiertos en la celda | 11 |
| `share_parques` | Proporción de la celda que es parque (solo parques existentes) | 1.480 |
| `share_favelas`, `n_domicilios_favela` | Área de favela y viviendas en favelas (por año de implantación) | 148 / 40 |
| `share_zeis` | Área ZEIS: ley 2004 hasta 2014, Plan Director desde 2015 | 9.749 |
| `share_eje_estructuracion` | Área de ejes de transformación urbana (desde 2015) | 2.989 |

**Fechas de estaciones:** GeoSampa no las tiene. Están en `data/raw/inauguraciones_estaciones.csv`,
armada a mano desde Wikipedia (columna `verificado`: "si" = leída textualmente; "no" = resumen o
memoria, **revisar**). Las estaciones que no figuran se asumen abiertas antes de 2011. La línea
17-Ouro (2026) y Varginha (posterior a 2022) aparecen en el mapa pero quedan con su fecha real.
Sin fecha → se asume anterior a 2011 (shoppings, parques, favelas sin año).
Se deja afuera la zonificación general (su cambio de 2017 es en parte artificial; ver `A_DISCUTIR.md`).

## `08_mapas_calor.py`
Una figura para la motivación con dos mapas de São Paulo sobre la grilla de 200 m: **todos los
delitos** (`crimen_total` del panel) a la izquierda y las **compraventas** (`ventas`, ITBI, incluida
la obra nueva) a la derecha. Tiene el tamaño de la diapositiva 16:9.
- Delitos: promedio por año de los 10 años con datos (sin 2013 ni 2017). Ventas: promedio de 2011–2022.
- Escala logarítmica (pocas celdas concentran casi todo); gris = cero en todo el período; el tope de
  color es el percentil 99,5. Crimen en naranja y ventas en azul (los colores de la presentación).
- Imprime la concentración (qué parte del total tiene el 10% de celdas con más) y la correlación de
  rangos entre delitos y ventas, con todas las celdas y solo con las que tienen delitos y ventas.
- Imprime los números de la diapositiva "Estadísticas descriptivas": promedio, mediana, mínimo y máximo
  por celda (sin contar las celdas en cero) y cuántas celdas tienen delitos, ventas, ambos o ninguno.

**Resultado:** el 10% de celdas con más delitos tiene el 56% de los delitos; el 10% con más ventas,
el 74% de las ventas. Correlación de rangos por celda: 0,78 con todas las celdas, pero 0,26 entre las
~18.800 que tienen delitos y ventas (la alta se debe en buena parte a las celdas vacías de la zona rural).
Los picos están en lugares distintos: la mitad del 1% de celdas con más delitos está a menos de 3 km de
la Sé; el centro del 1% con más ventas queda a 4,4 km hacia el sudoeste (solo 39 de 390 celdas coinciden).

## `09_scatter_efectos_fijos.py`
Responde: cuando en una celda se vende más que lo habitual, ¿después hay más denuncias que lo habitual?
1. Usa las 18.655 celdas que alguna vez tuvieron delitos y ventas, en los 15 semestres de los modelos (sin 2022).
2. **Saca el efecto fijo:** a los delitos del semestre y a las ventas del semestre anterior les
   resta el promedio de la propia celda y el efecto de la dummy de 2020.
3. Dibuja una muestra de 20.000 puntos, los promedios de 20 grupos de igual tamaño y la recta (los
   promedios y la recta usan todas las observaciones).
4. **Segundo gráfico (FWL):** a los delitos de hoy y a las ventas de ayer les saca también lo que explica
   el volumen del semestre anterior (`volumen_ventas_lag1`) y grafica los residuos. La pendiente es igual
   al coeficiente de las ventas en la regresión completa (el script lo comprueba).
5. Imprime la pendiente y pruebas: con efecto de semestre, sin extremos, en logaritmos y en bloques de 1 km.

**Resultado:** la correlación es 0,10 sin sacar el efecto fijo y **0,00** al sacarlo (pendiente 0,004; error estándar
0,005). En bloques de 1 km y en logaritmos aparece una relación negativa chica (−0,04; −0,03 con efecto de semestre).
Controlando por el volumen, la pendiente también es cero (0,0001; 0,0066).

## `10_scatter_por_tipo.py`
Igual que `09` (mismas celdas y semestres, efecto fijo de celda y dummy de 2020, transacciones del semestre anterior),
pero con un panel y un color por tipo. El último panel compara las pendientes (IC 95%).
1. **Tipo de transacción** (por el texto de `naturaleza`): compraventa · remate (*arrematação*) · ejecución por
   deuda (*resolução da alienação fiduciária por inadimplemento* y *adjudicação* en procesos de cobro) ·
   dación en pago o permuta · otras.
2. **Tipo de inmueble** (solo compraventas, por `desc_uso_iptu`): vivienda · obra nueva (ventas en lote madre:
   van aparte porque el IPTU todavía las llama "terreno") · cochera · terreno · comercial y otros.
3. Cada panel dibuja una muestra: hasta 3.000 observaciones con transacciones de ese tipo y 3.000 sin.
   Las rectas usan todos los datos.
4. **Cruces, en un solo plot con colores:** viviendas por transacción (compraventa, remate, otro) y remates por
   inmueble (vivienda, comercio, terreno, otro). Puntos: hasta 1.500 observaciones con transacciones por color,
   con un poco de ruido horizontal (solo en el dibujo) para que no se apilen.
   "Otro" en remates: cocheras, industrias, depósitos, etc.
5. Imprime el cuadro de la diapositiva "Paso 2: 18 variables candidatas", con las categorías que usan
   los modelos (remates y ejecuciones juntos; obra nueva en "otro").

**Resultado (semestres, 2011–2021):** ningún tipo de transacción predice los delitos de forma robusta. El remate da
−0,55 (error estándar 0,29), pero −0,04 sin los delitos extremos.
Por inmueble, solo los **terrenos**: −0,12 (0,03). Aguanta sin extremos, con errores por zona de 2 km y controlando por
crimen pasado, y las ventas del semestre *siguiente* no muestran relación (−0,03; 0,03). Pero **en trimestres no es
robusto:** −0,04 (0,02), y las ventas del trimestre siguiente dan lo mismo. Tampoco mejora la predicción.

## `11_modelos.py`
Busca el mejor modelo lineal para predecir los delitos del próximo semestre. Hace los pasos 1 a 5 de la diapositiva
"¿Cómo elegimos el mejor modelo?". Los árboles están en `13_arboles.py`. Necesita `scikit-learn`.
1. **Candidatas (56):** crimen del último semestre y del anteúltimo (si cae en un año sin datos, se repite el último, así
   no se pierden filas), y 54 del ITBI: transacciones por tipo (9 cruces y 6 totales), precio de la
   vivienda y las 38 del diccionario ampliado.
2. **Preparación:** a cada variable le resta el promedio de su celda (efecto fijo) y el efecto de la dummy de 2020, y la
   divide por su desvío estándar. Todo se calcula solo con los años de entrenamiento.
3. **Mejor conjunto:** con 56 candidatas hay 2⁵⁶ combinaciones. Primero filtra las 16 variables del ITBI que más explican los
   delitos del entrenamiento, descontado el crimen pasado; después prueba las 262 mil combinaciones con OLS. Para cada tamaño se queda con la mejor en el
   entrenamiento, y elige el tamaño con menor error promedio en 2016, 2019, 2020 y 2021 (siempre entrenando con los
   años anteriores). Las combinaciones que repiten información (un total y todas sus partes) se saltean.
4. **Lasso y Ridge,** con las mismas variables ya preparadas (sin efecto fijo y estandarizadas). Prueba 121 penalizaciones y
   elige la de menor error promedio en las cuatro pruebas. También los corre solo con crimen pasado, para comparar.
5. **Comparación** con dos predicciones sin modelo (promedio de los últimos 12 meses y repetir el último semestre) y con
   el efecto fijo solo. Dos medidas: el error y qué parte de los delitos cae en el 5% de celdas con más riesgo previsto.

**2022 no se carga:** queda guardado para una sola prueba final.
**La dummy de 2020** siempre está en el modelo, pero solo actúa cuando 2020 está en el entrenamiento (prueba 2021). Para
predecir el propio 2020 no sirve: en los años anteriores siempre vale cero.

**Resultado:** mejor conjunto elige solo las dos variables de crimen, en las cuatro pruebas. El ITBI no entra. El error es
4,96 contra 5,01 de la predicción sin modelo, pero le gana solo en 2020. En trimestres elige lo mismo (2,960 contra 2,955).
Lasso da 4,97 y Ridge 4,95 (4,94 sin datos inmobiliarios). OLS con las 56 candidatas: 4,98. Sumar las dos variables
significativas de `12` no cambia el error.

## `12_mineria_itbi.py`
Data mining: ¿alguna de las 54 variables del ITBI se relaciona con los delitos del semestre siguiente? Prueba cada una por
separado, con efecto fijo de celda, dummy de 2020 y crimen pasado. Errores agrupados por zonas de 2 km.

**El riesgo:** probando 54 variables, unas 3 dan "significativas" por casualidad. Por eso una variable **pasa** solo si:
1. supera un límite más exigente (Bonferroni: t de 3,3 en vez de 1,96);
2. aparece con el mismo signo en las dos mitades de la ciudad (zonas al azar);
3. aguanta con un efecto por semestre y sin el 1% de delitos más extremos de cada lado;
4. pasa el placebo: lo que se vende en el semestre *siguiente* no se relaciona con los delitos de hoy.

**Resultado:** pasan 2 de 54. **Ventas de viviendas de calidad alta:** +0,028 delitos por venta (t = 3,4). **Terrenos:** −0,082
(t = −3,9). En trimestres solo se repite la primera (t = 3,7). El crédito no muestra ninguna relación. Agrupando los errores
por zona y semestre a la vez, t = 2,4 y −2,8 (en trimestres, calidad alta 3,6).

## `13_arboles.py`
Random Forest y gradient boosting, por si la relación no es lineal. Todo lo demás es igual que en `11` (está en
`comun_modelos.py`): mismas filas, 56 variables, efecto fijo, dummy de 2020, años de prueba y medidas. No usa 2022.
1. **Tres versiones de cada modelo:** con datos inmobiliarios, solo con crimen pasado y con los datos inmobiliarios
   **mezclados al azar** (placebo). El placebo sirve porque un árbol con muchas variables es más "cauto", y eso solo ya puede
   bajar el error.
2. **Configuración:** la de menor error promedio en las cuatro pruebas (tamaño de las hojas en Random Forest; profundidad y
   cantidad de árboles en gradient boosting). El modelo final promedia 3 corridas.
3. **Gradient boosting clásico, con valores exactos.** La versión rápida (`HistGradientBoosting`) agrupa cada variable en 255
   tramos y pone todas las celdas con muchísimos delitos en el mismo: acá da un error de 5,2.

**Resultado:** gradient boosting 4,94 (con y sin datos inmobiliarios); Random Forest 4,96 con y **4,93 sin**, el menor de
todos. Con los datos mezclados da casi lo mismo. Entre corridas el error cambia hasta 0,05: los modelos están empatados.

## `14_construccion.py`
¿La **construcción nueva** ayuda a predecir el crimen, una vez que conocemos el crimen pasado? Idea: más edificios → más
gente y más comercios → más blancos para robos. Todo igual que en `11` y `13` (`comun_modelos.py`): mismas filas,
efecto fijo de celda, dummy de 2020, pruebas 2016/2019/2020/2021, mismas medidas y parámetros. No usa 2022.
1. **Construcción por celda y año:** ubica cada inmueble del IPTU 2011–2022 en su celda (edificio → lote → manzana,
   como las ventas en `04`; 99,7–99,9% ubicados) y suma unidades, m² construidos y unidades en edificios.
2. **Tres variables (solo cambios, en log(1 + x)):** unidades nuevas, m² nuevos y unidades nuevas en edificios. Para el
   año A: catastro de A menos catastro de A−1 (lo construido el año anterior; ya se conoce al empezar A). Solo aumentos:
   las bajas son casi siempre cambios del registro (2021). No se usa el tipo de uso: las categorías cambian de nombre en 2016.
3. **Modelos:** Lasso, Random Forest y gradient boosting; cada uno solo con crimen pasado, con crimen pasado + construcción
   y con la construcción mezclada al azar (placebo).

**Resultado (error promedio):** Lasso 4,9634 sin y 4,9635 con construcción; Random Forest 4,93 sin y 4,98 con; gradient
boosting 4,94 sin y 4,95 con. El placebo da igual o mejor. **La construcción nueva no mejora la predicción.** Las versiones
"solo crimen pasado" reproducen exactamente los números de `11` y `13`.

## `15_errores_espaciales.py`
Pedido de Ignacio (2026-12-10): el error promedio puede esconder mucha diferencia entre zonas de la ciudad. ¿**Dónde**
mejora y dónde empeora la predicción al sumar el ITBI?
1. **Predicciones:** el Random Forest de `13` (hojas de 20, promedio de 3 corridas), en las pruebas 2016/2019/2020/2021,
   solo con crimen pasado, con las 56 variables y con el ITBI mezclado al azar (placebo). Se guardan en
   `predicciones_rf_semestre.parquet`; si el archivo existe, no se vuelven a correr los modelos.
2. **Error de cada celda:** raíz del error cuadrático medio en sus 8 semestres de prueba. Cambio = error con ITBI − error
   sin ITBI (negativo = mejora). El placebo es la vara: muestra cuánto "mejora" o "empeora" aparece solo por azar.
3. **Figuras:** tres mapas (error sin ITBI, cambio con ITBI, cambio con placebo), la distribución del cambio entre celdas
   y el aporte al cambio del error según cuánto crimen y cuántas ventas tenía la celda en 2011–2015 (antes de las pruebas).
4. **Imprime** qué parte de las celdas mejora o empeora, si las mejoras se repiten entre años de prueba y si coinciden
   con las del placebo.
5. **Dos versiones:** semestral (por defecto) y trimestral: `NIVEL_TP=trimestre python codes/15_errores_espaciales.py`
   (en Git Bash o en la Mac). Los archivos terminan en `_semestre` o `_trimestre`. Los grupos se arman con delitos y
   ventas **por año**, así son las mismas celdas en las dos versiones.

## `16_robo_y_hurto.py`
Pregunta de Ignacio y de Juan (2026-12-11): ¿cambia el resultado si se predicen los **robos** (con violencia o amenaza) y
los **hurtos** (sin violencia) por separado? Juntos son el 98,6% de los delitos.
1. **Cuenta robos y hurtos** por celda y semestre con las mismas reglas que `05` (sin coordenadas por defecto, solo
   delitos, 2013 y 2017 vacíos). No cambia el panel: las columnas se arman dentro del script. No usa 2022.
2. **Modelos lineales** (`python codes/16_robo_y_hurto.py lineales`): sin modelo, OLS solo con crimen pasado, OLS con las
   56, Ridge con las 56 y Ridge solo con crimen pasado. Todo como en `11` (`comun_modelos.py`); el crimen pasado es el
   del mismo tipo. También corre el total, que reproduce exactamente los números de `11`.
3. **Random Forest** (`python codes/16_robo_y_hurto.py arboles`): como en `13` (hojas de 20, 3 corridas), con y sin ITBI.

**Resultado:** igual que con el total, el ITBI no baja el error. Lineales (Ridge): robos, sin modelo 1,990 · solo crimen
pasado 1,958 · con ITBI 1,960; hurtos, 4,039 · 3,968 · 3,976. Random Forest: robos 1,956 · 1,951 (0,3%, menos que lo que
cambia entre corridas, y casi todo en 2020); hurtos 3,920 · 3,948. Ojo: por separado son menos estables que el total (la SSP
pasa delitos de una etiqueta a otra; 2018 tiene pocos robos).

## `17_logit.py`
El modelo económico que propuso Ignacio (mail del 2026-12-10): quien delinque elige la celda con mayor beneficio neto
esperado, V_j = a_j + rho · crimen pasado + beta · ITBI. Con errores de valor extremo tipo I, la probabilidad de cada celda
es un logit, p_j = exp(V_j) / suma exp(V_k), y los delitos esperados son M · p_j (M = total de la ciudad).
1. **Estimación:** el logit da los mismos coeficientes que un Poisson con efecto fijo de celda y de semestre (Guimarães,
   Figueiredo y Woodward, 2003). Se estima "condicional" (cómo se reparten los delitos de cada celda entre sus semestres),
   con el método de Newton; los a_j se calculan al final. Las celdas sin delitos en el entrenamiento quedan con p = 0.
2. **Variables:** el crimen pasado en log(1 + delitos) (en niveles, dentro de la exponencial, explota) y las 54 del ITBI
   preparadas como en `comun_modelos.py`, **recortadas a ±5 desvíos**: hay celdas con saltos de hasta 2.800 desvíos que,
   dentro de la exponencial, multiplican la predicción por mil. El umbral se fijó antes de mirar el error de prueba.
3. **Predicción:** M = promedio de los últimos dos semestres de la ciudad, el mismo total que la predicción sin modelo.
   Así el logit solo gana o pierde por cómo reparte los delitos entre celdas.
4. **Tres versiones** (solo crimen pasado, con ITBI, placebo), mismas pruebas y medidas que `11` y `13`. Al final
   redibuja `con_y_sin_itbi_semestre` con una fila más.

**Resultado:** solo crimen pasado 4,904 (el mejor de todos los modelos; sin modelo 5,005), con ITBI 4,905, placebo 4,914.
Recortando a ±3 o ±10 desvíos: con ITBI 4,907 y 4,916. El ITBI tampoco ayuda acá.

