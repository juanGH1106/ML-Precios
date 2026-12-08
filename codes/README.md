# Scripts del proyecto

Los scripts están numerados en el orden en que se corren. Todos se corren desde la raíz del repo,
por ejemplo: `python codes/00_grilla.py`.

> Este archivo se actualiza cada vez que se agrega o se cambia un script.
> Última actualización: 2026-12-08 (`ventas_lag1` y `volumen_ventas` en `05_panel.py`; `09_scatter_efectos_fijos.py`; `10_scatter_por_tipo.py`, con cruces de transacción e inmueble y el cuadro de candidatas; `08_mapas_calor.py` también imprime las estadísticas descriptivas).

## Resumen

| Script | Qué hace | Necesita antes | Produce (en `data/processed/`) | Tiempo |
|---|---|---|---|---|
| `comun.py` | Definiciones compartidas (no se corre solo) | — | — | — |
| `00_grilla.py` | Arma la grilla de 200 × 200 m sobre el municipio | límite IBGE en `data/raw/limites/` | `grilla_200m.gpkg` | ~1 min |
| `01_crimen_spsafe.py` | Limpia la base de crimen SPSafe y ubica cada delito en la grilla | `00_grilla.py` y los CSV de SPSafe | `crimen_sp_geo.parquet`, `crimen_sin_coordenadas.parquet`, `crimen_cobertura_por_anio.csv`, `crimen_tipos.csv` | ~10 min |
| `02_descargar_geosampa.py` | Descarga de GeoSampa (fuente oficial) los lotes fiscales y las manzanas fiscales | conexión a internet | En `data/raw/GeoSampa/`: `lotes_fiscais.gpkg`, `quadras_fiscais.gpkg` | ~20–40 min |
| `03_iptu.py` | Limpia el catastro del IPTU 2011–2022 (una fila por inmueble, con su nº de condominio) | ZIPs del IPTU bajados a mano de GeoSampa | `iptu/iptu_AAAA.parquet` (uno por año), `iptu/iptu_resumen.csv` | ~20 min |
| `04_itbi.py` | Limpia las ventas del ITBI 2006–2022 y ubica cada venta en la grilla (edificio → lote → manzana) | `00`, `02`, `03` y los Excel del ITBI | `itbi_ventas.parquet`, `itbi_cobertura_por_anio.csv`, `itbi_ventas_por_celda.csv` | ~10 min (la 1ª vez) |
| `05_panel.py` | Arma la base final: panel celda × período (trimestre por defecto) con crimen, variables del pasado (crimen, ventas, precio) y variables de GeoSampa | `00`, `01`, `04` (y `07` si existe) | `final/panel_<nivel>.parquet` | ~3 min |
| `06_descargar_geosampa_capas.py` | Descarga de GeoSampa las capas auxiliares que cambian en el tiempo (estaciones, corredores, shoppings, parques, favelas, ZEIS, ejes) | conexión a internet | En `data/raw/GeoSampa/capas/`: un `.gpkg` por capa | ~2 min |
| `07_variables_geosampa.py` | Convierte esas capas en variables por celda × año (medidas al 1 de enero) | `00`, `06` y `data/raw/inauguraciones_estaciones.csv` | `variables_geosampa.parquet` | ~3 min |
| `08_mapas_calor.py` | Mapa de calor de delitos y compraventas (promedio anual 2011–2022 por celda, escala logarítmica) y estadísticas descriptivas para la presentación | `00`, `05` | En `Presentacion/nueva/figuras/`: `mapa_calor_delitos_ventas.pdf` y `.png` | ~20 s |
| `09_scatter_efectos_fijos.py` | Dos scatters de delitos contra ventas del trimestre anterior: sacando el efecto fijo de cada celda, y además controlando por el volumen de transacciones (FWL) | `05` | En `Presentacion/nueva/figuras/`: `scatter_efectos_fijos` y `scatter_fwl_volumen` (`.pdf` y `.png`) | ~20 s |
| `10_scatter_por_tipo.py` | El mismo scatter, con un color por tipo de transacción (compraventa, remate, ejecución…) y por tipo de inmueble (vivienda, cochera, terreno…); viviendas por transacción y remates por inmueble | `04`, `05` | En `Presentacion/nueva/figuras/`: `scatter_tipo_transaccion`, `scatter_tipo_inmueble`, `scatter_vivienda_por_transaccion` y `scatter_remate_por_inmueble` (`.pdf` y `.png`) | ~30 s |

---

## `comun.py`
Tiene lo que comparten todos los scripts, para que no haya diferencias entre bases:
- **Rutas** de las carpetas (`data/raw`, `data/interim`, `data/processed`), del límite del municipio y
  de los crudos grandes (`CARPETA_SPSAFE`, `CARPETA_ITBI`, `CARPETA_GEOSAMPA`, `CARPETA_IPTU_ZIPS`,
  `CARPETA_CAPAS`). Son relativas a la raíz del repo: el código corre igual en cualquier compu.
  **Ninguna ruta se escribe en los scripts**: si un archivo cambia de lugar, se cambia acá.
- **Parámetros de la grilla:** tamaño de celda (`TAMANIO_CELDA = 200` metros) y proyección en metros
  (`CRS_METROS = 31983`, SIRGAS 2000 / UTM 23S).
- **`coordenadas_a_celda(x, y)`**: dice en qué columna y fila de la grilla cae un punto en metros.
- **`id_celda(col, fila)`**: arma el identificador de la celda (ej. `c1645_f36945`).
- **`sacar_efecto_fijo`** y **`relacion`**: restan el promedio de cada celda y calculan la pendiente, su error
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
Arma la base final: **una fila por celda × período**. El nivel temporal es un parámetro (`NIVEL`, al
principio del script: `mes`, `trimestre`, `semestre` o `anio`); por defecto **trimestre**.
Con trimestre: 39.052 celdas × 48 trimestres = 1.874.496 filas.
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
   - Ventas: `ventas_lag1` (período anterior; **predictora principal**), `volumen_ventas_lag1` (control), `ventas_ult12m`, `ventas_reventa_ult12m`, `ventas_obra_nueva_ult12m`,
     `ventas_cambio_ult12m` (últimos 12 meses menos los 12 anteriores).
   - Precio: `log_precio_m2_mediana_ult12m` = mediana del log del precio por m² de las **reventas**
     de los últimos 12 meses (se descarta el 1% más bajo y más alto de cada año);
     `n_precios_ult12m` = cuántas ventas entran en esa mediana.
   La ventana se cambia con `VENTANA_MESES`.
5. **Variables de GeoSampa** (si existe `variables_geosampa.parquet`): se pegan por celda y año.
6. **Indicadoras:** `pandemia` (2020–2021) y `fila_utilizable` (hay crimen actual y crimen pasado
   completo → sirve para entrenar y evaluar).

**Resultado con trimestre:** 1.093.456 filas utilizables (28 trimestres). 2014 y 2018 no son
utilizables con la ventana de 12 meses porque tocan 2013 y 2017. Hay precio en ~30–35% de las celdas.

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
1. Usa las 18.782 celdas que alguna vez tuvieron delitos y ventas, en los 28 trimestres utilizables.
2. **Saca el efecto fijo:** a los delitos del trimestre y a las ventas del trimestre anterior les
   resta el promedio de la propia celda.
3. Dibuja una muestra de 20.000 puntos, los promedios de 20 grupos de igual tamaño y la recta (los
   promedios y la recta usan todas las observaciones).
4. **Segundo gráfico (FWL):** a los delitos de hoy y a las ventas de ayer les saca también lo que explica
   el volumen del trimestre anterior (`volumen_ventas_lag1`) y grafica los residuos. La pendiente es igual
   al coeficiente de las ventas en la regresión completa (el script lo comprueba).
5. Imprime la pendiente y pruebas: con efecto de trimestre, sin extremos, en logaritmos y en bloques de 1 km.

**Resultado:** la correlación es 0,07 sin sacar el efecto fijo y **0,00** al sacarlo. En bloques de 1 km y
en logaritmos aparece una relación negativa chica (pendiente −0,05; −0,03 con efecto de trimestre).
Controlando por el volumen, la pendiente también es cero (−0,0007, error estándar 0,0047).

## `10_scatter_por_tipo.py`
Igual que `09` (mismas celdas y trimestres, efecto fijo de celda, transacciones del trimestre anterior),
pero con un panel y un color por tipo. El último panel compara las pendientes (IC 95%).
1. **Tipo de transacción** (por el texto de `naturaleza`): compraventa · remate (*arrematação*) · ejecución por
   deuda (*resolução da alienação fiduciária por inadimplemento* y *adjudicação* en procesos de cobro) ·
   dación en pago o permuta · otras.
2. **Tipo de inmueble** (solo compraventas, por `desc_uso_iptu`): vivienda · obra nueva (ventas en lote madre:
   van aparte porque el IPTU todavía las llama "terreno") · cochera · terreno · comercial y otros.
3. Cada panel dibuja una muestra: hasta 3.000 trimestres con transacciones de ese tipo y 3.000 sin.
   Las rectas usan todos los datos.
4. **Cruces, en un solo plot con colores:** viviendas por transacción (compraventa, remate, otro) y remates por
   inmueble (vivienda, comercio, terreno, otro). Puntos: hasta 1.500 trimestres con transacciones por color,
   con un poco de ruido horizontal (solo en el dibujo) para que no se apilen.
   "Otro" en remates: cocheras, industrias, depósitos, etc.
5. Imprime el cuadro de la diapositiva "Paso 2: 18 variables candidatas", con las categorías que van a usar
   los modelos (remates y ejecuciones juntos; obra nueva en "otro").

**Resultado:** ningún tipo predice los delitos de forma robusta. El remate da −0,18 (error estándar 0,09), pero
se va a cero (−0,005) al sacar los trimestres con delitos extremos.
En los cruces, las viviendas no predicen con ningún tipo de transacción. Los remates de comercios dan −0,72
(error 0,30), pero 5 celdas explican el 64% del resultado y los remates del trimestre *siguiente* dan casi lo
mismo (−0,67): no anticipan los delitos.
