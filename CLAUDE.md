# Memoria del proyecto — TP final Machine Learning (UNLP)

> Este archivo es la memoria del proyecto: guarda decisiones, justificaciones y pendientes.
> Se actualiza a medida que avanzamos. Autores: Juan de Mendonça y Azul Menduiña.

## Pregunta
¿Los precios y la actividad inmobiliaria de hoy (ITBI) mejoran la predicción del crimen futuro
en São Paulo, una vez que ya sabemos dónde hubo crimen en el pasado? Ver `context/proposal.docx`
(revisión de literatura incluida) y `context/idea_y_bases.pdf`. Presentación actual (Beamer):
`Presentacion/nueva/presentacion.tex`. Papers en `lit/`.
Revisión de literatura de Azul: `context/Revisión de literatura precio de vivienda y crimen.pdf`.

## Consigna del profesor (repo `ignaciomsarmiento/ML_UNLP_Lectures`, `PS/ML_Project_UNLP.pdf`)
- Camino 1 (pregunta y datos propios): nota máxima 10. Reunión inicial 30% + presentación final 70%.
- Final (70 puntos): método de ML, validación y comparación 25 · respuesta e implicancias 20 · originalidad 15 ·
  claridad, defensa y reproducibilidad 10.
- Pide: base creíble; mismas filas, variables, particiones y métricas para todos los modelos; cambios de
  variables como experimento aparte (con y sin ITBI); métrica ligada a la decisión; estabilidad, umbrales y
  subgrupos; terminar con una recomendación para alguien que decide. La complejidad sola no es un aporte.
- Entrega por mail: diapositivas, código y README corto (con dependencias y script principal). Presentación en la
  última clase (¿viernes 2026-12-11? a confirmar). Todos tienen que poder defender el análisis.

## Bases
| Base | Rol | Unidad | Período | Estado |
|---|---|---|---|---|
| SPSafe (USP / SSP-SP) | Variable a predecir (todos los delitos) | Boletín de ocorrência, lat/long | 2003–2022 (usamos 2006–2022) | Crudos en `data/raw/SPSafe/csv` — script `codes/01_crimen_spsafe.py` |
| ITBI | Señal del mercado | Transacción, por SQL | 2006–2022 | Limpio y ubicado — `codes/04_itbi.py` |
| IPTU (GeoSampa) | Stock completo, corrige selección de lo vendido | SQL, anual | 2011–2022 | Limpio — `codes/03_iptu.py` |
| OpenStreetMap histórico (ohsome) | Comercios, bares, escuelas, transporte, iluminación | Panel anual | — | **Descartado** (ver `data/raw/README.md`) |
| Censo 2010/2022 | Control secundario | Área de ponderação | 2010, 2022 | Pendiente |

## Decisión: unidad espacial = grilla regular de ~200 × 200 m
- **Qué:** dividimos el municipio de São Paulo en celdas cuadradas regulares de 200 × 200 m
  (≈ 1/8 × 1/8 de milla), en proyección SIRGAS 2000 / UTM 23S (EPSG:31983, en metros).
  Script: `codes/00_grilla.py`. Toda base se asigna a la celda que contiene cada punto.
- **Justificación (para la propuesta):** siguiendo a McMillen, Sarmiento-Barbieri y Singh (2019, JUE),
  usamos celdas de aproximadamente 1/8 × 1/8 de milla. Es una escala de pocas manzanas que captura
  la naturaleza altamente localizada del crimen y, al ser unidades de igual tamaño, evita depender de
  límites administrativos arbitrarios (reemplaza la idea anterior de área de ponderação / H3 / quadra).

## Nivel temporal: trimestre
- En uso desde 2026-12-05 (comparación de niveles en `data/A_DISCUTIR.md`, punto 3); semestre como robustez.
  Los datos limpios guardan la fecha por día y hora, así que se puede cambiar (`NIVEL` en `05_panel.py`).
- Cita útil de McMillen, Sarmiento-Barbieri y Singh (2019): *"Given the small size of the geographic
  areas, we aggregate the number of incidents to months to avoid an excess of zero counts."*
  → Con celdas de 200 m hay muchos ceros; agregar más los reduce, pero deja menos períodos para validar.
- Abierto: qué hacer con la pandemia 2020–2021 (la propuesta dice: variable indicadora + robustez).

## Convenciones de trabajo
- Scripts en **Python**, en `codes/`, numerados en el orden en que se corren.
- Los scripts se tienen que entender sin saber Python: **cada paso lleva comentarios cortos y sencillos en español**.
- Datos procesados en `data/processed/` (formato parquet). Datos crudos en `data/raw/`.
- **Rutas: solo en `codes/comun.py`**, relativas a la raíz del repo (`CARPETA_SPSAFE`, `CARPETA_ITBI`,
  `CARPETA_GEOSAMPA`…). Nunca escribir rutas de una compu en particular (`C:\Users\...`, `/Users/...`):
  el mismo código corre en la compu de Azul (Windows) y en la de Juan (Mac).
- **Git:** el repo es público. Los crudos grandes (SPSafe, ITBI, GeoSampa) y las bases procesadas
  grandes (> 30 MB) están en `.gitignore`; se bajan o se regeneran (ver `data/raw/README.md`).
  GitHub rechaza archivos de más de 100 MB.
- Azul: Python 3.11 en Windows; pip necesita `--use-feature=truststore` por un problema de certificados SSL.
- Juan: Python 3.13 en Mac (macOS 12, Intel). Instalar con `pip install --only-binary=:all:` (pyproj
  queda en 3.7: la 3.8 no trae versión compilada para macOS 12).
- **`codes/README.md`**: describe qué hace cada script. Actualizarlo SIEMPRE que se cree o cambie un
  script (tabla resumen + sección del script + fecha de última actualización).
- **`data/raw/README.md`** (fuentes, dónde están los crudos, bases descartadas y por qué, ej. OSM) y
  **`data/processed/README.md`** (cada base procesada): actualizarlos al agregar o cambiar una base.
- **Base final en `data/processed/final/`** (`panel_trimestre.parquet`) con su
  **`DICCIONARIO.md`**: actualizar el diccionario cada vez que se agrega o cambia una variable.
- **`data/A_DISCUTIR.md`**: cada problema nuevo encontrado en los datos y cada decisión pendiente va
  ahí, con contexto (qué pasa, por qué importa, opciones). Sirve para discutir con el coautor.
  **Mantenerlo BREVE**: viñetas cortas (problema · por qué importa · opciones · propuesta), tablas,
  nada de párrafos largos. Azul lo pidió explícitamente para poder leerlo rápido.
  Cuando algo se decide, pasarlo a la sección "Decidido" con fecha y motivo.

## Notas sobre SPSafe (aprendidas al procesar, 2026-12-04)
- Detalle completo en la sección "Diagnóstico" del README.
- Una fila por persona/objeto → se pasa a un delito = ANO_BO + NUM_BO + DELEGACIA_ELABORACAO + NATUREZA.
- **2006–2010 sin coordenadas** (100%) → período 2011–2022 (decidido; no se geocodifica).
- **2013 y 2017 incompletos** (casi sin robos) → quedan como faltantes (decidido).
- La cobertura de tipos cambia por año (homicidios desde 2011 y salto en 2017, latrocinio desde 2018).
- Base dominada por robos/hurtos; lesiones, drogas y sexuales son residuales y no sirven como objetivo.
- CIDADE casi siempre vacía: SP se filtra con las coordenadas + el límite IBGE.
- Muchos ceros con celdas de 200 m (~1 delito por celda-mes en celdas con delitos, 2019) → refuerza la
  cita de McMillen et al. sobre agregar en el tiempo.

## DÓNDE QUEDAMOS (2026-12-08) — retomar desde acá
- **Base final:** `data/processed/final/panel_trimestre.parquet` (celda 200 m × trimestre 2011–2022,
  1.874.496 filas, 36 columnas) + `DICCIONARIO.md`. La genera `05_panel.py` (nivel = parámetro `NIVEL`).
  Para entrenar/evaluar: `fila_utilizable == True` (28 trimestres). El panel tiene **todas** las celdas; las
  vacías se sacan solo en los scatters (Juan, 2026-12-08).
- **Scripts:** `00` grilla · `01` crimen · `02` lotes/manzanas · `03` IPTU 2011–2022 (zips bajados a
  mano) · `04` ITBI ubicado (~70% edificio, ~25% lote) · `05` panel · `06`–`07` GeoSampa (solo lo que
  cambia en el tiempo) · `08` mapa de calor y descriptivas · `09` scatter con efecto fijo y con FWL ·
  `10` scatter por tipo de transacción y de inmueble. Documentación: `codes/README.md`,
  `data/raw/README.md`, `data/processed/README.md`.
- **Pregunta afinada (Juan, 2026-12-08):** ¿las *variaciones* en las ventas de propiedades formales ayudan a
  predecir las *variaciones* en las denuncias?
- **Decidido (Azul, 2026-12-05):** trimestre; todo a 200 m (ampliar radio del precio al final); modelos con
  **efectos fijos de celda** → solo variables auxiliares que cambian en el tiempo; no usar OSM (cambios
  contaminados por esfuerzo de mapeo; motivo en `data/raw/README.md`).
- **Decidido (Juan, 2026-12-08):**
  - Efecto fijo **clásico**: desvíos respecto del promedio de la celda. Para predecir, ese promedio se
    calcula solo con los años de entrenamiento.
  - Predictora de ventas: las del **trimestre anterior** (`ventas_lag1`), en desvíos. Control:
    `volumen_ventas_lag1` (precio × cantidad).
  - **Modelo lineal: mejor conjunto** (OLS, todas las combinaciones de las candidatas).
  - **Candidatas:** crimen del último trimestre; transacciones del trimestre anterior cruzadas {compraventa,
    remate o ejecución, otras} × {vivienda, comercio, otro}, con sus 6 totales; precio por m² de las viviendas.
    La obra nueva va en "otro".
  - **Afuera:** estacionalidad, crimen de las vecinas y variables de entorno (con efectos fijos casi no
    varían; siguen en el panel, pero los modelos no las usan).
  - **Lasso y Ridge: ANOTADO, NO HACER hasta que Juan lo pida.** Primero restar las medias de cada celda y
    después estimar sobre los desvíos, así no se penalizan los efectos fijos.
- **Propuesto, FALTA QUE JUAN Y AZUL LO CONFIRMEN** (motivos en `data/A_DISCUTIR.md`, punto 10):
  - **Predicción de referencia, sin modelo:** el promedio de los últimos 4 trimestres de la celda
    (`crimen_total_ult12m / 4`). Un modelo sirve solo si se equivoca menos que eso.
  - **Validación en el tiempo:** entrenar con el pasado y probar en 2016, 2019, 2020 y 2021. 2022 guardado
    para una sola prueba final.
  - **Sumar el crimen de los últimos 12 meses** a las candidatas (con esa son 18).
  - **Precio:** mediana por m² de los últimos 12 meses, relativa a la de la ciudad.
  - **Estandarizar:** después de restar el promedio de la celda, dividir por el desvío estándar de los años
    de entrenamiento. Igual para todos los modelos (en OLS no cambia nada; en Lasso y Ridge es obligatorio).
- **Resultado hasta ahora:** sacando el efecto fijo, las ventas del trimestre anterior **no predicen** los
  delitos (pendiente 0,003; error estándar 0,004). Igual controlando por volumen, por tipo de transacción y
  por tipo de inmueble. Única pista: relación negativa chica en bloques de 1 km y en logaritmos.
- **Hallazgos en los datos:** ventas "en lote madre" desde 2019 (obra nueva con SQL del terreno; marcadas, sin
  precio); coordenadas por defecto en el crimen 2011–2014 (delitos de comisarías del interior; se
  excluyen en `05`); posible cambio de geocodificación del crimen en 2015 (pendiente 8).
- **Presentación** (`Presentacion/nueva/`, 12 páginas): framework, motivación (mapa), descriptivas, scatter por
  tipo de transacción y por tipo de inmueble, pasos para elegir el modelo, candidatas, validación, referencias.
  El mapa y las descriptivas usan todas las celdas.
- **RAM justa** en la compu de Azul (a veces ~2,6 GB libres): leer por pedazos, no unir polígonos grandes
  (`union_all`).
- **A completar a mano:** verificar fechas de estaciones con `verificado = no`.
- **Próximo paso:** confirmar lo propuesto y armar `11_modelos.py` (candidatas, predicción de referencia y mejor
  conjunto). Todavía no hay ningún modelo en el repo.
- **Después, si hay tiempo:** medir el cambio de geocodificación de 2015; variables del IPTU que cambian en el
  tiempo (stock, usos, tasa de rotación = ventas / stock); celdas vecinas como robustez.

## Decisiones tomadas sobre crimen (2026-12-04) — aplicar en el armado del panel
- **Período 2011–2022.** No se geocodifica 2006–2010.
- **2013 y 2017 = missing** (no se eliminan filas: conteos y rezagos de crimen quedan vacíos, no en
  cero; el ITBI de esos años sí se usa). Detalle en la nota de implementación de `data/A_DISCUTIR.md`.
- **Variable a predecir: TODOS los delitos (`crimen_total`), sin separar por tipo** (Juan, 2026-12-07;
  reemplaza la decisión anterior de usar solo categorías estables). Las etiquetas de los tipos cambian
  entre años (en 2016 cae el robo de vehículo y suben en igual medida otros robos y hurtos), pero el
  total es estable. No volver a separar por tipo de delito.
- `crimen_sp_geo.parquet` sigue teniendo todo; las reglas se aplican en el script del panel.

## Decisiones pendientes
Están todas, con contexto y opciones, en `data/A_DISCUTIR.md` (2018 bajo, fecha del
hecho vs registro, pandemia, precio por celda, obra nueva, geocodificación 2015).

## Unificación del repo (2026-12-07)
- La carpeta `tp final` de Azul pasó a ser la raíz del repo ML-Precios (GitHub, público). Su estructura
  (`codes/`, `context/`, `data/raw|interim|processed`) es la del proyecto; se suman `Presentacion/` y `lit/`.
- Los crudos que Azul tenía en `Downloads` van dentro de `data/raw/`: `crimen\csv` → `SPSafe/csv`,
  `precios` → `ITBI`, `geosampa` → `GeoSampa` (con `IPTU/` y `capas/` adentro).
- Probado en la Mac de Juan: `00_grilla.py` y `05_panel.py` reproducen exactamente la grilla y el panel de Azul.
