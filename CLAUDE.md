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

## Nivel temporal: semestre (Juan, 2026-12-08; antes era trimestre)
- El nivel es un solo parámetro: `NIVEL` en `codes/comun.py`. El trimestre queda como robustez
  (`panel_trimestre.parquet`). Los datos limpios guardan la fecha por día y hora.
- Cita útil de McMillen, Sarmiento-Barbieri y Singh (2019): *"Given the small size of the geographic
  areas, we aggregate the number of incidents to months to avoid an excess of zero counts."*
  → Con celdas de 200 m hay muchos ceros; agregar más los reduce (66% por trimestre, 57% por semestre), pero deja
  menos períodos para validar.
- **Pandemia:** dummy de 2020 (`ANIO_DUMMY` en `comun.py`) en los scatters y en los modelos (Juan, 2026-12-08).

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
- **Base final en `data/processed/final/`** (`panel_semestre.parquet`) con su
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

## DÓNDE QUEDAMOS (2026-12-09) — retomar desde acá
- **Base final:** `data/processed/final/panel_semestre.parquet` (celda 200 m × semestre 2011–2022, 937.248 filas, 86
  columnas) + `DICCIONARIO.md`. La genera `05_panel.py`. **Para modelos y scatters: `fila_modelo == True`** (17
  semestres: pide crimen del semestre y del anterior). El panel tiene **todas** las celdas; las vacías se sacan solo
  en los scatters (Juan, 2026-12-08).
- **Scripts:** `00` grilla · `01` crimen · `02` lotes/manzanas · `03` IPTU 2011–2022 (zips bajados a
  mano) · `04` ITBI ubicado (~70% edificio, ~25% lote) · `05` panel · `06`–`07` GeoSampa (solo lo que
  cambia en el tiempo) · `08` mapa de calor y descriptivas · `09` scatter con efecto fijo y con FWL ·
  `10` scatter por tipo de transacción y de inmueble · `11` modelos (mejor conjunto, Lasso y
  Ridge) · `12` data mining del ITBI · `13` Random Forest y gradient boosting (`comun_modelos.py`: lo que
  comparten los modelos) · `14` construcción nueva del IPTU (Lasso, RF y GB con y sin construcción) · `15` error por celda del RF con y sin ITBI (mapas) · `16` robos y hurtos por separado · `17` logit de elección de celda (el modelo de Ignacio). Documentación: `codes/README.md`, `data/raw/README.md`, `data/processed/README.md`.
- **Pregunta afinada (Juan, 2026-12-08):** ¿las *variaciones* en las ventas de propiedades formales ayudan a
  predecir las *variaciones* en las denuncias?
- **Decidido (Azul, 2026-12-05):** todo a 200 m (ampliar radio del precio al final); modelos con
  **efectos fijos de celda** → solo variables auxiliares que cambian en el tiempo; no usar OSM (cambios
  contaminados por esfuerzo de mapeo; motivo en `data/raw/README.md`).
- **Decidido (Juan, 2026-12-08):**
  - **Semestres** y **dummy de 2020** en todo. La dummy siempre está en el modelo (no compite en mejor conjunto).
  - Efecto fijo **clásico**: desvíos respecto del promedio de la celda. Para predecir, ese promedio se
    calcula solo con los años de entrenamiento.
  - **Modelo lineal: mejor conjunto** (OLS). Con 56 candidatas no se pueden probar todas las combinaciones: antes se
    filtran las 16 variables del ITBI más relacionadas con el crimen en el entrenamiento (criterio de Claude).
  - **56 candidatas:** crimen del último semestre y del anteúltimo; 38 variables nuevas del ITBI (crédito, precio, tipo
    de transacción, de inmueble y de vivienda, operación: `DICCIONARIO_ITBI` en `comun.py`); transacciones del semestre anterior cruzadas
    {compraventa, remate o ejecución, otras} × {vivienda, comercio, otro}, con sus 6 totales; precio por m² de las
    viviendas (mediana de 12 meses, relativa a la ciudad). La obra nueva y los terrenos van en "otro".
  - **No perder filas:** en 2011, 2014 y 2018 falta el anteúltimo semestre y se repite el último (criterio de Claude
    para cumplir con el pedido de Juan; con eso son 17 semestres en vez de 14).
  - **Predicción de referencia, sin modelo:** el promedio de los últimos dos semestres (`crimen_total_ult12m / 2`).
  - **Validación en el tiempo:** entrenar con el pasado y probar en 2016, 2019, 2020 y 2021. **2022 guardado**
    para una sola prueba final: ni los modelos ni los scatters lo cargan.
  - **Estandarizar:** después de restar el promedio de la celda, dividir por el desvío estándar de los años
    de entrenamiento. Igual para todos los modelos (en OLS no cambia nada; en Lasso y Ridge es obligatorio).
  - **Afuera:** estacionalidad, crimen de las vecinas y variables de entorno (con efectos fijos casi no
    varían; siguen en el panel, pero los modelos no las usan).
  - **Lasso y Ridge** (hechos 2026-12-08): primero se restan las medias de cada celda y después se estima sobre los
    desvíos, así no se penalizan los efectos fijos. La penalización se elige por el error promedio en las cuatro pruebas.
- **Resultados (semestres, sin 2022):**
  - **Data mining (`12`):** de 54 variables del ITBI, 2 pasan todas las pruebas. **Viviendas de calidad alta:** +0,028
    delitos por venta (t = 3,4; en trimestres, 3,7). **Terrenos:** −0,082 (t = −3,9), pero en trimestres no se repite.
    El crédito, nada. Con errores por zona y semestre a la vez, t = 2,4 y −2,8 (en trimestres, calidad alta 3,6).
  - **Mejor conjunto** elige solo las dos variables de crimen, en las cuatro pruebas. **El ITBI no entra** (tampoco
    en trimestres). **Significativa no es útil:** sumar las 2 no baja el error (4,963) y sumar las 54 lo sube (4,976).
  - **Lasso y Ridge llegan a lo mismo:** Lasso 4,97; Ridge 4,95, y 4,94 sin datos inmobiliarios.
  - **Árboles (`13`):** gradient boosting 4,94 con y sin ITBI; Random Forest 4,96 con ITBI y **4,93 sin (el mejor de
    todos)**. Con el ITBI mezclado al azar (placebo) dan casi igual: no aporta información. Entre corridas cambian hasta
    0,05. Ojo: no usar `HistGradientBoosting` (agrupa en 255 tramos y pierde las celdas extremas: 5,2).
  - **Para decidir dónde patrullar:** el 5% de celdas con más riesgo tiene 41,8% de los delitos sin modelo, y 41,5% a 41,6%
    con cualquier modelo.
  - **Contra no usar modelo (5,01) se gana por poco (hasta 1,5%) y casi todo por 2020.** Random Forest también gana en 2021. La dummy casi no cambia nada: solo actúa
    en la prueba de 2021 (3,814 con dummy, 3,810 sin).
  - **Scatters:** las ventas del semestre anterior no predicen los delitos (0,004; error 0,005). Por tipo, solo los
    **terrenos**: −0,12 (0,03). Es una pista: en trimestres no pasa el placebo, y no mejora la predicción.
- **Hallazgos en los datos:** ventas "en lote madre" desde 2019 (obra nueva con SQL del terreno; marcadas, sin
  precio); coordenadas por defecto en el crimen 2011–2014 (delitos de comisarías del interior; se
  excluyen en `05`); posible cambio de geocodificación del crimen en 2015 (pendiente 8).
- **Presentación** (`Presentacion/nueva/`, 20 páginas): framework (claims de Ellen y Curci-Masera corregidos tras el mail
  de Ignacio, 2026-12-11), modelo económico (logit de elección de celda sugerido por Ignacio), cómo armamos las bases
  (diagrama de fuentes → grilla → panel, y decisiones del panel), motivación (mapa), descriptivas, scatter por
  tipo de transacción y por tipo de inmueble, cómo elegimos el modelo (pasos, candidatas y validación en una sola
  filmina), las variables del ITBI una por una, tres de resultados, dos del error por celda de Azul (mapa y grupos, `15`; 2026-12-11), la tabla final, referencias.
  El mapa y las descriptivas usan todas las celdas.
- **RAM justa** en la compu de Azul (a veces ~2,6 GB libres): leer por pedazos, no unir polígonos grandes
  (`union_all`).
- **A completar a mano:** verificar fechas de estaciones con `verificado = no`.
- **Sesión 2026-12-09 (Azul):**
  - **Dónde se trabaja:** Azul trabaja en la carpeta del drive (`tp final`) y sube al repo solo lo que valga la pena.
    El drive se sincronizó con el repo ese día (los archivos viejos del drive quedaron en `_respaldo_drive_2026-12-05/`,
    que no va al repo). En la compu de Azul se instaló `scikit-learn`.
  - **Construcción nueva (`14_construccion.py`) → tampoco mejora.** El IPTU 2011–2022 se ubica en la grilla (edificio →
    lote → manzana, 99,7–99,9%) → `construccion_celda_anio.parquet`. Tres variables de **cambio** (log(1 + x)): unidades
    nuevas, m² nuevos y unidades nuevas en edificios; año A = catastro de A − A−1; solo aumentos (bajas = cambios del
    registro, sobre todo 2021). No se usa `tipo_uso`: las categorías cambian de nombre en 2016. Error promedio, sin / con
    construcción / placebo: Lasso 4,963 / 4,963 / 4,963; RF 4,929 / 4,982 / 4,983; GB 4,943 / 4,948 / 4,938. Las versiones
    "solo crimen pasado" reproducen exactamente `11` y `13`. Gráfico `con_y_sin_construccion_semestre` (como el de la
    slide 14, en naranja). Poca variación en el tiempo: 3,6% de la variación del stock es dentro de la celda; hay
    construcción nueva en el 5,9% de las filas. Detalle: punto 12 de `A_DISCUTIR.md`.
  - **`comun_modelos.py`:** `preparar(anio, candidatas=None)`; sin el argumento usa las 56 de siempre.
  - **Pruebas exploratorias (sin script; no están en el repo):**
    - Plazo largo (mercado 2011–16 → crimen 2018–19, una fila por celda, validación por bloques espaciales de 2 km): el
      ITBI reduce ~2% del error que queda; ITBI + IPTU ~4% (casi todo por la densidad, que el efecto fijo absorbe).
      Escala de 1 km: no cambia nada.
    - **¿Qué celdas estarán en el 10% que más aumenta su crimen?** (clasificación, gradient boosting). Con validación
      por zonas, el ITBI parece servir (AUC 0,700 → 0,727, pasa el placebo; lo que más aporta es el nivel de precio).
      **Con validación en el tiempo desaparece** (2016→2019: 0,714 → 0,711; 2018→2021: 0,705 → 0,698). Lección para la
      presentación: validar con otras zonas de la misma época engaña.
  - **Conclusión hasta hoy:** el resultado es negativo pero robusto (5 modelos, placebo, varios horizontes y escalas, y
    otra señal del mercado: la construcción). Azul le escribe a Ignacio (el profe) para charlar qué presentar el viernes.
- **Sesión 2026-12-10 (Azul): ¿dónde mejora o empeora con el ITBI? (pedido de Ignacio)** → `15_errores_espaciales.py`
  (Random Forest, error por celda, mapas con placebo). No hay zonas estables: el cambio por celda no se repite entre
  años de prueba (correlación ~0) y se parece al del placebo. Empeora en las ~630 celdas más violentas; en el resto mejora
  apenas, casi solo en 2020. En trimestres, igual (`NIVEL_TP=trimestre`; `comun.py` lee esa variable de entorno
  para correr un script en otro nivel sin tocar `NIVEL`). Detalle: punto 13 de `A_DISCUTIR.md`.
- **Sesión 2026-12-11 (Juan): respuesta de Ignacio (mail del 10/12).**
  - **Modelo económico:** propone un logit de elección de celda, V_j = α_j + ρ Y_jt + X_jt'β, p_j = exp(V_j)/Σ exp(V_k),
    delitos esperados = M × p_j (equivale a un Poisson con efecto fijo de celda y de semestre). Va en la filmina 4.
  - **Ceros:** no pide sacarlos; pide mirar la distribución espacial del error (lo hizo Azul en `15`). Las celdas sin
    delitos en todo el entrenamiento son ~42% de las filas de prueba pero tienen solo el 0,2% de los delitos.
  - **Claims:** Ellen et al. es hiperlocal (misma cuadra) y cuasiexperimental; no ve cómo se ata Curci y Masera al modelo
    predictivo. Corregidos en Framework.
  - **Chequeo sin script (predicciones de `15`):** con el total de la ciudad dado (solo distribución entre celdas), el ITBI
    tampoco ayuda (RF 4,62 sin, 4,67 con, 4,66 placebo; sin modelo 4,78). La mejora de 2020 con ITBI era de la ciudad
    entera. Juan decidió NO sumarlo a la tabla final.
  - **Autocorrelación (sin script):** los desvíos de la celda en crimen se parecen al semestre anterior (0,48) y a las
    vecinas (0,38); las ventas casi no (0,27 y 0,09); crimen de hoy con ventas de ayer: 0,002 (de las vecinas: −0,001).
    El crimen pasado funciona por la persistencia; el ITBI no tiene señal que el crimen pasado le "robe".
  - **Robos y hurtos por separado (`16`):** mismo resultado, también con Random Forest (punto 14 de `A_DISCUTIR.md`). No
    está en las filminas.
  - **Logit de Ignacio (`17`):** es el mejor modelo (4,904 solo con crimen pasado), pero el ITBI no ayuda (4,905; placebo
    4,914). Juan lo pidió como "probit"; el de Ignacio es un logit (errores de valor extremo). Está en la tabla final y
    en el gráfico de con y sin (que ahora arma `grafico_con_y_sin` de `comun_modelos.py`). Punto 15 de `A_DISCUTIR.md`.
  - **Filmina de pasos actualizada:** 4 de preparar (con la validación) y 5 de comparar (una por una, seis modelos, con
    y sin ITBI y placebo, ¿dónde?, examen final). Juan pidió unirla con las de candidatas y validación (queda una sola).
  - **No decir "data mining" en las filminas** (Juan, 2026-12-11: al profesor no le va a gustar). Se dice "una por una"
    (cada variable del ITBI por separado). El script `12_mineria_itbi.py` conserva su nombre.
- **Próximo paso:** decidir con Ignacio cómo presentar el resultado negativo; la prueba final en 2022 (una sola vez;
  **preguntarle a Juan antes**) y una diapositiva de recomendación (para decidir dónde patrullar alcanza con el crimen
  pasado). Posible slide: con y sin construcción, junto a la de con y sin datos inmobiliarios.
- **Después, si hay tiempo:** evaluar la construcción solo en celdas con obras grandes; medir el cambio de
  geocodificación de 2015; tasa de rotación (ventas / stock del IPTU); celdas vecinas como robustez.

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
