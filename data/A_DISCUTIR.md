# A discutir

> Formato: breve. Cada punto = problema · por qué importa · opciones · propuesta.
> Al decidir algo, pasarlo a "Decidido" con fecha y motivo. Última actualización: 2026-12-09.

---

## Novedades para Juan (Azul, 2026-12-09)
- **Construcción nueva (IPTU) → tampoco mejora** (`14_construccion.py`, punto 12). Lasso, Random Forest y gradient boosting
  con crimen pasado + 3 variables de construcción: igual o peor que solo crimen pasado; el placebo da igual.
- **`comun_modelos.py`:** `preparar(anio, candidatas)` acepta otras variables. Sin ese argumento, todo igual que antes.
- **Pruebas exploratorias (no están en scripts):**
  - Plazo largo (mercado 2011–16 → crimen 2018–19): el ITBI reduce ~2% del error que queda. Muy poco.
  - ¿Qué celdas estarán en el 10% que más aumenta su crimen? Validando con otras zonas, el ITBI parece servir (AUC
    0,700 → 0,727, pasa el placebo). **Validando en el tiempo desaparece** (2019: 0,714 → 0,711; 2021: 0,705 → 0,698).
    Sirve como lección: validar con otras zonas de la misma época engaña.
- **Para el viernes:** el resultado es negativo pero robusto. Le mandamos un mail a Ignacio para charlarlo.

## Novedades para Azul (2026-12-08)
- **Pregunta afinada:** ¿las *variaciones* en las ventas formales ayudan a predecir las *variaciones* en las denuncias?
- **Pasamos a semestres** (Juan) y sumamos una dummy de 2020. El nivel se cambia en un solo lugar: `NIVEL` en `comun.py`.
- **Cambió `05_panel.py`:** predecimos todos los delitos; hay 48 variables nuevas del ITBI (crédito, precio, tipo
  de transacción, de inmueble y de vivienda). La base es `panel_semestre.parquet`; para los modelos, usar `fila_modelo`.
- **Modelos (`11_modelos.py` y `13_arboles.py`; necesitan `scikit-learn`):** mejor conjunto, Lasso, Ridge, Random Forest y
  gradient boosting quedan casi empatados. El ITBI no mejora ninguno (punto 10).
- **Ojo con ese resultado:** los modelos le ganan a no usar modelo por poco (hasta 1,5%) y casi todo por 2020.
- **Data mining del ITBI (`12_mineria_itbi.py`):** de 54 variables, la más robusta es **ventas de viviendas de calidad alta
  → algo más de delitos después** (punto 11). El crédito, nada.
- **Consigna del profesor:** resumen en `CLAUDE.md`. ¿Presentamos el viernes 11/12? Confirmar.
- **Ojo:** el repo es público, también `context/` (propuesta y revisión de literatura). Los crudos van en `data/raw/`.

---

## Pendientes

### 1. Variable de resultado → **decidido: todos los delitos** (2026-12-07, ver "Decidido")
- Antes la propuesta era robos y hurtos sin robo de vehículo, por los cambios de codificación de
  subcategorías entre años (ej. robo de vehículo cae de ~40 mil a ~16 mil en 2016).
- **Por qué el total:** la caída de un tipo se compensa con la suba de otros (2015 → 2016: robo de
  vehículo −24 mil; otros robos +12 mil y otros hurtos +17 mil; total 222 mil → 229 mil). Parece un
  cambio de etiqueta, no datos que faltan → los tipos no son confiables, el total sí.
- **Chequeo pendiente (opcional):** si fuera faltante y no reetiquetado, el total bajaría en las
  celdas donde se concentra el robo de vehículo en 2016–2018. Se puede medir.

| Por año (SP, sin coordenadas por defecto) | 2011 | 2012 | 2014 | 2015 | 2016 | 2018 | 2019 | 2020 | 2021 | 2022 |
|---|---|---|---|---|---|---|---|---|---|---|
| Todos los delitos | 211k | 216k | 211k | 222k | 229k | 188k | 248k | 189k | 194k | 222k |
| Robo de vehículo | 42k | 44k | 43k | 40k | **16k** | **8k** | 23k | 15k | 14k | 19k |
| Otros robos y hurtos | 121k | 124k | 123k | 137k | 166k | 141k | 185k | 144k | 145k | 160k |

### 2. ¿2018 también está incompleto?
- **Problema:** ~16% menos delitos que 2016 y 2019, aun sin robo de vehículo.
- **Por qué importa:** si es faltante, el modelo aprende una baja falsa.
- **Propuesta:** comparar con las estadísticas oficiales de la SSP para la capital antes de decidir.

### 3. Nivel temporal → **decidido: semestre** (Juan, 2026-12-08; antes era trimestre)
| Nivel | Delitos por celda-período | % celdas con 0 delitos | % con 0 ventas | Períodos (sin 2013/17) |
|---|---|---|---|---|
| Mes | 0,39 | 81% | 90% | 120 |
| Trimestre | 1,18 | 66% | 81% | 40 |
| Semestre | 2,36 | 57% | 74% | 20 |
| Año | 4,73 | 51% | 66% | 10 |
- **Por qué no el año:** deja ~7 años utilizables (2014 y 2018 pierden el rezago; 2 son de
  pandemia) → no alcanza para validar. Agregar más baja poco los ceros. Las ventas son escasas en
  cualquier nivel → las variables del ITBI usan una ventana de 12 meses.
- **Cambio a semestre (2026-12-08):** menos ceros y menos ruido, pero 17 períodos para los modelos en vez de 37.
- **Robustez:** trimestre (cambiar `NIVEL` en `comun.py`). Mejor conjunto elige lo mismo.

### 9. Efectos fijos de celda → **decidido: clásico, en desvíos** (2026-12-08, ver "Decidido")
- **Cómo:** a cada variable se le resta el promedio de su celda. Para predecir, ese promedio se calcula
  **solo con los años de entrenamiento** (si no, se filtra el futuro).
- **Lasso y Ridge:** primero se restan las medias de cada celda y después se estima sobre los desvíos. Así no se
  penalizan los efectos fijos.
- **Resultado** (`09`, semestres 2011–2021): sacando el efecto fijo, la correlación entre delitos y ventas del semestre
  anterior es **0,00** (sin sacarlo, 0,10). Controlando por el volumen, también. En bloques de 1 km y en logaritmos hay
  una relación negativa chica (−0,03 a −0,04).
- **Por tipo de transacción** (`10`): nada robusto. Remates: −0,55 (error 0,29), pero −0,04 sin los delitos extremos.
- **Por tipo de inmueble** (`10`): solo los **terrenos**, −0,12 (0,03). ¿Obras que sacan gente de la calle?

| Terrenos: pendiente (error) | Semestres | Trimestres |
|---|---|---|
| Ventas del período anterior | −0,12 (0,03) | −0,04 (0,02) |
| Ídem, controlando por crimen pasado | −0,08 (0,02) | −0,02 (0,02) |
| **Placebo:** ventas del período *siguiente* | −0,03 (0,03) | **−0,04 (0,02)** |

- **Lectura:** en semestres pasa el placebo; en trimestres no. Es una pista, no una conclusión. No mejora la predicción.
- **Sin efectos fijos de tiempo:** los de los semestres futuros no se conocen.
- **Zonificación general:** fuera por ahora (cambio de 2017 en parte artificial; categorías distintas).

### 10. Cómo elegir el modelo → **decidido: mejor conjunto con OLS** (2026-12-08, ver "Decidido")
- **Predicción de referencia, sin modelo:** el próximo semestre = promedio de los últimos dos semestres de la celda.
  Ej.: hubo 4 y 6 delitos → predice 5; si después hay 7, se equivoca por 2.
- **Para qué:** un modelo que no se equivoca menos que eso no sirve.
- **No es el efecto fijo:** ese es el promedio de la celda en *todos* los años de entrenamiento, y se resta a los
  datos antes de estimar.
- **56 candidatas:** 2 de crimen y 54 del ITBI. Son 2⁵⁶ combinaciones: antes de mejor conjunto se filtran las 16 del ITBI
  más relacionadas con el crimen en el entrenamiento.
- **Resultado (`11_modelos.py`, sin 2022):** elige solo el crimen del último semestre y del anteúltimo, en las cuatro
  pruebas. El ITBI no entra: con todas las candidatas el error sube. En trimestres, igual.

| Error (raíz del error cuadrático medio) | 2016 | 2019 | 2020 | 2021 | Promedio |
|---|---|---|---|---|---|
| Sin modelo: promedio de los últimos dos semestres | 4,02 | 6,45 | 5,76 | 3,80 | 5,01 |
| Solo efecto fijo | 5,51 | 8,27 | 5,34 | 4,83 | 5,99 |
| **Mejor conjunto** | 4,11 | 6,67 | 5,26 | 3,81 | **4,96** |
| Crimen pasado + las 2 significativas (punto 11) | 4,11 | 6,67 | 5,26 | 3,81 | 4,96 |
| OLS con las 56 candidatas | 4,11 | 6,67 | 5,28 | 3,85 | 4,98 |
| Lasso | 4,12 | 6,68 | 5,24 | 3,82 | 4,97 |
| Ridge | 4,15 | 6,65 | 5,14 | 3,87 | 4,95 |
| Ridge, solo crimen pasado | 4,15 | 6,64 | 5,14 | 3,84 | 4,94 |
| Gradient boosting | 4,04 | 6,75 | 5,15 | 3,82 | 4,94 |
| Gradient boosting, solo crimen pasado | 4,06 | 6,71 | 5,17 | 3,83 | 4,94 |
| Random Forest | 4,20 | 6,88 | 4,97 | 3,78 | 4,96 |
| Random Forest, solo crimen pasado | 4,09 | 6,76 | 5,12 | 3,75 | **4,93** |

- **Lasso y Ridge** dejan los coeficientes del ITBI casi en cero (el mayor, 0,07; el crimen, 1,7).
- **Árboles:** con los datos del ITBI mezclados al azar (placebo) dan casi lo mismo: 4,957 contra 4,958 en Random Forest;
  4,953 contra 4,941 en gradient boosting (entre corridas cambia hasta 0,05).
- **Problema:** los modelos le ganan a no usar modelo por poco y **casi todo por 2020**. Sin ese año, pierden (4,86 contra
  4,75). Solo Random Forest gana además en 2021.
- **Para decidir dónde patrullar** (5% de celdas con más riesgo): sin modelo se capta 41,8% de los delitos; con cualquier
  modelo, 41,5% a 41,6%.

### 15. El logit de Ignacio (elección de celda) → **el mejor modelo, pero el ITBI tampoco ayuda** (2026-12-11)
- **Qué:** `17_logit.py`. p_j = exp(a_j + rho · log(1 + crimen pasado) + beta · ITBI) / suma; delitos = M · p_j, con M = el total
  de la predicción sin modelo. Se estima como Poisson con efecto fijo de celda y de semestre.
- **Error promedio:** solo crimen pasado **4,904** (mejor que el Random Forest, 4,929) · con ITBI 4,905 · placebo 4,914.
- **Ojo:** el ITBI va recortado a ±5 desvíos; sin recorte explota (placebo 2021: 9,8). Con ±3 o ±10: 4,907 y 4,916.
- Gana en 2020 y 2021 y pierde en 2016 y 2019 contra no usar modelo. Ya está en la tabla final y en el gráfico de con y sin.

### 14. Robos y hurtos por separado → **lo mismo** (2026-12-11)
- **Pregunta:** Ignacio ("¿reduce el error si se centran en delitos a la propiedad?") y Juan. Script `16_robo_y_hurto.py`.
- **Resultado (lineales, error promedio):**

| | Sin modelo | Solo crimen pasado (Ridge) | Con ITBI (Ridge) | 5% de celdas |
|---|---|---|---|---|
| Robos | 1,990 | 1,958 | 1,960 | 33,9% → 33,8% |
| Hurtos | 4,039 | 3,968 | 3,976 | 53,3% → 53,1% |
| Todos | 5,005 | 4,944 | 4,953 | 41,8% → 41,5% |

- Random Forest: robos 1,956 sin ITBI y 1,951 con (0,3%, menos que lo que cambia entre corridas; casi todo 2020); hurtos 3,920 y 3,948.
- El ITBI no ayuda en ninguno. Los hurtos están más concentrados que los robos (el 5% de celdas tiene el 53% contra el 34%).
- **Ojo:** por separado son menos estables (2014: suben robos y bajan hurtos; 2018: pocos robos). Por eso seguimos con el total.

### 13. ¿El promedio esconde zonas donde el ITBI sí ayuda? → **no se ve** (pedido de Ignacio, 2026-12-10)
- **Qué se hizo:** `15_errores_espaciales.py`. Random Forest con y sin ITBI y placebo; error de cada celda en sus 8 semestres de prueba; mapas, distribución y grupos.
- **Resultados:**
  - El mapa del cambio con ITBI parece "sal y pimienta", igual que el del placebo (correlación celda a celda 0,68).
  - **No se repite en el tiempo:** la correlación del cambio entre años de prueba es ~0 (−0,00 a 0,03). Una celda que mejora en 2016 no mejora en 2019.
  - Mejora en 29% de las celdas y empeora en 25%; el 46% no cambia (sin ventas ni delitos).
  - **Por grupos:** el error empeora en las 628 celdas con más de 40 delitos por año (20 por semestre) (centro); en el resto mejora un poco, pero casi todo es 2020 (en 2021 empeora). El placebo hace lo mismo.
- **Trimestres (`NIVEL_TP=trimestre`): lo mismo, más claro.** Error total 3,040 sin ITBI, 3,071 con, 3,053 placebo. Correlación entre años 0,01–0,06; con el placebo 0,64. En las 628 celdas más violentas el ITBI empeora casi 3 veces más que el placebo (0,19 contra 0,07); en el resto, cambios de ~0.
- **Para la presentación:** la heterogeneidad que se ve es ruido del modelo, no zonas donde el mercado informe.
- **Pendiente:** ¿agregar el mapa a 1 km para que se vean mejor las zonas?

### 12. Construcción nueva (IPTU): ¿ayuda a predecir? → **no** (Azul, 2026-12-09)
- **Idea:** más edificios → más gente y comercios → más robos. Es el único dato del mercado que no son ventas.
- **Variables (cambios, log(1 + x)):** unidades nuevas, m² nuevos y unidades nuevas en edificios. Año A: catastro de A − A−1.
- **Poca variación en el tiempo:** solo el 3,6% de la variación del stock es dentro de cada celda; hay construcción nueva
  en el 5,9% de las filas.

| Error promedio | Solo crimen pasado | + construcción | Placebo |
|---|---|---|---|
| Lasso | 4,963 | 4,963 | 4,963 |
| Random Forest | 4,929 | 4,982 | 4,983 |
| Gradient boosting | 4,943 | 4,948 | 4,938 |

- **Lectura:** no aporta. En los árboles empeora igual que el placebo (más variables sin información = más ruido).
- **Pendiente (opcional):** evaluar solo en celdas con construcción grande (donde tendría sentido que pese).

### 11. Data mining del ITBI: ¿alguna variable es significativa?
- **Cómo:** 54 variables, de a una, con efecto fijo, dummy de 2020 y crimen pasado (`12_mineria_itbi.py`).
- **El riesgo:** probando 54, unas 3 dan "significativas" por casualidad. Por eso se exige t > 3,3 (Bonferroni), que
  aparezca en las dos mitades de la ciudad, que aguante sin extremos y que pase el placebo.

| Estadístico t | Semestres | Trimestres | Placebo (semestres) |
|---|---|---|---|
| **Viviendas de calidad alta** (+0,028 delitos por venta) | 3,4 | 3,7 | 0,4 |
| **Terrenos** (−0,082) | −3,9 | −1,6 | −1,0 |
| Ventas con crédito | −0,7 | −0,3 | 0,1 |

- **Lectura posible:** viviendas más caras atraen robos (98% de los delitos son robos y hurtos). No es una prueba causal.
- **Ojo:** con errores agrupados por zona *y* semestre, t = 2,4 y −2,8: no superan 3,3 (son solo 15 semestres). En
  trimestres, calidad alta sí (3,6).
- **Significativa no es lo mismo que útil:** sumar las dos al modelo no baja el error.

### 8. Cambio en la geocodificación del crimen (2015)
- **Problema:** algunos lugares "se mudan" de coordenada en 2015 (ej. Av. Olavo Fontoura: un punto
  hasta 2014, otro a ~120 m desde 2015). Varias celdas céntricas ×3–4 entre 2012 y 2014.
  La celda con más delitos (Praça da República): 80 en 2011, 360 en 2014, 1.096 en 2019 (×14);
  el total de la ciudad sube solo 17% entre 2011 y 2019.
- **Por qué importa:** el crimen puede cambiar de celda por el método, no por la realidad.
- **Opciones:** medir cuántas celdas cambian mucho en 2014–2015 · robustez con grilla corrida ·
  entrenar solo con 2015+.
- **Propuesta:** medirlo antes de modelar.

### 4. Fecha del hecho vs. fecha de registro
- **Problema:** usamos la fecha del hecho. Los delitos denunciados al año siguiente faltan al final
  de 2022, y también al final de 2012 y de 2016 (porque 2013 y 2017 faltan).
- **Propuesta:** confirmar la fecha del hecho y evaluar cortar los últimos meses antes de cada
  año faltante.

### 5. Pandemia (2020–2021) → **decidido: dummy de 2020** (Juan, 2026-12-08)
- **Problema:** en 2020 los delitos caen ~24%; afecta al crimen y al mercado inmobiliario.
- **Ojo:** la dummy no ayuda a predecir 2020 (en los años anteriores siempre vale cero). Solo actúa en la prueba de
  2021, y casi no cambia el error (3,814 con dummy; 3,810 sin).

### 6. Escala de las señales de precio
- **Problema:** pocas ventas por celda. Medido (compraventas 2011–2022, 39.052 celdas):

| Nivel | Ventas promedio por celda-período | % con 0 ventas | % con 5 o más |
|---|---|---|---|
| Mes | 0,21 | 90% | 0,8% |
| Trimestre | 0,64 | 81% | 3,6% |
| Semestre | 1,28 | 74% | 7% |
| Año | 2,56 | 66% | 12% |

- **Lectura:** el precio mediano por celda solo es usable en pocas celdas, incluso con datos anuales.
- **Opciones:** radio más grande (500 m o celda + 8 vecinas) · modelo hedónico o de ventas
  repetidas · usar la cantidad de ventas (incluido cero) como señal.
- **Propuesta:** cantidad de ventas a nivel celda + precio (hedónico) con radio más grande.
- **Por ahora (2026-12-05):** el panel se arma con la celda de 200 m; ampliar el radio se decide al final.

### 7. Ventas "en lote madre" (obra nueva) desde 2019
- **Problema:** departamentos en pozo registrados con el SQL del terreno original: muchas ventas
  del mismo SQL en el año (ej. 1.141 en un SQL en 2022), con el área del terreno.
  Pasan de ~500/año (2011–2018) a 5.776 (2019) y 44.885 (2022) = 31% de las ventas de 2022.
- **Por qué importa:** (1) el precio por m² está mal (área del terreno); (2) son mercado
  primario, otra señal que la reventa; (3) el terreno ya no está en el mapa → se ubican por manzana.
- **Hecho:** quedan marcadas (`venta_en_lote_madre`, umbral 10 ventas/SQL/año) y sin `precio_m2`.
- **Opciones:** excluirlas del precio y usarlas como señal aparte ("lanzamientos por celda") ·
  revisar si el salto de 2019 es un cambio de registro (no verificado).
- **Propuesta:** precio solo con reventa; lanzamientos como variable aparte.
- **En los modelos (2026-12-08):** la obra nueva cuenta en "otro", no en vivienda.

---

## Problemas en los datos

**SPSafe (crimen)**
| Problema | Estado |
|---|---|
| Una fila por persona/objeto; el nº de BO se repite entre delegacías | Resuelto: delito = año + BO + delegacía + tipo |
| 2006–2010 sin coordenadas | Resuelto: período 2011–2022 |
| 2013 y 2017 incompletos | Resuelto: quedan como faltantes |
| Codificación de tipos cambia entre años; robo de vehículo cae en 2016–2018 | Pendiente 1 |
| 2018 bajo | Pendiente 2 |
| 5–25% de los delitos de la capital sin coordenadas (2011–2022) | Abierto: ¿sesgo espacial? |
| Delitos de todo el estado; `CIDADE` casi siempre vacía | Resuelto: filtro por coordenadas + límite IBGE |
| Fechas vacías o absurdas (5.842) | Resuelto: descartadas |
| Coordenadas por defecto: 16 puntos con miles de delitos de calles distintas (2011–2014), casi todos de 50 comisarías del **interior** del estado | Resuelto en `05_panel.py`: se excluyen 23.632 delitos. Esas comisarías también pueden estar mal en `crimen_sin_coordenadas.parquet` (no se usa) |
| Cambio de geocodificación en 2015 | Pendiente 8 |
| Vemos delitos **denunciados**, no ocurridos: si el mercado cambia quién vive en la celda, puede cambiar cuánto se denuncia | Abierto: aclararlo en el trabajo |
| Picos reales por eventos (ej. *blocos* de Carnaval en Pinheiros: 733 delitos en 2019T1) | No es error; revisar resultados sin extremos |

**ITBI (precios)**
| Problema | Estado |
|---|---|
| Sin coordenadas (solo SQL y dirección) | Resuelto: edificio (vía IPTU) → lote → manzana. 2011–2018: ~70% edificio, ~25% lote, 2–4% manzana, ~0% sin ubicar |
| Departamentos: en el mapa el edificio es 1 polígono | Resuelto con el IPTU 2011–2022 (SQL de la unidad → nº de condominio) |
| Casas y terrenos: cruzan por lote 96% (2011) pero 70% (2019) | Explicado: ventas en lote madre (pendiente 7) |
| Ventas con fecha de transacción anterior al año de pago (desde 1994) | Se usa la fecha de transacción; el panel usa solo 2011–2022 |
| Manzanas que cruzan celdas | Medir; robustez con grilla corrida 100 m. Ej.: la celda con más ventas (Interlagos, 2.763) tiene 1.513 ubicadas solo por manzana y 1 delito en 10 años |
| Pocas ventas por celda | Pendiente 6 |
| Ventas de una parte del inmueble (8,5% de las viviendas): se paga la parte, pero el área es la total → precio por m² muy bajo | Resuelto en `precio_vivienda_rel_ult12m` (solo ventas completas). `log_precio_m2_mediana_ult12m` todavía las incluye (los modelos no lo usan) |
| Solo ~80% de las compraventas son residenciales (72% vivienda + 8% obra nueva); el resto son cocheras, comercios y terrenos | Separadas en `10_scatter_por_tipo.py`; el panel cuenta todas |
| SQL como número (sin ceros iniciales); una columna mal nombrada desde 2019 | Se corrige en el script |

**GeoSampa (entorno urbano)**
| Problema | Estado |
|---|---|
| `share_parques` sube 22% de golpe en 2021 (90% de todo el cambio del período) | Abierto: revisar si es un parque nuevo o un cambio de registro |
| Con efecto fijo queda poca variación: entre 0,3% y 15%, salvo estación nueva (81%) | Decidido: los modelos no las usan |

---

## Decidido
| Fecha | Decisión | Motivo |
|---|---|---|
| 2026-12-04 | Grilla de 200 × 200 m (EPSG:31983), 39.052 celdas | McMillen et al. (2019): pocas manzanas, unidades iguales, sin límites arbitrarios |
| 2026-12-04 | Fechas guardadas por día y hora | Nivel temporal sin definir |
| 2026-12-04 | Período 2011–2022 (sin geocodificar 2006–2010) | Sin coordenadas antes de 2011 |
| 2026-12-04 | 2013 y 2017 como faltantes, no se eliminan | Incompletos; romperían las estimaciones |
| ~~2026-12-04~~ | ~~Solo categorías de delito estables~~ → reemplazado el 2026-12-07 | Ver abajo |
| 2026-12-04 | Ventas ubicadas por SQL → lote fiscal (manzana como respaldo) | Más preciso que geocodificar direcciones |
| 2026-12-05 | Panel con celda de 200 m; ampliar radio del precio se decide al final | Avanzar sin bloquear |
| ~~2026-12-05~~ | ~~Nivel temporal: trimestre (semestre como robustez)~~ → reemplazado el 2026-12-08 | Ver abajo |
| 2026-12-05 | Efectos fijos de celda → de GeoSampa solo variables que cambian en el tiempo | Lo fijo queda absorbido por el efecto fijo |
| 2026-12-07 | **Variable a predecir: todos los delitos** (`crimen_total`), sin separar por tipo (Juan) | Las etiquetas de los tipos cambian entre años (la caída de uno se compensa con la suba de otros); el total es estable |
| 2026-12-08 | **Efecto fijo clásico** (desvíos respecto del promedio de la celda), no el promedio como variable (Juan) | La pregunta es si las variaciones en las ventas formales predicen las variaciones en las denuncias |
| 2026-12-08 | **Nivel temporal: semestre** (trimestre como robustez) (Juan) | Menos ceros y menos ruido |
| 2026-12-08 | **Dummy de 2020** en los scatters y en los modelos (Juan) | Pandemia |
| 2026-12-08 | **Predictora: ventas del período anterior** (`ventas_lag1`), menos el promedio de ventas de la celda (Juan) | Reemplaza a las ventas de los últimos 12 meses como señal principal |
| 2026-12-08 | **Modelo lineal: mejor conjunto** (OLS, todas las combinaciones) (Juan) | No se saltea ninguna combinación; con 18 candidatas son 262 mil modelos |
| 2026-12-08 | **Candidatas del ITBI:** {compraventa, remate o ejecución, otras} × {vivienda, comercio, otro}, del semestre anterior, más el precio de la vivienda (Juan) | Van directo a la pregunta. Remates y ejecuciones juntos son 35 mil casos |
| 2026-12-08 | **Crimen pasado: último semestre y anteúltimo.** Si el anteúltimo cae en un año sin datos, se repite el último | Juan pidió dos períodos sin perder filas: así son 17 semestres en vez de 14 |
| 2026-12-08 | **Predicción de referencia, sin modelo:** promedio de los últimos dos semestres (Juan) | Es lo más simple que se puede hacer; solo se usa en los años de prueba, así que no hace perder filas |
| 2026-12-08 | **Validación:** entrenar con el pasado; probar en 2016, 2019, 2020 y 2021; 2022 guardado para el final (Juan) | Partir al azar dejaría ver el futuro. "Caja fuerte" de Kleinberg et al. (2018) |
| 2026-12-08 | **Precio de la vivienda:** mediana por m² de 12 meses, relativa a la ciudad; sin ventas → promedio de la celda (Juan) | En un solo trimestre faltaba en el 64% de los casos; lo relativo saca la inflación |
| 2026-12-08 | **Estandarizar** igual en todos los modelos, con los años de entrenamiento (Juan) | Obligatorio en Lasso y Ridge; en OLS no cambia nada |
| 2026-12-08 | **Lasso y Ridge:** la penalización con menor error promedio en las cuatro pruebas | Misma regla que el tamaño en mejor conjunto |
| 2026-12-08 | **Ampliar el ITBI:** 38 variables más (crédito, precio, tipo de transacción, de inmueble y de vivienda) (Juan) | Buscar si alguna variable del ITBI es significativa |
| 2026-12-08 | **Fuera de los modelos:** estacionalidad, crimen de las vecinas y variables de entorno (Juan) | No mejoraban la predicción (las vecinas sí, un poco, en logaritmos); con efectos fijos el entorno casi no varía |

**Cómo se implementan 2013 y 2017 como faltantes (en el panel):**
- Las filas se mantienen; el conteo de crimen queda vacío, no en cero.
- No se usan para entrenar ni evaluar.
- Los rezagos que caen en esos años quedan vacíos.
- El ITBI de esos años sí se usa.
- Árboles manejan faltantes solos; Poisson y Lasso: descartar filas o completar + indicadora
  (se define al armar el panel).
