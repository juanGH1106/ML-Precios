# A discutir

> Formato: breve. Cada punto = problema · por qué importa · opciones · propuesta.
> Al decidir algo, pasarlo a "Decidido" con fecha y motivo. Última actualización: 2026-12-08.

---

## Novedades para Azul (2026-12-08)
- **Pregunta afinada:** ¿las *variaciones* en las ventas formales ayudan a predecir las *variaciones* en las denuncias?
- **Cambió `05_panel.py`:** predecimos todos los delitos; se suman ventas y volumen (R$) del trimestre anterior.
- **Resultado hasta ahora:** sacando el efecto fijo, las ventas no anticipan los delitos, ni en total ni por tipo (punto 9).
- **Plan para elegir el modelo:** punto 10 y tres diapositivas nuevas. Todavía no hay ningún modelo en el repo.
- **Para opinar:** "Propuesto, falta confirmar" en el punto 10.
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

### 3. Nivel temporal → **trimestre** (propuesta en uso desde 2026-12-05; confirmar con Juan)
| Nivel | Delitos por celda-período | % celdas con 0 delitos | % con 0 ventas | Períodos (sin 2013/17) |
|---|---|---|---|---|
| Mes | 0,39 | 81% | 90% | 120 |
| Trimestre | 1,18 | 66% | 81% | 40 |
| Semestre | 2,36 | 57% | 74% | 20 |
| Año | 4,73 | 51% | 66% | 10 |
- **Por qué trimestre:** el año deja ~7 años utilizables (2014 y 2018 pierden el rezago; 2 son de
  pandemia) → no alcanza para validar. Agregar más baja poco los ceros. Las ventas son escasas en
  cualquier nivel → las variables del ITBI usan una ventana de 12 meses.
- **Robustez:** semestre (cambiar `NIVEL` en `05_panel.py`).

### 9. Efectos fijos de celda → **decidido: clásico, en desvíos** (2026-12-08, ver "Decidido")
- **Cómo:** a cada variable se le resta el promedio de su celda. Para predecir, ese promedio se calcula
  **solo con los años de entrenamiento** (si no, se filtra el futuro).
- **Lasso y Ridge (PENDIENTE, todavía no hacerlo):** primero restar las medias de cada celda y después
  estimar Lasso y Ridge sobre los desvíos. Así no se penalizan los efectos fijos.
- **Primer resultado** (`09_scatter_efectos_fijos.py`): sacando el efecto fijo, la correlación entre
  delitos y ventas del trimestre anterior es **0,00** (sin sacarlo, 0,07). En bloques de 1 km y en
  logaritmos aparece una relación negativa chica (−0,03 a −0,05). Controlando por el volumen de
  transacciones (FWL) también da cero.
- **Por tipo** (`10_scatter_por_tipo.py`): ningún tipo de transacción ni de inmueble predice de forma robusta.
  Remates: −0,18 (error 0,09), pero −0,005 sin los trimestres con delitos extremos.
  Viene de los remates de **comercios** (−0,72; error 0,30), no de viviendas (+0,08; error 0,08). No es
  anticipación: los remates del trimestre siguiente dan casi lo mismo (−0,67) y 5 celdas explican el 64%.
- **Sin efectos fijos de tiempo:** los de los trimestres futuros no se conocen.
- **Zonificación general:** fuera por ahora (cambio de 2017 en parte artificial; categorías distintas).

### 10. Cómo elegir el modelo → **decidido: mejor conjunto con OLS** (2026-12-08, ver "Decidido")
- **Predicción de referencia, sin modelo:** el próximo trimestre = promedio de los últimos 4 trimestres de la celda.
  Ej.: hubo 4, 6, 5 y 5 delitos → predice 5; si después hay 7, se equivoca por 2.
- **Para qué:** un modelo que no se equivoca menos que eso no sirve.
- **No es el efecto fijo:** ese es el promedio de la celda en *todos* los años de entrenamiento, y se resta a los
  datos antes de estimar.
- **Prueba previa** (fuera del repo, 27 candidatas, sin 2022): elige solo crimen de los últimos 12 meses y del
  último trimestre; el ITBI no entra. Mejora apenas a la referencia: 2,91 contra 2,96 (raíz del error
  cuadrático medio). En 2020 (pandemia) casi no predice. El 1% de las observaciones explica 73% a 90% del error.
- **Propuesto, falta confirmar:**
  - Entrenar con el pasado y probar en 2016, 2019, 2020 y 2021. Guardar 2022 para una sola prueba final
    ("caja fuerte", Kleinberg et al., 2018).
  - Sumar el crimen de los últimos 12 meses: es el mejor predictor. Con él son 18 candidatas.
  - Precio de la vivienda: mediana por m² de 12 meses (con un trimestre falta en el 64% de los casos), relativa
    a la ciudad (saca la inflación). Sin ventas → promedio de la celda.
  - Estandarizar igual en todos los modelos, solo con los años de entrenamiento.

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

### 5. Pandemia (2020–2021)
- **Problema:** en 2020 los delitos caen ~24%; afecta al crimen y al mercado inmobiliario.
- **Propuesta:** variable indicadora + prueba de robustez sin esos años.
- **Nota:** la indicadora no ayuda a predecir 2020 (en los años anteriores siempre vale cero).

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
| 2026-12-05 | Nivel temporal: trimestre (semestre como robustez) | Suficientes períodos para validar; ventas con ventana de 12 meses |
| 2026-12-05 | Efectos fijos de celda → de GeoSampa solo variables que cambian en el tiempo | Lo fijo queda absorbido por el efecto fijo |
| 2026-12-07 | **Variable a predecir: todos los delitos** (`crimen_total`), sin separar por tipo (Juan) | Las etiquetas de los tipos cambian entre años (la caída de uno se compensa con la suba de otros); el total es estable |
| 2026-12-08 | **Efecto fijo clásico** (desvíos respecto del promedio de la celda), no el promedio como variable (Juan) | La pregunta es si las variaciones en las ventas formales predicen las variaciones en las denuncias |
| 2026-12-08 | **Predictora: ventas del trimestre anterior** (`ventas_lag1`), menos el promedio de ventas por trimestre de la celda (Juan) | Reemplaza a las ventas de los últimos 12 meses como señal principal |
| 2026-12-08 | **Modelo lineal: mejor conjunto** (OLS, todas las combinaciones) (Juan) | No se saltea ninguna combinación; con 18 candidatas son 262 mil modelos |
| 2026-12-08 | **Candidatas del ITBI:** {compraventa, remate o ejecución, otras} × {vivienda, comercio, otro}, del trimestre anterior, más el precio de la vivienda (Juan) | Van directo a la pregunta. Remates y ejecuciones juntos son 35 mil casos |
| 2026-12-08 | **Fuera de los modelos:** estacionalidad, crimen de las vecinas y variables de entorno (Juan) | No mejoraban la predicción (las vecinas sí, un poco, en logaritmos); con efectos fijos el entorno casi no varía |

**Cómo se implementan 2013 y 2017 como faltantes (en el panel):**
- Las filas se mantienen; el conteo de crimen queda vacío, no en cero.
- No se usan para entrenar ni evaluar.
- Los rezagos que caen en esos años quedan vacíos.
- El ITBI de esos años sí se usa.
- Árboles manejan faltantes solos; Poisson y Lasso: descartar filas o completar + indicadora
  (se define al armar el panel).
