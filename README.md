# ¿El mercado inmobiliario anticipa el crimen? — São Paulo

TP final de Machine Learning (Maestría, UNLP). Juan de Mendonça y Azul Menduiña.

Pregunta: ¿los precios y la actividad inmobiliaria de hoy (ITBI) mejoran la predicción del crimen
futuro en São Paulo, una vez que ya sabemos dónde hubo crimen en el pasado?
En concreto: ¿las variaciones en las ventas formales de una celda ayudan a predecir las variaciones en las denuncias?
Detalle en `context/proposal.docx`. Decisiones en `CLAUDE.md` (memoria del proyecto); novedades y pendientes
en `data/A_DISCUTIR.md`.

## Estructura de carpetas

```
ML-Precios/
├── CLAUDE.md            memoria del proyecto: decisiones, justificaciones, pendientes
├── README.md            este archivo
├── context/             propuesta, presentación vieja y revisión de literatura
├── lit/                 papers de la literatura (PDF)
├── Presentacion/        presentación en Beamer (nueva/ = la actual, vieja/ = idea y bases)
├── codes/               scripts de Python, numerados en el orden en que se corren
│   ├── README.md        qué hace cada script (siempre actualizado)
│   ├── comun.py         rutas y parámetros compartidos (carpetas, tamaño de celda, proyección)
│   └── 00_grilla.py … 13_arboles.py
└── data/
    ├── A_DISCUTIR.md    problemas de los datos y decisiones pendientes, con contexto
    ├── raw/             datos crudos (ver data/raw/README.md: qué es cada uno y cómo bajarlo)
    ├── interim/         archivos temporales (se pueden borrar)
    └── processed/       bases limpias, listas para usar (final/ = base para los modelos)
```

**Rutas:** todas están en `codes/comun.py` y son relativas a la raíz del repo, así que el código
corre igual en Windows y en Mac. Los crudos grandes van dentro de `data/raw/` (SPSafe, ITBI,
GeoSampa) pero no se suben a git: se bajan aparte siguiendo `data/raw/README.md`.

**Qué hay en git:** el código, la documentación, los datos chicos y las bases procesadas
livianas (grilla, panel final, variables de GeoSampa). Las bases procesadas de más de 30 MB
(crimen, ITBI, IPTU) se regeneran con los scripts.

## Cómo correr todo

Requisitos: Python 3.11 o más nuevo, con `pandas`, `geopandas`, `pyogrio`, `pyarrow`, `scipy`,
`matplotlib` (gráficos), `scikit-learn` (modelos) y `python-calamine` (para leer los Excel del ITBI).
- Windows, si `pip` da error de certificados SSL:
  `python -m pip install --use-feature=truststore geopandas pyogrio pyarrow scipy matplotlib scikit-learn python-calamine`.
- Mac con macOS 12: `python3 -m pip install --only-binary=:all: geopandas pyogrio pyarrow scipy matplotlib scikit-learn python-calamine`
  (sin `--only-binary` intenta compilar `pyproj` y falla).

Desde la raíz del repo, en orden (detalle y tiempos en `codes/README.md`):
```
python codes/00_grilla.py              # ~1 minuto
python codes/01_crimen_spsafe.py       # ~10-15 minutos
python codes/02_descargar_geosampa.py  # ~20-40 minutos (baja lotes y manzanas)
python codes/03_iptu.py                # ~20 minutos (necesita los ZIP del IPTU bajados a mano)
python codes/04_itbi.py                # ~10 minutos
python codes/06_descargar_geosampa_capas.py
python codes/07_variables_geosampa.py
python codes/05_panel.py               # ~1-3 minutos: arma data/processed/final/panel_semestre.parquet
# Gráficos de la presentación (van a Presentacion/nueva/figuras/)
python codes/08_mapas_calor.py          # mapa de calor y estadísticas descriptivas
python codes/09_scatter_efectos_fijos.py  # delitos contra ventas del semestre anterior
python codes/10_scatter_por_tipo.py     # ídem, por tipo de transacción y de inmueble
# Modelos (alcanza con el panel, que está en git)
python codes/11_modelos.py              # ~40 segundos: mejor conjunto, Lasso y Ridge
python codes/12_mineria_itbi.py         # ~20 segundos: data mining de las variables del ITBI
python codes/13_arboles.py              # ~50 minutos: Random Forest y gradient boosting
```
Para usar la base final alcanza con `data/processed/final/panel_semestre.parquet` (está en git):
no hace falta correr nada. El nivel temporal (semestre, trimestre…) se cambia con `NIVEL` en `codes/comun.py`.

## Unidad espacial: grilla de 200 × 200 m

`00_grilla.py` divide el municipio (límite oficial IBGE, 1.521 km²) en celdas cuadradas de 200 m
en la proyección SIRGAS 2000 / UTM 23S (EPSG:31983). Resultado: **39.052 celdas**
(`data/processed/grilla_200m.gpkg`). Cada celda tiene un `id_celda` (ej. `c1645_f36945`) y la
proporción de su área dentro del municipio (`share_dentro_municipio`, < 1 en el borde).
La grilla está anclada a múltiplos de 200 m, así que cualquier base se asigna a la misma celda
con la función `coordenadas_a_celda` de `comun.py`.

Justificación: McMillen, Sarmiento-Barbieri y Singh (2019, JUE) usan celdas de ~1/8 × 1/8 de milla;
es una escala de pocas manzanas que captura la naturaleza muy localizada del crimen y, al ser
unidades iguales, no depende de límites administrativos arbitrarios.

## Base de crimen (SPSafe) — `01_crimen_spsafe.py`

### Qué hace el script
1. Lee cada año (2006–2022) y se queda con las columnas útiles.
2. **Pasa de una fila por persona/objeto a una fila por delito.** La base original repite el delito
   por cada víctima, autor, vehículo o celular. Un delito = año + nº de BO + delegacía + tipo de delito
   (el nº de BO solo se repite entre delegacías distintas).
3. Valida las coordenadas y se queda con los delitos **dentro del municipio de São Paulo**
   (el archivo trae todo el estado y la columna `CIDADE` está casi siempre vacía).
4. Asigna cada delito a su **celda de 200 m**.
5. Guarda la **fecha del hecho por día y hora** (y además año, semestre, trimestre, mes ya calculados).
6. Clasifica los ~550 tipos de `NATUREZA_APURADA` en grupos (ver abajo), sin perder el texto original.

### Archivos que produce (`data/processed/`)
| Archivo | Contenido |
|---|---|
| `crimen_sp_geo.parquet` | **Base principal.** Un delito por fila, dentro de SP, con coordenada, celda, fecha y tipo |
| `crimen_sin_coordenadas.parquet` | Delitos de delegacías de la capital **sin** coordenadas, con dirección (para geocodificar si hace falta) |
| `crimen_cobertura_por_anio.csv` | Cuántos registros quedan en cada paso, por año |
| `crimen_tipos.csv` | Clasificación de cada tipo de delito, para revisar a mano |

Para abrir un parquet en Python: `pd.read_parquet("data/processed/crimen_sp_geo.parquet")`.
En R: `arrow::read_parquet(...)`.

### Variables principales de `crimen_sp_geo.parquet`
- **Tipo de delito:** `natureza_apurada` (original), `delito_grupo` (roubo, furto, homicidio_doloso,
  latrocinio, morte_intervencao_policial, lesao_corporal, sexual, drogas, armas, ...),
  `delito_objeto` (para robos/hurtos: VEICULO, TRANSEUNTE, RESIDENCIA, ...), `violento`,
  `es_delito` (False para registros administrativos y "morte suspeita"), `ato_infracional` (autor menor).
- **Cuándo:** `fecha_ocorrencia`, `hora_ocorrencia`, `periodo_ocorrencia`, `anio`, `semestre`,
  `trimestre`, `mes`, `anio_mes`, `dia_semana`; además `fecha_comunicacao` y `fecha_elaboracao` del BO.
- **Dónde:** `lat`, `lon`, `x_utm`, `y_utm`, `id_celda`, `tipo_local`, `logradouro`, `bairro`,
  `delegacia_circunscricao`.
- **Otras:** `flagrante`, `bo_autoria`, `involucra_vehiculo`, `involucra_celular`,
  `n_filas_origen` (cuántas personas/objetos tenía el registro original).

### Diagnóstico: problemas de la base que hay que tener en cuenta
Resultado: **2.378.798 delitos** dentro de SP con coordenadas (incluye registros no delictivos,
marcados con `es_delito = False`). Ver `crimen_cobertura_por_anio.csv`.

1. **2006–2010 no tienen ninguna coordenada** (el 100% vacías). Son ~600 mil delitos de delegacías
   de la capital que no entran en la grilla. La base con coordenadas empieza de hecho en **2011**.
   Están en `crimen_sin_coordenadas.parquet` con dirección (`logradouro`, `numero_logradouro`,
   `bairro`), por si decidimos geocodificarlos. (Los pocos delitos 2006–2010 de la base principal son
   hechos viejos denunciados en 2011 o después).
2. **2013 y 2017 vienen incompletos**: ~55 mil delitos en SP contra ~230 mil en los otros años.
   Casi no tienen robos (`roubo`): 2013 → 1.121 y 2017 → 1.030, contra ~100 mil en un año normal.
3. **Qué tipos de delito trae cambia según el año.** Los homicidios dolosos aparecen recién en 2011
   y suben fuerte en 2017 (~80/año → ~580/año); el latrocinio aparece recién en 2018; los robos en
   aplicaciones de transporte desde 2018. Antes de 2010 la base es casi solo de vehículos.
   → Las series de cada tipo no son comparables entre años sin controlar por esto.
4. **Entre 2011 y 2022, ~8–25% de los delitos de la capital no tienen coordenadas**
   (columna `pct_capital_con_coordenadas`: entre 75% en 2014 y 95% en 2016).
5. La base viene **dominada por delitos contra la propiedad** (robos y hurtos de vehículos, a
   peatones, celulares). Lesiones, drogas, delitos sexuales aparecen muy poco porque solo entran como
   tipo adicional dentro de BOs de otros delitos: no sirven como variable a predecir.
6. Con celdas de 200 m hay **muchos ceros**: 23.518 de las 39.052 celdas tienen algún delito en todo
   el período, y en 2019 una celda con delitos tiene en promedio ~1 delito por mes.
7. Las coordenadas se ven razonables: los puntos más repetidos (estaciones y el centro) no
   llegan al 2% del total.
8. Las "delegacías de la capital" (para los registros sin coordenadas) se definen como las que
   tienen al menos 50% de sus delitos geolocalizados dentro del municipio: 159 delegacías.
