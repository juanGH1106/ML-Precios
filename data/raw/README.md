# Datos crudos (`data/raw/`)

> Datos tal como vienen de la fuente. **No se modifican**: los scripts de `codes/` los leen y
> guardan los resultados limpios en `data/processed/`. Última actualización: 2026-12-07.
> Todas las rutas están en `codes/comun.py`, relativas a la raíz del repo.

## 1. En git (archivos chicos)

| Archivo | Qué es | Fuente | Lo usa |
|---|---|---|---|
| `limites/municipio_sp_ibge.geojson` | Límite oficial del municipio de São Paulo (1.521 km²) | IBGE, API de malhas v3, municipio 3550308, calidad máxima ([link](https://servicodados.ibge.gov.br/api/v3/malhas/municipios/3550308?formato=application/vnd.geo%2Bjson&qualidade=maxima)); bajado de nuevo en diciembre de 2026, sale idéntico byte a byte | `00_grilla.py`, `01_crimen_spsafe.py` |
| `inauguraciones_estaciones.csv` | Fecha de apertura de las estaciones de metro y tren abiertas desde 2011 (y de las posteriores a 2022 que aparecen en el mapa) | **Armada a mano** desde Wikipedia (ver abajo) | `07_variables_geosampa.py` |
| `ITBI/GUIAS_DE_ITBI_PAGAS_12-2022.xlsx` | ITBI 2022 (los demás años se bajan aparte, ver sección 2) | Prefeitura de São Paulo | `04_itbi.py` |
| `IBGE/ODS/` | Censo 2022: resultados generales de la muestra por área de ponderação | IBGE ([descarga](https://ftp.ibge.gov.br/Censos/Censo_Demografico_2022/Microdados_e_Areas_de_Ponderacao/Areas_de_Ponderacao/)) | Todavía no (control secundario, pendiente) |
| `Acces to Opportunity/` | Población y renta por hexágono, 2010 | Access to Opportunity (IPEA) | No se usa |

**`inauguraciones_estaciones.csv`** — GeoSampa no tiene fechas de apertura, así que se armó a mano.
- Columnas: `estacion`, `linea_geosampa` (nombre de la línea en el mapa, para cruzar), `linea`,
  `fecha_inauguracion`, `fuente`, `verificado`.
- `verificado = si`: fecha leída textualmente en Wikipedia. `no`: viene de un resumen o de memoria
  → **revisar con una fuente oficial** (Metrô, CPTM) antes de entregar.
- Las estaciones que **no** están en la tabla se asumen abiertas **antes de 2011**.

## 2. Fuera de git (archivos grandes: se bajan y se ponen en estas carpetas)
Pesan demasiado para GitHub (están en `.gitignore`). Para reproducir todo hay que bajarlos y
dejarlos en estas carpetas, dentro de `data/raw/`:

| Carpeta | Qué es | Fuente | Cómo se obtiene | Lo usa |
|---|---|---|---|---|
| `SPSafe/csv/SPSafe_AAAA.csv` (2003–2022, ~3,5 GB) | Boletines de ocorrência con tipo de delito, fecha y coordenadas (una fila por persona/objeto) | SPSafe (USP), a partir de datos de la SSP-SP ([Zenodo](https://zenodo.org/records/16739645)) | Descarga manual (ver abajo) | `01_crimen_spsafe.py` |
| `ITBI/*.xlsx` (2006–2022) | Guías de ITBI pagadas: una hoja por mes, una fila por transacción | Prefeitura de São Paulo, Secretaria da Fazenda: "Guias de ITBI pagas" ([descarga, 2006–2026](https://prefeitura.sp.gov.br/web/fazenda/w/acesso_a_informacao/31501)) | Descarga manual, un Excel por año | `04_itbi.py` |
| `GeoSampa/lotes_fiscais.gpkg`, `quadras_fiscais.gpkg` | Mapas de lotes y manzanas fiscales | GeoSampa (Prefeitura), servicio WFS oficial | Automática: `02_descargar_geosampa.py` | `04_itbi.py` |
| `GeoSampa/IPTU/IPTU_AAAA.zip` (2011–2022) | Catastro del IPTU: un inmueble por fila | GeoSampa → capa Lote → "Saiba mais sobre a camada" → botón "IPTU" | **Manual** (el sitio bloquea la descarga automática) | `03_iptu.py` |
| `GeoSampa/capas/*.gpkg` | Capas auxiliares: estaciones, corredores, shoppings, parques, favelas, ZEIS, ejes | GeoSampa, servicio WFS oficial | Automática: `06_descargar_geosampa_capas.py` | `07_variables_geosampa.py` |

Si ya los tenés bajados en otro lado (por ejemplo en `Downloads`), alcanza con mover las carpetas:
`crimen/csv` → `SPSafe/csv`, `precios` → `ITBI`, `geosampa` → `GeoSampa`.

`GeoSampa/capas/` puede tener además 27 capas que se bajaron en una primera versión y no se usan
(escuelas, iluminación, paradas, zonificación, límites policiales…). Se pueden borrar.

### SPSafe: cómo bajarlo
- Registro en Zenodo: https://zenodo.org/records/16739645
- Paper: Freitas, Clarindo y Aguiar (2023), "SPSafe: um dataset sobre dados de criminalidade no
  estado de São Paulo", *Dataset Showcase Workshop (DSW)*, SBC. https://doi.org/10.5753/dsw.2023.233945

Versión CSV (555 MB comprimida), desde la raíz del repo:
```bash
mkdir -p data/raw/SPSafe && cd data/raw/SPSafe
curl -L -o csv.zip "https://zenodo.org/api/records/16739645/files/csv.zip/content"
unzip csv.zip && rm csv.zip
```
El mismo registro también ofrece una versión JSON (`json.zip`, 788 MB).

## 3. Bases que evaluamos y NO usamos

### OpenStreetMap histórico (API ohsome)
Estaba en la propuesta para medir comercios, bares, escuelas, transporte e iluminación año a año.
**No lo usamos** (decisión del 2026-12-05):
- **El modelo tiene efectos fijos de celda**, así que solo sirven las variables que cambian en el
  tiempo. En OSM, ese cambio está muy contaminado por el **esfuerzo de mapeo**: el mapa lo cargan
  voluntarios, y que aparezcan más bares en una celda puede significar que alguien los mapeó, no
  que abrieron. São Paulo se mapeó mucho más en los últimos años.
- La parte confiable de OSM (dónde hay comercios, bares, etc.) es casi fija → queda absorbida por
  el efecto fijo.
- La iluminación casi no está cargada en São Paulo.
- Hay fuentes oficiales que cubren lo mismo sin ese problema: el **IPTU** (uso comercial,
  construcción nueva, densidad, todos los años) y **GeoSampa** (estaciones, corredores, etc. con fecha).
- Se podría retomar como complemento normalizando por la actividad de mapeo.

### Capas fijas de GeoSampa (escuelas, iluminación, paradas, policía, zonificación general)
Son una foto de hoy (2025–2026), sin fecha → quedan absorbidas por el efecto fijo de celda.
La zonificación sí cambia en 2017, pero ese cambio es en buena parte artificial (las leyes de 2004
y 2016 usan categorías distintas).

### Otras mencionadas en la propuesta
- **Luces nocturnas VIIRS:** celdas de ~500 m, demasiado gruesas para la grilla de 200 m.
- **Censo 2010/2022:** pendiente (sería solo control secundario; con efectos fijos aporta poco,
  porque son dos fotos).
