# Bases procesadas (`data/processed/`)

> Bases limpias que generan los scripts de `codes/`. **No se editan a mano**: si algo está mal, se
> corrige el script y se vuelve a correr. Última actualización: 2026-12-08.
> Qué hace cada script: `codes/README.md`. Problemas y decisiones: `data/A_DISCUTIR.md`.

## Resumen

| Archivo | Qué es | Una fila = | Filas | Script |
|---|---|---|---|---|
| **`final/panel_semestre.parquet`** | **BASE FINAL para los modelos** | celda × semestre | 937.248 | `05_panel.py` |
| `final/panel_trimestre.parquet` | La misma base por trimestre (robustez) | celda × trimestre | 1.874.496 | `05_panel.py` |
| `final/DICCIONARIO.md` | Qué es cada variable de la base final | — | — | (a mano) |
| `modelos/comparacion_semestre.csv` (y `_trimestre`) | Resultados: error de cada modelo en cada año de prueba | modelo | 11 | `11_modelos.py` |
| `modelos/mejor_conjunto_semestre.csv` (y `_trimestre`) | Resultados: el mejor modelo de cada tamaño y qué variables usa | cantidad de variables | 17 | `11_modelos.py` |
| `modelos/lasso_ridge_semestre.csv` (y `_trimestre`) | Resultados: error promedio con cada penalización | penalización | 121 | `11_modelos.py` |
| `modelos/coeficientes_semestre.csv` (y `_trimestre`) | Resultados: coeficientes de cada modelo, con datos hasta 2021 | variable | 56 | `11_modelos.py` |
| `modelos/arboles_semestre.csv` | Resultados: error de Random Forest y gradient boosting, con y sin datos inmobiliarios | modelo | 6 | `13_arboles.py` |
| `modelos/arboles_configuraciones_semestre.csv` | Resultados: todas las configuraciones probadas | configuración | 126 | `13_arboles.py` |
| `modelos/mineria_itbi_semestre.csv` (y `_trimestre`) | Resultados: relación de cada variable del ITBI con los delitos siguientes | variable del ITBI | 54 | `12_mineria_itbi.py` |
| `construccion_celda_anio.parquet` | Stock del IPTU y construcción nueva por celda y año (2011–2022) | celda × año | ~260 mil | `14_construccion.py` |
| `modelos/construccion_semestre.csv` | Resultados: error de Lasso, Random Forest y gradient boosting con y sin construcción nueva, y placebo | modelo | 10 | `14_construccion.py` |
| `modelos/construccion_configuraciones_semestre.csv` | Resultados: configuraciones de árboles probadas | configuración | — | `14_construccion.py` |
| `modelos/predicciones_rf_semestre.parquet` (y `_trimestre`) | Predicciones del Random Forest sin ITBI, con ITBI y placebo, en las pruebas 2016/2019/2020/2021 | celda × período de prueba | 312.416 (624.832 en trimestres) | `15_errores_espaciales.py` |
| `modelos/errores_por_celda_semestre.csv` (y `_trimestre`) | Error de cada celda sin ITBI, con ITBI y placebo, y su cambio; delitos y ventas por año en 2011–2015 | celda | 39.052 | `15_errores_espaciales.py` |
| `modelos/logit_semestre.csv` | Resultados: error del logit de elección de celda solo con crimen pasado, con ITBI y placebo | modelo | 3 | `17_logit.py` |
| `modelos/robo_y_hurto_lineales_semestre.csv` (y `_arboles_`) | Resultados: error de los modelos prediciendo robos y hurtos por separado (y el total, en los lineales), con y sin ITBI | modelo | 15 (6) | `16_robo_y_hurto.py` |
| `grilla_200m.gpkg` | Grilla de celdas de 200 × 200 m (mapa) | celda | 39.052 | `00_grilla.py` |
| `crimen_sp_geo.parquet` | Delitos dentro de São Paulo con coordenadas y celda | delito | 2.378.798 | `01_crimen_spsafe.py` |
| `crimen_sin_coordenadas.parquet` | Delitos de comisarías de la capital sin coordenadas (no se usa) | delito | 976.448 | `01_crimen_spsafe.py` |
| `crimen_cobertura_por_anio.csv` | Control: cuántos delitos quedan en cada paso, por año | año | 17 | `01_crimen_spsafe.py` |
| `crimen_tipos.csv` | Control: cómo se clasificó cada tipo de delito | tipo de delito | 503 | `01_crimen_spsafe.py` |
| `iptu/iptu_AAAA.parquet` | Catastro del IPTU: todos los inmuebles de la ciudad | inmueble | 3,0–3,6 millones por año | `03_iptu.py` |
| `iptu/iptu_resumen.csv` | Control: inmuebles y condominios por año | año | 12 | `03_iptu.py` |
| `itbi_ventas.parquet` | Ventas de inmuebles (ITBI) ubicadas en la grilla | guía de ITBI | 1.976.822 | `04_itbi.py` |
| `itbi_cobertura_por_anio.csv` | Control: con qué precisión se ubicaron las ventas, por año | año de transacción | 30 | `04_itbi.py` |
| `itbi_ventas_por_celda.csv` | Control: ventas por celda según el nivel temporal | nivel temporal | 4 | `04_itbi.py` |
| `variables_geosampa.parquet` | Variables de entorno urbano que cambian en el tiempo | celda × año | 468.624 | `07_variables_geosampa.py` |

Todas usan la misma grilla: la columna **`id_celda`** une cualquier base con cualquier otra.
Coordenadas en metros: SIRGAS 2000 / UTM 23S (EPSG:31983).

---

## `final/panel_semestre.parquet` — base final
Celda × semestre, 2011–2022. Tiene lo que se predice (crimen del semestre) y las variables para
predecirlo, todas del pasado: crimen, ventas y precios del ITBI, y entorno urbano de GeoSampa.
**Ver `final/DICCIONARIO.md`.** Para entrenar y evaluar, usar `fila_modelo == True`.

## `grilla_200m.gpkg`
Mapa (se abre en QGIS). Columnas: `id_celda`, `col`, `fila`, `share_dentro_municipio` (parte de la
celda dentro del municipio), `lat_centro`, `lon_centro` y la geometría.

## `crimen_sp_geo.parquet`
Un delito por fila (la base original tiene una fila por persona u objeto), 2006–2022.
Casi todos son de 2011 en adelante: antes de 2011 no hay coordenadas (solo 3.824 delitos).
- **Qué y cuándo:** `natureza_apurada` (texto original), `delito_grupo` (robo, hurto, …),
  `delito_objeto` (vehículo, transeúnte, …), `violento`, `es_delito`; `fecha_ocorrencia` (día del
  hecho), `hora_ocorrencia`, `anio`, `trimestre`, `mes`; fechas de denuncia y de registro.
- **Dónde:** `lat`, `lon`, `x_utm`, `y_utm`, `id_celda`; dirección (`logradouro`, `bairro`) y comisarías.
- **Ojo:** 2013 y 2017 vienen incompletos. Hay coordenadas por defecto en 2011–2014 (delitos de
  otras ciudades): **esta base todavía las tiene**; se sacan recién en `05_panel.py`.

## `crimen_sin_coordenadas.parquet`
Delitos de comisarías de la capital sin coordenadas, con dirección, por si alguna vez se
geocodifican. **No se usa** (se decidió no geocodificar). Puede incluir delitos de comisarías
del interior mal clasificadas.

## `iptu/iptu_AAAA.parquet`
Un inmueble por fila (cada departamento, casa, local o terreno), un archivo por año 2011–2022.
- **Identificación:** `sql` (11 dígitos), `setor`, `quadra`, `lote`; `condominio`, `es_condominio`,
  `clave_condominio` (setor + quadra + nº de condominio = el edificio en el mapa de lotes).
- **Características:** `fraccion_ideal`, `area_terreno`, `area_construida`, `area_ocupada`,
  `anio_construccion`, `pavimentos`, `testada`, `tipo_uso`, `tipo_padrao`, `tipo_terreno`.
- **Valores fiscales:** `valor_m2_terreno`, `valor_m2_construccion`, `factor_obsolescencia`.

## `itbi_ventas.parquet`
Una guía de ITBI por fila (2006–2022; hay fechas de transacción desde 1994).
- **Venta:** `naturaleza` (tipo de transacción), `es_compraventa`, `valor_transaccion`,
  `fecha_transaccion`, `anio_transaccion`, `mes_transaccion`, `anio_pago`, `mes_pago`,
  `tipo_financiamiento`, `valor_financiado`, `valor_venal_ref`, `base_calculo`.
- **Inmueble:** `sql`, `setor`, `quadra`, `lote`, `area_construida`, `area_terreno`,
  `fraccion_ideal`, `desc_uso_iptu`, `desc_padrao_iptu`, `anio_construccion`, `precio_m2`.
- **Obra nueva:** `n_ventas_mismo_sql_anio`, `venta_en_lote_madre` (su `precio_m2` está vacío).
- **Ubicación:** `precision_ubicacion` (`condominio` / `lote` / `manzana` / `sin_ubicar`),
  `clave_condominio`, `x`, `y`, `id_celda`, `en_grilla`, `manzana_celdas_max`.

## `variables_geosampa.parquet`
Celda × año, medidas al 1 de enero: estaciones, corredores de colectivo, shoppings, parques,
favelas, ZEIS y ejes de estructuración. Se describen en `final/DICCIONARIO.md` (sección 6).

## `construccion_celda_anio.parquet`
Una fila por celda y año (2011–2022), del catastro del IPTU ubicado en la grilla (edificio → lote → manzana).
- `unidades`, `m2`, `unidades_edificios`: stock al 1 de enero (todas las unidades, m² construidos, unidades en condominio).
- `unidades_nuevas`, `m2_nuevos`, `unidades_nuevas_edificios`: aumento respecto del año anterior (bajas = 0; 2011 vacío).
- Ojo: en 2021 el catastro "pierde" unidades en más de la mitad de las celdas (cambio del registro). Las categorías de
  uso (`tipo_uso`) cambian de nombre en 2016: no usarlas para comparar años.

