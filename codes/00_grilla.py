# =============================================================================
# 00_grilla.py
# Arma la grilla de celdas de 200 x 200 metros que cubre el municipio de São Paulo.
# Todas las bases (crimen, ITBI, IPTU, OSM) se van a ubicar en estas celdas.
#
# Cómo correrlo (desde la raíz del repo):   python codes/00_grilla.py
# Resultado: data/processed/grilla_200m.gpkg  (se puede abrir en QGIS)
# =============================================================================

# --- Paso 0: cargar las librerías (herramientas) que vamos a usar -----------
import numpy as np                # para cálculos numéricos
import geopandas as gpd           # para trabajar con mapas (tablas con geometría)
from shapely.geometry import box  # para dibujar cuadrados
# Rutas y parámetros comunes a todo el proyecto (están en codes/comun.py)
from comun import LIMITE_MUNICIPIO, GRILLA, TAMANIO_CELDA, CRS_METROS, CRS_LATLON, id_celda

# --- Paso 1: leer el borde del municipio y pasarlo a metros -------------------
municipio = gpd.read_file(LIMITE_MUNICIPIO).to_crs(CRS_METROS)
borde = municipio.geometry.iloc[0]
print("Área del municipio (km2):", round(borde.area / 1e6, 1))

# --- Paso 2: armar todas las celdas del rectángulo que contiene al municipio --
# La grilla está "anclada" a múltiplos de 200 m, así cualquier punto
# cae siempre en la misma celda (no depende de dónde empieza el mapa).
xmin, ymin, xmax, ymax = borde.bounds
cols = np.arange(np.floor(xmin / TAMANIO_CELDA), np.ceil(xmax / TAMANIO_CELDA)).astype("int64")
filas = np.arange(np.floor(ymin / TAMANIO_CELDA), np.ceil(ymax / TAMANIO_CELDA)).astype("int64")
cc, ff = np.meshgrid(cols, filas)          # todas las combinaciones columna x fila
cc, ff = cc.ravel(), ff.ravel()
cuadrados = [box(c * TAMANIO_CELDA, f * TAMANIO_CELDA, (c + 1) * TAMANIO_CELDA, (f + 1) * TAMANIO_CELDA)
             for c, f in zip(cc, ff)]
grilla = gpd.GeoDataFrame({"col": cc, "fila": ff}, geometry=cuadrados, crs=CRS_METROS)

# --- Paso 3: quedarnos solo con las celdas que tocan el municipio -------------
grilla = grilla[grilla.intersects(borde)].copy()

# --- Paso 4: agregar datos útiles de cada celda -------------------------------
grilla["id_celda"] = id_celda(grilla["col"], grilla["fila"])
# Qué parte de la celda está dentro del municipio (las del borde quedan "cortadas").
# Sirve después, por ejemplo, para tener en cuenta que las celdas de borde son más chicas.
grilla["share_dentro_municipio"] = (grilla.intersection(borde).area / TAMANIO_CELDA**2).round(4)
centro = grilla.geometry.centroid.to_crs(CRS_LATLON)   # centro de la celda en lat/long
grilla["lon_centro"], grilla["lat_centro"] = centro.x.round(6), centro.y.round(6)

# --- Paso 5: guardar ----------------------------------------------------------
GRILLA.parent.mkdir(parents=True, exist_ok=True)
grilla[["id_celda", "col", "fila", "share_dentro_municipio", "lat_centro", "lon_centro", "geometry"]] \
    .to_file(GRILLA, driver="GPKG")
print(f"Grilla guardada: {len(grilla):,} celdas de {TAMANIO_CELDA} m en {GRILLA}")
