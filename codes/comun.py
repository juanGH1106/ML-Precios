# =============================================================================
# comun.py
# Definiciones que comparten TODOS los scripts del proyecto (rutas, grilla, proyección).
# No se corre solo: los otros scripts lo "importan" con  `from comun import ...`
# Si se cambia algo acá (por ejemplo el tamaño de la celda), cambia en todo el proyecto.
# =============================================================================
from pathlib import Path
import numpy as np
import pandas as pd

# --- Rutas (carpetas) del proyecto -------------------------------------------
# Todas salen de la ubicación de este archivo, así que funcionan en cualquier compu
# (Windows o Mac) sin tocar nada, siempre que los datos estén dentro del proyecto.
CARPETA_PROYECTO = Path(__file__).resolve().parents[1]   # la raíz del repo
DATA_RAW = CARPETA_PROYECTO / "data" / "raw"             # datos crudos (ver data/raw/README.md)
DATA_INTERIM = CARPETA_PROYECTO / "data" / "interim"     # archivos intermedios (se pueden borrar)
DATA_PROCESSED = CARPETA_PROYECTO / "data" / "processed" # bases limpias, listas para usar
LIMITE_MUNICIPIO = DATA_RAW / "limites" / "municipio_sp_ibge.geojson"   # borde oficial de SP (IBGE)
GRILLA = DATA_PROCESSED / "grilla_200m.gpkg"
FIGURAS = CARPETA_PROYECTO / "Presentacion" / "nueva" / "figuras"   # gráficos para la presentación

# --- Datos crudos grandes (no van a git: se bajan aparte, ver data/raw/README.md) ---
CARPETA_SPSAFE = DATA_RAW / "SPSafe" / "csv"             # SPSafe_AAAA.csv (2003–2022)
CARPETA_ITBI = DATA_RAW / "ITBI"                         # guías de ITBI pagas: un Excel por año
CARPETA_GEOSAMPA = DATA_RAW / "GeoSampa"                 # lotes y manzanas fiscales (.gpkg)
CARPETA_IPTU_ZIPS = CARPETA_GEOSAMPA / "IPTU"            # IPTU_AAAA.zip (2011–2022), bajados a mano
CARPETA_CAPAS = CARPETA_GEOSAMPA / "capas"               # capas auxiliares de GeoSampa (.gpkg)

# --- Parámetros de la grilla ---------------------------------------------------
TAMANIO_CELDA = 200   # metros de lado (~1/8 de milla, como McMillen, Sarmiento-Barbieri y Singh 2019)
CRS_LATLON = 4326     # coordenadas "comunes" de GPS (latitud / longitud)
CRS_METROS = 31983    # SIRGAS 2000 / UTM 23S: proyección oficial para São Paulo, mide en metros


def coordenadas_a_celda(x, y):
    """Dada una coordenada en metros (x, y), devuelve la columna y la fila de la grilla.
    Es dividir por 200 y redondear hacia abajo: así cada punto cae siempre en la misma celda."""
    col = np.floor(np.asarray(x) / TAMANIO_CELDA).astype("int64")
    fila = np.floor(np.asarray(y) / TAMANIO_CELDA).astype("int64")
    return col, fila


def id_celda(col, fila):
    """Arma el identificador de texto de cada celda, por ejemplo 'c1645_f36945'."""
    col = np.asarray(col).astype(str)
    fila = np.asarray(fila).astype(str)
    return np.char.add(np.char.add(np.char.add("c", col), "_f"), fila)


def coordenadas_por_defecto(crimen, min_delitos_punto=100, min_share_calles=0.4):
    """Marca (True) los delitos que hay que SACAR por estar en COORDENADAS POR DEFECTO
    (ver data/A_DISCUTIR.md, "puntos basura"). La usan 05_panel.py y 08_mapas_calor.py.

    En 2011–2014 hay unos pocos puntos exactos donde caen cientos o miles de delitos con
    direcciones de calles DISTINTAS: no es un lugar real, es una coordenada que se puso por
    defecto. Casi todos son delitos de comisarías de OTRAS CIUDADES del estado (ej. "03º D.P.
    JUNDIAI"), que quedaron dentro de SP por error.
    Regla: un punto es "por defecto" si tiene 100 o más delitos y al menos 40% de calles distintas.
    Además se sacan TODOS los delitos de las comisarías del interior (las que tienen la mayoría de
    sus delitos en esos puntos): los que no están en el punto también son de otra ciudad.

    `crimen` necesita las columnas anio, lat, lon, logradouro y delegacia_circunscricao.
    Devuelve: (marca de cada fila, cantidad de puntos por defecto, cantidad de comisarías del interior).
    """
    por_punto = crimen.groupby(["lat", "lon"]).agg(n=("anio", "size"), calles=("logradouro", "nunique"))
    puntos_defecto = por_punto[(por_punto["n"] >= min_delitos_punto)
                               & (por_punto["calles"] / por_punto["n"] >= min_share_calles)].index
    en_punto_defecto = crimen.set_index(["lat", "lon"]).index.isin(puntos_defecto)
    share_defecto = pd.Series(en_punto_defecto, index=crimen.index).groupby(
        crimen["delegacia_circunscricao"]).mean()
    delegacias_interior = share_defecto[share_defecto >= 0.5].index
    de_interior = crimen["delegacia_circunscricao"].isin(delegacias_interior).to_numpy()
    return en_punto_defecto | de_interior, len(puntos_defecto), len(delegacias_interior)


def sacar_efecto_fijo(valores, celda, trimestre=None):
    """A cada valor le resta el promedio de su celda (efecto fijo clásico, "within").
    Si se pasa el trimestre, también le resta el promedio de toda la ciudad en ese trimestre."""
    desvio = valores - valores.groupby(celda).transform("mean")
    if trimestre is not None:               # vale porque todas las celdas tienen los mismos trimestres
        desvio = desvio - desvio.groupby(trimestre).transform("mean")
    return desvio


def relacion(y, x, celda):
    """Pendiente de y contra x, su error estándar (agrupado por celda) y la correlación."""
    pendiente = (x * y).sum() / (x * x).sum()
    residuo = y - pendiente * x
    error = np.sqrt(((x * residuo).groupby(celda).sum() ** 2).sum()) / (x * x).sum()
    return pendiente, error, np.corrcoef(x, y)[0, 1]
