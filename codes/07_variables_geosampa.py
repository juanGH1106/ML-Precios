# =============================================================================
# 07_variables_geosampa.py
# Convierte las capas de GeoSampa que CAMBIAN EN EL TIEMPO en variables por celda y año.
# Como el modelo va a tener EFECTOS FIJOS DE CELDA, las características que no cambian
# (escuelas, postes de luz, paradas...) quedan absorbidas por el efecto fijo: no se usan.
#
# Variables (todas medidas al 1 de ENERO de cada año, para no "mirar el futuro"):
#   * Estaciones de metro y tren: distancia a la más cercana abierta, cantidad en la celda,
#     y si abrió una estación cerca en el último año.
#   * Corredores de colectivo en operación: distancia al más cercano.
#   * Shoppings y parques existentes; favelas existentes (área y cantidad de viviendas).
#   * ZEIS (zonas de vivienda social) y ejes de transformación: cambian con el Plan Director
#     2014 (rige desde el 1/1/2015).
# Se deja afuera la zonificación general: su cambio de 2017 es en buena parte artificial
# (las dos leyes usan categorías distintas). Ver data/A_DISCUTIR.md.
#
# Cómo correrlo (desde la raíz del repo):   python codes/07_variables_geosampa.py
# Antes: 00_grilla.py y 06_descargar_geosampa_capas.py
# Entrada extra: data/raw/inauguraciones_estaciones.csv (fechas de apertura armadas a mano;
#                las estaciones que no están se asumen abiertas antes de 2011)
# Resultado: data/processed/variables_geosampa.parquet  (una fila por celda × año, 2011–2022)
# =============================================================================

# --- Paso 0: librerías -------------------------------------------------------
import re
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import pyogrio
from scipy.spatial import cKDTree            # para buscar "el más cercano" rápido
from comun import DATA_PROCESSED, DATA_RAW, GRILLA, CARPETA_CAPAS, TAMANIO_CELDA, coordenadas_a_celda, id_celda

# --- Paso 1: parámetros ------------------------------------------------------
ANIOS = range(2011, 2023)
ANIO_PDE = 2015          # Plan Director aprobado en jul-2014 -> rige al 1/1/2015
AREA_CELDA = TAMANIO_CELDA ** 2


def leer(nombre):
    return pyogrio.read_dataframe(CARPETA_CAPAS / f"{nombre}.gpkg")


def anio_de_texto(serie):
    """Saca un año de 4 dígitos de un texto ('2009', '2005/11/30'). Si no hay, vacío."""
    return pd.to_numeric(serie.astype(str).str.extract(r"((?:19|20)\d{2})")[0], errors="coerce")


def normalizar(texto):
    """Mayúsculas y sin acentos, para comparar nombres de estaciones."""
    t = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return re.sub(r"\s*-\s*", "-", t.upper().strip())


# --- Paso 2: la grilla y los centros de las celdas --------------------------------
print("Paso 2: grilla...", flush=True)
grilla = pyogrio.read_dataframe(GRILLA, columns=["id_celda", "col", "fila"])
centros = np.column_stack([(grilla["col"] + 0.5) * TAMANIO_CELDA, (grilla["fila"] + 0.5) * TAMANIO_CELDA])
puntos_centro = gpd.GeoSeries(gpd.points_from_xy(centros[:, 0], centros[:, 1]), crs=grilla.crs)


def contar_puntos(g, peso=None):
    """Cuenta cuántos elementos de la capa caen en cada celda (o suma la columna `peso`)."""
    if len(g) == 0:
        return np.zeros(len(grilla))
    p = g.geometry.representative_point()
    col, fila = coordenadas_a_celda(p.x.values, p.y.values)
    ids = id_celda(col, fila)
    if peso is None:
        valores = pd.Series(np.ones(len(g)), index=ids)
    else:
        valores = pd.Series(pd.to_numeric(g[peso], errors="coerce").fillna(0).values, index=ids)
    return grilla["id_celda"].map(valores.groupby(level=0).sum()).fillna(0).values


def share_area(g):
    """Proporción del área de cada celda cubierta por los polígonos (0 a 1).
    Se cruza polígono por polígono con la grilla (sin unirlos antes: así usa poca memoria).
    Si dos polígonos se superponen, el área podría contarse dos veces: por eso el tope en 1."""
    if len(g) == 0:
        return np.zeros(len(grilla))
    g = gpd.GeoDataFrame(geometry=g.geometry.make_valid().values, crs=grilla.crs)
    inter = gpd.overlay(grilla[["id_celda", "geometry"]], g, how="intersection", keep_geom_type=True)
    area = inter.geometry.area.groupby(inter["id_celda"].values).sum()
    return (grilla["id_celda"].map(area).fillna(0) / AREA_CELDA).clip(0, 1).values


def distancia_minima(g):
    """Distancia (m) del centro de cada celda al punto más cercano de la capa."""
    if len(g) == 0:
        return np.full(len(grilla), np.nan)
    p = g.geometry.representative_point()
    return cKDTree(np.column_stack([p.x, p.y])).query(centros)[0]


# --- Paso 3: preparar las capas con su fecha -----------------------------------------
print("Paso 3: capas y fechas...", flush=True)
# 3a. Estaciones (fecha de la tabla armada a mano; las que no están, abiertas antes de 2011)
est = pd.concat([leer("estaciones_metro"), leer("estaciones_tren")], ignore_index=True)
est = gpd.GeoDataFrame(est, geometry="geometry", crs=grilla.crs)
est["clave"] = est["nm_estacao_metro_trem"].map(normalizar) + "|" + est["nm_linha_metro_trem"].map(normalizar)
fechas = pd.read_csv(DATA_RAW / "inauguraciones_estaciones.csv")
fechas["clave"] = fechas["estacion"].map(normalizar) + "|" + fechas["linea_geosampa"].map(normalizar)
faltan = set(fechas["clave"]) - set(est["clave"])
if faltan:
    print(f"   OJO: estaciones de la tabla que no están en el mapa: {sorted(faltan)}")
est["apertura"] = pd.to_datetime(est["clave"].map(fechas.set_index("clave")["fecha_inauguracion"])
                                 .fillna("1900-01-01"))

# 3b. Corredores de colectivo en operación, con su año
corr = leer("corredores_colectivo")
corr = corr[corr["dc_tipo_status_corredor_onibus"].astype(str).str.startswith("Em Opera")].copy()
corr["anio_apertura"] = anio_de_texto(corr["an_corredor"]).fillna(1900)

# 3c. Shoppings y parques (solo los que existen) con año de inauguración; sin año -> antes de 2011
shop = leer("shoppings")
shop["anio_apertura"] = anio_de_texto(shop["dt_inauguracao"]).fillna(1900)
parq = leer("parques")
parq = parq[~parq["tx_situacao"].astype(str).str.startswith(("Proposto", "Implanta"))].copy()
parq["anio_apertura"] = anio_de_texto(parq["tx_data_inauguracao"]).fillna(1900)

# 3d. Favelas con año de implantación (sin dato o 0 -> antes de 2011)
fav = leer("favelas")
fav["anio_apertura"] = anio_de_texto(fav["anoimplant"]).fillna(1900)

# 3e. ZEIS (ley 2004 hasta 2014; Plan Director desde 2015) y ejes (desde 2015): se calculan una vez
print("   ZEIS y ejes...", flush=True)
zeis_2004 = share_area(leer("zeis_ley2004"))
zeis_pde = share_area(pd.concat([leer("zeis1_pde2014"), leer("zeis2a5_pde2014")], ignore_index=True))
ejes = share_area(leer("ejes_estructuracion_pde2014"))

# --- Paso 4: calcular año por año ----------------------------------------------------
# Para no repetir cálculos: si el conjunto de elementos no cambió respecto del año anterior,
# se reusa el resultado (guardado en "memoria" según cuántos elementos hay).
memoria = {}


def calcular(nombre, capa, funcion):
    clave = (nombre, len(capa))
    if clave not in memoria:
        memoria[clave] = funcion(capa)
    return memoria[clave]


print("Paso 4: variables por año...", flush=True)
tablas = []
for anio in ANIOS:
    inicio = pd.Timestamp(f"{anio}-01-01")
    v = pd.DataFrame({"id_celda": grilla["id_celda"], "anio": anio})
    abiertas = est[est["apertura"] < inicio]
    v["dist_estacion_m"] = calcular("dist_est", abiertas, distancia_minima)
    v["n_estaciones"] = calcular("n_est", abiertas, contar_puntos)
    # ¿Abrió una estación a menos de 1 km durante el año anterior?
    nuevas = est[(est["apertura"] >= inicio - pd.DateOffset(years=1)) & (est["apertura"] < inicio)]
    v["estacion_nueva_1km_ult_anio"] = calcular("nueva", nuevas, distancia_minima) <= 1000
    c = corr[corr["anio_apertura"] < anio]
    v["dist_corredor_colectivo_m"] = calcular(
        "corr", c, lambda x: puntos_centro.distance(x.geometry.union_all()).values)
    v["n_shoppings"] = calcular("shop", shop[shop["anio_apertura"] < anio], contar_puntos)
    v["share_parques"] = calcular("parq", parq[parq["anio_apertura"] < anio], share_area)
    f = fav[fav["anio_apertura"] < anio]
    v["share_favelas"] = calcular("fav", f, share_area)
    v["n_domicilios_favela"] = calcular("fav_dom", f, lambda x: contar_puntos(x, peso="tot_domicilio"))
    v["share_zeis"] = zeis_pde if anio >= ANIO_PDE else zeis_2004
    v["share_eje_estructuracion"] = ejes if anio >= ANIO_PDE else 0.0
    tablas.append(v)
    print(f"   {anio}: {len(abiertas)} estaciones abiertas, {len(nuevas)} nuevas en el año anterior", flush=True)

# --- Paso 5: guardar ------------------------------------------------------------------
variables = pd.concat(tablas, ignore_index=True)
variables.to_parquet(DATA_PROCESSED / "variables_geosampa.parquet", index=False)
print(f"Guardado: variables_geosampa.parquet · {len(variables):,} filas")

# ¿Cuántas celdas CAMBIAN en el tiempo en cada variable? (con efectos fijos, solo eso aporta)
cambia = variables.groupby("id_celda").agg(lambda s: s.nunique() > 1).drop(columns="anio")
print("Celdas con algún cambio entre 2011 y 2022:")
print(cambia.sum().to_string())
