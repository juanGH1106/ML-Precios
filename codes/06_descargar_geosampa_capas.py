# =============================================================================
# 06_descargar_geosampa_capas.py
# Descarga de GeoSampa (servidor oficial de mapas de la Prefeitura) las capas AUXILIARES que
# vamos a usar como variables explicativas: zonificación, favelas y vivienda precaria,
# transporte (metro, tren, colectivos), iluminación pública, equipamientos (escuelas, salud,
# policía, ferias, cultura, deporte, shoppings, parques) y límites policiales.
#
# Cómo correrlo (desde la raíz del repo):   python codes/06_descargar_geosampa_capas.py
# Resultado: data/raw/GeoSampa/capas/<capa>.gpkg  (no va a git)
# Si se corta, se puede volver a correr: saltea las capas que ya están.
#
# OJO: casi todas las capas son una FOTO DE HOY (2025–2026), no de 2011–2022. Las que tienen
# fecha (zonificación por ley, shoppings, parques, corredores, conjuntos habitacionales) sí
# permiten variar en el tiempo. Las estaciones de metro/tren NO tienen fecha de inauguración.
# =============================================================================

# --- Paso 0: librerías -------------------------------------------------------
import importlib.util
import json
from pathlib import Path
import pandas as pd
import geopandas as gpd
from comun import CRS_METROS, CARPETA_CAPAS

# Reusamos las funciones de descarga del script 02 (pedir al servidor y contar registros)
_spec = importlib.util.spec_from_file_location("descarga02", Path(__file__).parent / "02_descargar_geosampa.py")
descarga02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(descarga02)
pedir, cantidad_total = descarga02.pedir, descarga02.cantidad_total

# --- Paso 1: parámetros: qué capas bajar ----------------------------------------
CARPETA_SALIDA = CARPETA_CAPAS   # data/raw/GeoSampa/capas
POR_PEDIDO = 30000      # máximo que entrega el servidor por pedido

# Solo capas que CAMBIAN EN EL TIEMPO (tienen fecha o cambian por ley): el modelo usa efectos
# fijos de celda, así que lo que no cambia (escuelas, postes de luz, paradas...) no aporta.
# (Para bajar otras capas de GeoSampa, agregarlas acá: nombre en el servidor -> nombre del archivo.)
CAPAS = {
    # --- ZEIS y ejes: cambian con el Plan Director 2014 ---
    "zeis_revogada": "zeis_ley2004",
    "pde2014_v_zeis_04_map": "zeis1_pde2014",
    "pde2014_v_zeis_04a_map": "zeis2a5_pde2014",
    "pde2014_v_eetr_03_map": "ejes_estructuracion_pde2014",
    # --- Favelas (año de implantación) ---
    "habita2geosampa_habi_favela2geosampa": "favelas",
    # --- Transporte (fechas de estaciones en data/raw/inauguraciones_estaciones.csv) ---
    "estacao_metro": "estaciones_metro",
    "estacao_trem": "estaciones_tren",
    "corredor_onibus": "corredores_colectivo",        # año de apertura
    # --- Shoppings y parques (fecha de inauguración) ---
    "equipamento_shopping_center": "shoppings",
    "GEOSAMPA_cadparcs_parque_unidade_conservacao": "parques",
}


def bajar_pedazo(capa, inicio, orden):
    """Pide al servidor un pedazo de la capa, en coordenadas en metros."""
    parametros = {"service": "WFS", "version": "2.0.0", "request": "GetFeature",
                  "typeNames": capa, "outputFormat": "application/json",
                  "srsName": f"EPSG:{CRS_METROS}", "count": POR_PEDIDO}
    # Solo para capas grandes (por partes): desde qué registro y en qué orden.
    # (Algunas capas dan error si se pide "desde el registro 0" sin un orden, por eso en las
    # capas chicas no se manda.)
    if orden:
        parametros["sortBy"] = orden          # orden fijo, así los pedazos no se pisan
        parametros["startIndex"] = inicio
    return json.loads(pedir(parametros))


# --- Paso 2: bajar cada capa ---------------------------------------------------------
CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
for nombre_servidor, nombre in CAPAS.items():
    archivo = CARPETA_SALIDA / f"{nombre}.gpkg"
    if archivo.exists():
        print(f"{nombre}: ya estaba, la salteo")
        continue
    capa = f"geoportal:{nombre_servidor}"
    total = cantidad_total(capa)
    # Si la capa es grande hay que bajarla por partes, ordenada por su primer campo (un código)
    primero = bajar_pedazo(capa, 0, None) if total <= POR_PEDIDO else None
    if primero is not None:
        pedazos = [primero]
    else:
        muestra = json.loads(pedir({"service": "WFS", "version": "2.0.0", "request": "GetFeature",
                                    "typeNames": capa, "outputFormat": "application/json", "count": 1}))
        orden = list(muestra["features"][0]["properties"])[0]
        pedazos = [bajar_pedazo(capa, i, orden) for i in range(0, total, POR_PEDIDO)]
    features = [f for p in pedazos for f in p["features"]]
    if len(features) != total:
        raise RuntimeError(f"{nombre}: bajaron {len(features)} de {total} registros")
    g = gpd.GeoDataFrame.from_features(features, crs=CRS_METROS)
    g.to_file(archivo, driver="GPKG")
    print(f"{nombre}: {len(g):,} registros", flush=True)

print("Listo.")
