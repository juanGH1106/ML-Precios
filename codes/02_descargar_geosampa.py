# =============================================================================
# 02_descargar_geosampa.py
# Descarga del servidor oficial de mapas de la Prefeitura de São Paulo (GeoSampa) dos capas:
#   * lote_cidadao  -> lotes fiscales (cada lote con su SQL = setor + quadra + lote), incluidos
#                      los lotes cancelados (sirven para ubicar ventas viejas)
#   * quadra_fiscal -> manzanas fiscales (respaldo si una venta no encuentra su lote)
# Fuente: servicio WFS oficial https://wfs.geosampa.prefeitura.sp.gov.br (solo datos geográficos).
#
# Cómo correrlo (desde la raíz del repo):   python codes/02_descargar_geosampa.py
# Resultado (fuera del proyecto, porque es grande):
#   data/raw/GeoSampa/lotes_fiscais.gpkg
#   data/raw/GeoSampa/quadras_fiscais.gpkg
# Si se corta a la mitad, se puede volver a correr: retoma desde las partes que faltan.
# =============================================================================

# --- Paso 0: librerías -------------------------------------------------------
import json
import time
import urllib.parse
import urllib.request
import ssl
from pathlib import Path
import pandas as pd
import geopandas as gpd
from comun import CRS_METROS, CARPETA_GEOSAMPA

# --- Paso 1: parámetros ------------------------------------------------------
SERVIDOR = "https://wfs.geosampa.prefeitura.sp.gov.br/geoserver/geoportal/wfs"
CARPETA_SALIDA = CARPETA_GEOSAMPA   # data/raw/GeoSampa
POR_PEDIDO = 30000            # el servidor entrega como máximo 30.000 registros por pedido
CAPAS = {
    # nombre en el servidor : (archivo final, columna para ordenar los registros)
    "geoportal:lote_cidadao": ("lotes_fiscais.gpkg", "cd_identificador"),
    "geoportal:quadra_fiscal": ("quadras_fiscais.gpkg", "cd_identificador"),
}

# Python en esta compu no reconoce los certificados de seguridad por sí solo (ver README);
# usamos los certificados de Windows a través de la librería "truststore", así la conexión
# sigue siendo segura (verificada).
try:
    import truststore
    contexto_ssl = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
except ImportError:
    contexto_ssl = ssl.create_default_context()


def pedir(parametros):
    """Hace un pedido al servidor y devuelve la respuesta. Si falla, reintenta hasta 5 veces."""
    url = SERVIDOR + "?" + urllib.parse.urlencode(parametros)
    for intento in range(5):
        try:
            with urllib.request.urlopen(url, context=contexto_ssl, timeout=300) as r:
                return r.read()
        except Exception as error:
            print(f"   error ({error}); reintento en 10 segundos...", flush=True)
            time.sleep(10)
    raise RuntimeError("El servidor no respondió después de 5 intentos")


def cantidad_total(capa):
    """Le pregunta al servidor cuántos registros tiene la capa."""
    xml = pedir({"service": "WFS", "version": "2.0.0", "request": "GetFeature",
                 "typeNames": capa, "resultType": "hits"}).decode("utf-8")
    return int(xml.split('numberMatched="')[1].split('"')[0])


if __name__ == "__main__":
    for capa, (archivo_final, orden) in CAPAS.items():
        nombre = capa.split(":")[1]
        carpeta_partes = CARPETA_SALIDA / f"partes_{nombre}"
        carpeta_partes.mkdir(parents=True, exist_ok=True)

        # --- Paso 2: bajar la capa por partes de 30.000 registros ------------
        total = cantidad_total(capa)
        n_partes = -(-total // POR_PEDIDO)          # división redondeando para arriba
        print(f"{nombre}: {total:,} registros en {n_partes} partes", flush=True)
        for i in range(n_partes):
            parte = carpeta_partes / f"parte_{i:03d}.geojson"
            if parte.exists():                       # ya bajada en una corrida anterior
                continue
            datos = pedir({
                "service": "WFS", "version": "2.0.0", "request": "GetFeature",
                "typeNames": capa, "outputFormat": "application/json",
                "srsName": f"EPSG:{CRS_METROS}",     # coordenadas en metros (UTM 23S)
                "count": POR_PEDIDO, "startIndex": i * POR_PEDIDO,
                "sortBy": orden,                     # orden fijo, así las partes no se pisan
            })
            json.loads(datos)                        # chequea que la respuesta sea un mapa válido
            parte.write_bytes(datos)
            print(f"   parte {i + 1}/{n_partes} lista", flush=True)

        # --- Paso 3: juntar todas las partes en un solo archivo --------------
        partes = [gpd.read_file(p) for p in sorted(carpeta_partes.glob("parte_*.geojson"))]
        capa_completa = gpd.GeoDataFrame(pd.concat(partes, ignore_index=True), crs=CRS_METROS)
        capa_completa = capa_completa.drop_duplicates(subset=["cd_identificador"])
        assert len(capa_completa) == total, f"Faltan registros: {len(capa_completa)} de {total}"
        capa_completa.to_file(CARPETA_SALIDA / archivo_final, driver="GPKG")
        print(f"   guardado {archivo_final}: {len(capa_completa):,} registros", flush=True)

        # --- Paso 4: borrar las partes (ya están en el archivo final) ---------
        for p in carpeta_partes.glob("parte_*.geojson"):
            p.unlink()
        carpeta_partes.rmdir()
    print("Listo.")
