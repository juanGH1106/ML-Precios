# =============================================================================
# comun.py
# Definiciones que comparten TODOS los scripts del proyecto (rutas, grilla, proyección).
# No se corre solo: los otros scripts lo "importan" con  `from comun import ...`
# Si se cambia algo acá (por ejemplo el tamaño de la celda), cambia en todo el proyecto.
# =============================================================================
import os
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

# --- Tiempo (decidido 2026-12-08: semestres; el trimestre queda como robustez) -------------------
# Para cambiar de nivel: cambiar NIVEL acá y volver a correr 05, 09, 10 y 11.
# Para correr UN script en otro nivel sin tocar este archivo (ej. la versión trimestral de 15):
#   NIVEL_TP=trimestre python codes/15_errores_espaciales.py      (en la terminal de Mac o en Git Bash)
NIVEL = os.environ.get("NIVEL_TP", "semestre")   # "mes", "trimestre", "semestre" o "anio"
ANIO_INICIO, ANIO_FIN = 2011, 2022
ANIO_DUMMY = 2020                   # pandemia: este año lleva su propia dummy en los scatters y en los modelos
ANIO_GUARDADO = 2022                # la prueba final: no se usa ni en los scatters ni para elegir el modelo
MESES_POR_PERIODO = {"mes": 1, "trimestre": 3, "semestre": 6, "anio": 12}[NIVEL]
PERIODOS_POR_ANIO = 12 // MESES_POR_PERIODO
PANEL = DATA_PROCESSED / "final" / f"panel_{NIVEL}.parquet"          # la base final, ej. panel_semestre.parquet

# --- Diccionario ampliado del ITBI (2026-12-08) ---------------------------------------------------
# 38 variables por celda y período, además de los cruces transacción × inmueble y del precio. En el panel se llaman
# itbi_<nombre>_lag1 (miden el período ANTERIOR). Cómo se calcula cada una: 05_panel.py, Paso 5f.
DICCIONARIO_ITBI = {
    "Crédito": {"credito": "Ventas con crédito", "credito_alto": "Crédito de más del 80%", "mcmv": "Minha Casa Minha Vida",
                "share_credito": "% de ventas con crédito", "prestamo_precio": "Préstamo / precio"},
    "Precio": {"baratas": "Viviendas baratas", "caras": "Viviendas caras", "dispersion_precio": "Dispersión de precios",
               "bajo_oficial": "Ventas muy por debajo del valor oficial", "precio_vs_oficial": "Precio / valor oficial",
               "volumen": "Volumen pagado"},
    "Tipo de transacción": {"remates": "Remates", "ejecuciones": "Ejecuciones por deuda", "dacion": "Daciones en pago",
                            "permutas": "Permutas", "cesion": "Cesiones de derechos de compra",
                            "herencia_divorcio": "Herencias y divorcios", "empresas": "Empresas (capital, fusiones)",
                            "sentencias": "Sentencias judiciales", "otros_actos": "Otros actos onerosos"},
    "Tipo de inmueble": {"departamentos": "Departamentos", "casas": "Casas", "flats": "Flats", "locales": "Locales",
                         "oficinas": "Oficinas", "cocheras": "Cocheras", "terrenos": "Terrenos",
                         "industrias": "Industrias y depósitos", "obra_nueva": "Obra nueva"},
    "Tipo de vivienda": {"viv_chicas": "Viviendas chicas", "viv_grandes": "Viviendas grandes", "viv_nuevas": "Viviendas nuevas",
                         "viv_viejas": "Viviendas viejas", "viv_calidad_baja": "Viviendas de calidad baja",
                         "viv_calidad_alta": "Viviendas de calidad alta"},
    "Operación": {"contado": "Ventas al contado", "parte_inmueble": "Ventas de una parte del inmueble",
                  "reventa_rapida": "Reventas en menos de 2 años"},
}
ETIQUETAS_ITBI = {f"itbi_{v}_lag1": e for grupo in DICCIONARIO_ITBI.values() for v, e in grupo.items()}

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


def indice_periodo(anio, mes):
    """Numera los períodos de forma consecutiva: 0 = primer período de 2011, 1 = el siguiente, etc.
    Sirve para "mirar hacia atrás" restando 1, 2, 3... sin preocuparse por el cambio de año."""
    return (anio.astype(int) - ANIO_INICIO) * PERIODOS_POR_ANIO + (mes.astype(int) - 1) // MESES_POR_PERIODO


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


def clasificar_itbi(itbi):
    """Le agrega a cada transacción del ITBI su tipo de transacción y su tipo de inmueble.
    La usan 05_panel.py (variables de los modelos) y 10_scatter_por_tipo.py (gráficos).
    `itbi` necesita las columnas naturaleza, desc_uso_iptu, es_compraventa y venta_en_lote_madre."""
    naturaleza = itbi["naturaleza"].fillna("")
    uso = itbi["desc_uso_iptu"].fillna("").str.strip()
    # Tipo de transacción (por el texto, porque un mismo número de código se usa para cosas distintas)
    itbi["tipo_transaccion"] = np.select(
        [itbi["es_compraventa"],
         naturaleza.str.contains(r"Arrematação \(em leilão"),                          # remate judicial o extrajudicial
         naturaleza.str.contains("inadimplemento|vinculada a processo de execução"),   # el acreedor se queda el inmueble
         naturaleza.str.contains("Dação em pagamento|Permuta por")],                   # se paga con un inmueble
        ["Compraventa", "Remate", "Ejecución por deuda", "Dación o permuta"], default="Otras")
    # Tipo de inmueble. "Obra nueva" va primero: son departamentos nuevos vendidos con el SQL del terreno
    # (lote madre), así que el IPTU todavía los llama "terreno", "casa", etc.
    itbi["tipo_inmueble"] = np.select(
        [itbi["venta_en_lote_madre"],
         uso.str.match("APARTAMENTO|RESID|CORTI|FLAT RESID|PRÉDIO DE APARTAMENTO"),
         uso.str.match("GARAGEM"),
         uso.str.match("TERRENO")],
        ["Obra nueva", "Vivienda", "Cochera", "Terreno"], default="Comercial y otros")
    es_comercio = uso.str.match("LOJA|ESCRITÓRIO|PRÉDIO DE ESCRITÓRIO|FLAT DE USO COMERCIAL|HOTEL|POSTO DE SERVIÇO|PRÉDIO COM USO MISTO")
    itbi["inmueble_4"] = np.select(
        [itbi["tipo_inmueble"].isin(["Vivienda", "Terreno"]), (itbi["tipo_inmueble"] == "Comercial y otros") & es_comercio],
        [itbi["tipo_inmueble"], "Comercio"], default="Otro")   # otro: cocheras, industrias, depósitos, obra nueva, etc.
    # Categorías de los modelos (decidido 2026-12-08): remates y ejecuciones juntos; terrenos y obra nueva en
    # "otro" (un edificio nuevo genera cientos de ventas juntas y taparía al resto de las viviendas)
    itbi["transaccion_modelo"] = itbi["tipo_transaccion"].replace({
        "Remate": "Remate o ejecución", "Ejecución por deuda": "Remate o ejecución", "Dación o permuta": "Otras"})
    itbi["inmueble_modelo"] = itbi["inmueble_4"].replace({"Terreno": "Otro"})
    return itbi


def sacar_efecto_fijo(valores, celda, anio, periodo=None):
    """A cada valor le resta el promedio de su celda (efecto fijo clásico, "within") y el efecto de la dummy de 2020.
    Si se pasa el período, en lugar de la dummy le resta el promedio de toda la ciudad en cada período."""
    desvio = valores - valores.groupby(celda).transform("mean")
    if periodo is not None:                 # vale porque todas las celdas tienen los mismos períodos
        return desvio - desvio.groupby(periodo).transform("mean")
    dummy = (anio == ANIO_DUMMY).astype(float)
    dummy = dummy - dummy.groupby(celda).transform("mean")
    return desvio - dummy * (desvio * dummy).sum() / (dummy * dummy).sum()      # lo que no explica la dummy (FWL)


def relacion(y, x, celda):
    """Pendiente de y contra x, su error estándar (agrupado por celda) y la correlación."""
    pendiente = (x * y).sum() / (x * x).sum()
    residuo = y - pendiente * x
    error = np.sqrt(((x * residuo).groupby(celda).sum() ** 2).sum()) / (x * x).sum()
    return pendiente, error, np.corrcoef(x, y)[0, 1]
