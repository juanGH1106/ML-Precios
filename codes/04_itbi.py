# =============================================================================
# 04_itbi.py
# Limpia las ventas de inmuebles del ITBI (impuesto a la transmisión de inmuebles) de
# São Paulo, 2006–2022, y ubica cada venta en una celda de la grilla de 200 m.
#
# Cómo correrlo (desde la raíz del repo):   python codes/04_itbi.py
# Antes hay que haber corrido: 00_grilla.py, 02_descargar_geosampa.py y 03_iptu.py
#
# Datos de entrada:
#   data/raw/ITBI/*.xlsx                             -> ITBI, un Excel por año, una hoja por mes
#   data/raw/GeoSampa/*.gpkg                         -> mapas de lotes y manzanas fiscales
#   data/processed/iptu/iptu_AAAA.parquet            -> IPTU limpio (de 03_iptu.py)
# Resultados:
#   data/processed/itbi_ventas.parquet        -> BASE PRINCIPAL: una venta por fila, con celda
#   data/processed/itbi_cobertura_por_anio.csv -> cuántas ventas se ubican y con qué precisión
#   data/processed/itbi_ventas_por_celda.csv   -> cuántas ventas hay por celda según el período
#                                                (para decidir el pendiente 6 de A_DISCUTIR)
#   data/interim/  -> archivos intermedios para no repetir pasos lentos (se pueden borrar)
#
# Cómo se ubica cada venta (de más precisa a menos precisa):
#   1. "condominio": es un departamento/unidad de un edificio. El IPTU dice a qué edificio
#      pertenece y el edificio está en el mapa de lotes (un polígono por edificio).
#   2. "lote": casa, terreno o local que tiene su propio lote en el mapa.
#   3. "manzana": no se encontró ni edificio ni lote; se usa la manzana fiscal (setor + quadra).
#   4. "sin_ubicar": no se encontró nada.
# El punto que se usa es un punto interior del polígono (siempre cae adentro, incluso si
# el polígono tiene forma rara).
# =============================================================================

# --- Paso 0: librerías -------------------------------------------------------
import re
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import pyogrio
from comun import (DATA_INTERIM, DATA_PROCESSED, GRILLA, CRS_METROS, CARPETA_ITBI, CARPETA_GEOSAMPA,
                   coordenadas_a_celda, id_celda)

# --- Paso 1: parámetros ------------------------------------------------------
ARCHIVO_LOTES = CARPETA_GEOSAMPA / "lotes_fiscais.gpkg"
ARCHIVO_QUADRAS = CARPETA_GEOSAMPA / "quadras_fiscais.gpkg"
CARPETA_IPTU = DATA_PROCESSED / "iptu"
ANIOS_PANEL = range(2011, 2023)      # período del proyecto (para medir ventas por celda)

# Columnas del Excel, POR POSICIÓN (desde 2019 la columna 26 está mal nombrada "ACC")
COLUMNAS_ITBI = [
    "sql_original", "logradouro", "numero", "complemento", "bairro", "referencia", "cep",
    "naturaleza", "valor_transaccion", "fecha_transaccion", "valor_venal_ref",
    "proporcion_transmitida", "valor_venal_ref_prop", "base_calculo", "tipo_financiamiento",
    "valor_financiado", "cartorio", "matricula", "situacion_sql", "area_terreno", "testada",
    "fraccion_ideal", "area_construida", "uso_iptu", "desc_uso_iptu", "padrao_iptu",
    "desc_padrao_iptu", "anio_construccion",
]
NUMERICAS = ["valor_transaccion", "valor_venal_ref", "proporcion_transmitida",
             "valor_venal_ref_prop", "base_calculo", "valor_financiado", "area_terreno",
             "testada", "fraccion_ideal", "area_construida", "uso_iptu", "padrao_iptu",
             "anio_construccion"]
MESES = {"JAN": 1, "FEV": 2, "MAR": 3, "ABR": 4, "MAI": 5, "JUN": 6,
         "JUL": 7, "AGO": 8, "SET": 9, "OUT": 10, "NOV": 11, "DEZ": 12}

DATA_INTERIM.mkdir(parents=True, exist_ok=True)


# --- Paso 2: leer las planillas del ITBI --------------------------------------
def leer_itbi():
    """Lee todas las hojas de meses de todos los Excel y las junta en una tabla."""
    partes = []
    for archivo in sorted(CARPETA_ITBI.glob("*.xlsx")):
        libro = pd.ExcelFile(archivo, engine="calamine")      # "calamine" lee Excel mucho más rápido
        hojas = [h for h in libro.sheet_names if re.fullmatch(r"[A-Z]{3}-\d{4}", h.strip())]
        print(f"   {archivo.name}: {len(hojas)} hojas de meses", flush=True)
        for hoja in hojas:
            df = libro.parse(hoja, header=0, dtype=object)
            if df.shape[1] < len(COLUMNAS_ITBI):
                raise ValueError(f"{archivo.name} / {hoja}: tiene {df.shape[1]} columnas")
            df = df.iloc[:, :len(COLUMNAS_ITBI)]              # nos quedamos con las 28 columnas
            df.columns = COLUMNAS_ITBI
            mes_txt, anio_txt = hoja.strip().split("-")
            df["anio_pago"] = int(anio_txt)                    # la hoja = mes en que se pagó el impuesto
            df["mes_pago"] = MESES[mes_txt]
            df["archivo"] = archivo.name
            partes.append(df.astype({c: "string" for c in df.columns
                                     if c not in NUMERICAS + ["fecha_transaccion", "anio_pago", "mes_pago"]}))
    return pd.concat(partes, ignore_index=True)


archivo_leido = DATA_INTERIM / "itbi_leido.parquet"
if archivo_leido.exists():
    print("Paso 2: ITBI ya leído antes (borrar data/interim/itbi_leido.parquet para releer)")
    itbi = pd.read_parquet(archivo_leido)
else:
    print("Paso 2: leyendo los Excel del ITBI...", flush=True)
    itbi = leer_itbi()
    # Números y fechas: lo que no se puede convertir queda vacío
    for c in NUMERICAS:
        itbi[c] = pd.to_numeric(itbi[c], errors="coerce")
    itbi["fecha_transaccion"] = pd.to_datetime(itbi["fecha_transaccion"], errors="coerce", dayfirst=True)
    itbi.to_parquet(archivo_leido, index=False)
print(f"   {len(itbi):,} filas leídas")

# --- Paso 3: limpiar ----------------------------------------------------------
print("Paso 3: limpiando...", flush=True)
n_inicial = len(itbi)
# SQL: solo dígitos, completado con ceros a 11 (el Excel lo guarda como número y pierde los ceros)
itbi["sql"] = itbi["sql_original"].str.replace(r"\.0$", "", regex=True).str.replace(r"\D", "", regex=True)
sin_sql = itbi["sql"].isna() | (itbi["sql"].str.len() == 0) | (itbi["sql"].str.len() > 11)
print(f"   filas sin SQL válido (se descartan): {int(sin_sql.sum()):,}")
itbi = itbi[~sin_sql].copy()
itbi["sql"] = itbi["sql"].str.zfill(11)
itbi["setor"] = itbi["sql"].str[0:3]
itbi["quadra"] = itbi["sql"].str[3:6]
itbi["lote"] = itbi["sql"].str[6:10]

# Tipo de transacción: "1.Compra e venda" es la principal; el resto (herencias, donaciones...)
itbi["es_compraventa"] = itbi["naturaleza"].str.startswith("1.").fillna(False)
# Precio por m2 construido (solo si hay área)
itbi["precio_m2"] = itbi["valor_transaccion"] / itbi["area_construida"].where(itbi["area_construida"] > 0)
# Fecha de la transacción (puede ser de años anteriores al pago)
itbi["anio_transaccion"] = itbi["fecha_transaccion"].dt.year.astype("Int16")
itbi["mes_transaccion"] = itbi["fecha_transaccion"].dt.month.astype("Int8")

# Ventas "en lote madre" (sobre todo desde 2019): departamentos nuevos (en pozo / lanzamientos)
# que se registran con el SQL del TERRENO original, no con el de cada departamento. Se ven como
# muchas ventas del mismo SQL en el mismo año, con el área del terreno grande. No se borran:
# se marcan, porque (1) su área no es la del departamento -> el precio por m2 está mal, y
# (2) son mercado primario (obra nueva), una señal distinta a la reventa.
MIN_VENTAS_LOTE_MADRE = 10     # umbral: 10 o más ventas del mismo SQL en el mismo año
anio_ref = itbi["anio_transaccion"].fillna(itbi["anio_pago"])
itbi["n_ventas_mismo_sql_anio"] = itbi.groupby(["sql", anio_ref])["sql"].transform("size")
itbi["venta_en_lote_madre"] = itbi["n_ventas_mismo_sql_anio"] >= MIN_VENTAS_LOTE_MADRE
# En esas ventas el precio por m2 no sirve
itbi.loc[itbi["venta_en_lote_madre"], "precio_m2"] = np.nan

# --- Paso 4: puntos de lotes, edificios y manzanas -------------------------------
def puntos_lotes():
    """Un punto interior por lote y por edificio (condominio), leyendo el mapa por partes."""
    archivo = DATA_INTERIM / "lotes_puntos.parquet"
    if archivo.exists():
        return pd.read_parquet(archivo)
    print("   calculando puntos de lotes (una sola vez, tarda)...", flush=True)
    total = pyogrio.read_info(ARCHIVO_LOTES)["features"]
    partes, paso = [], 200_000
    for inicio in range(0, total, paso):
        g = pyogrio.read_dataframe(ARCHIVO_LOTES, skip_features=inicio, max_features=paso,
                                   columns=["cd_setor_fiscal", "cd_quadra_fiscal", "cd_condominio",
                                            "cd_lote", "tx_situ_lote"])
        p = g.geometry.representative_point()
        partes.append(pd.DataFrame({
            "setor": g["cd_setor_fiscal"], "quadra": g["cd_quadra_fiscal"],
            "condominio": g["cd_condominio"], "lote": g["cd_lote"],
            "situacion": g["tx_situ_lote"], "x": p.x.values, "y": p.y.values}))
    lotes = pd.concat(partes, ignore_index=True)
    lotes.to_parquet(archivo, index=False)
    return lotes


def puntos_manzanas():
    """Un punto interior por manzana (setor + quadra). Si la manzana tiene varias partes
    (subquadras), se juntan primero. También medimos si la manzana toca más de una celda."""
    archivo = DATA_INTERIM / "manzanas_puntos.parquet"
    if archivo.exists():
        return pd.read_parquet(archivo)
    print("   calculando puntos de manzanas (una sola vez)...", flush=True)
    g = pyogrio.read_dataframe(ARCHIVO_QUADRAS, columns=["cd_setor_fiscal", "cd_quadra_fiscal"])
    g["clave_manzana"] = g["cd_setor_fiscal"] + g["cd_quadra_fiscal"]
    g = g.dissolve(by="clave_manzana").reset_index()
    p = g.geometry.representative_point()
    b = g.geometry.bounds
    c0, f0 = coordenadas_a_celda(b["minx"], b["miny"])
    c1, f1 = coordenadas_a_celda(b["maxx"], b["maxy"])
    manzanas = pd.DataFrame({
        "clave_manzana": g["clave_manzana"], "x": p.x.values, "y": p.y.values,
        # máximo de celdas que puede tocar (por el rectángulo que la contiene)
        "manzana_celdas_max": (c1 - c0 + 1) * (f1 - f0 + 1)})
    manzanas.to_parquet(archivo, index=False)
    return manzanas


print("Paso 4: puntos de lotes, edificios y manzanas...", flush=True)
lotes = puntos_lotes()
# Ordenamos para que, si una clave aparece repetida, gane el lote ACTIVO
lotes["orden"] = lotes["situacion"].map({"ATIVO": 0, "CANCELADO": 1}).fillna(2)
lotes = lotes.sort_values("orden")
es_edificio = lotes["condominio"].fillna("00") != "00"
# Lotes comunes: clave = setor + quadra + lote
puntos_lote = (lotes[~es_edificio]
               .assign(clave=lambda d: d["setor"] + d["quadra"] + d["lote"])
               .drop_duplicates("clave")[["clave", "x", "y"]])
# Edificios: clave = setor + quadra + nº de condominio
puntos_edificio = (lotes[es_edificio]
                   .assign(clave=lambda d: d["setor"] + d["quadra"] + d["condominio"])
                   .drop_duplicates("clave")[["clave", "x", "y"]])
manzanas = puntos_manzanas()
del lotes
print(f"   {len(puntos_lote):,} lotes · {len(puntos_edificio):,} edificios · {len(manzanas):,} manzanas")

# --- Paso 5: SQL de la unidad -> edificio, usando el IPTU ------------------------
# Solo buscamos los SQL que aparecen en el ITBI (así no se llena la memoria).
print("Paso 5: buscando el edificio de cada unidad en el IPTU...", flush=True)
sql_itbi = set(itbi["sql"].unique())
pares = []
for archivo in sorted(CARPETA_IPTU.glob("iptu_*.parquet")):
    t = pd.read_parquet(archivo, columns=["sql", "clave_condominio", "anio_iptu"])
    t = t[t["clave_condominio"].notna() & t["sql"].isin(sql_itbi)]
    pares.append(t.drop_duplicates(["sql", "clave_condominio"]))
pares = pd.concat(pares, ignore_index=True)
# Si un SQL cambió de edificio entre años (raro), nos quedamos con el del año más reciente
conflictos = pares.groupby("sql")["clave_condominio"].nunique()
print(f"   SQL del ITBI que son unidades de edificio según el IPTU: {pares['sql'].nunique():,}"
      f" (con más de un edificio entre años: {int((conflictos > 1).sum()):,})")
sql_a_edificio = (pares.sort_values("anio_iptu").drop_duplicates("sql", keep="last")
                  .set_index("sql")["clave_condominio"])
itbi["clave_condominio"] = itbi["sql"].map(sql_a_edificio)

# --- Paso 6: ubicar cada venta -----------------------------------------------------
print("Paso 6: ubicando ventas...", flush=True)
itbi["x"] = np.nan
itbi["y"] = np.nan
itbi["precision_ubicacion"] = "sin_ubicar"


def completar(claves, tabla_puntos, nombre):
    """Para las ventas todavía sin ubicar, busca su clave en la tabla de puntos."""
    falta = itbi["x"].isna()
    xy = tabla_puntos.set_index("clave")
    encontrado = claves[falta].map(xy["x"])
    ok = encontrado.notna()
    idx = encontrado[ok].index
    itbi.loc[idx, "x"] = encontrado[ok]
    itbi.loc[idx, "y"] = claves[idx].map(xy["y"])
    itbi.loc[idx, "precision_ubicacion"] = nombre


completar(itbi["clave_condominio"], puntos_edificio, "condominio")
completar(itbi["setor"] + itbi["quadra"] + itbi["lote"], puntos_lote, "lote")
completar(itbi["setor"] + itbi["quadra"], manzanas.rename(columns={"clave_manzana": "clave"}), "manzana")
itbi["manzana_celdas_max"] = (itbi["setor"] + itbi["quadra"]).map(
    manzanas.set_index("clave_manzana")["manzana_celdas_max"])

# Celda de la grilla
ubicada = itbi["x"].notna()
col, fila = coordenadas_a_celda(itbi.loc[ubicada, "x"], itbi.loc[ubicada, "y"])
itbi.loc[ubicada, "id_celda"] = id_celda(col, fila)
celdas_grilla = set(pyogrio.read_dataframe(GRILLA, columns=["id_celda"], read_geometry=False)["id_celda"])
itbi["en_grilla"] = itbi["id_celda"].isin(celdas_grilla)

# --- Paso 7: guardar y resumir ----------------------------------------------------
print("Paso 7: guardando...", flush=True)
itbi = itbi.drop(columns=["sql_original"])
itbi.to_parquet(DATA_PROCESSED / "itbi_ventas.parquet", index=False)

# Cobertura por año de transacción: ¿con qué precisión se ubicaron las ventas?
cob = (itbi.assign(anio=itbi["anio_transaccion"].fillna(itbi["anio_pago"]))
       .pivot_table(index="anio", columns="precision_ubicacion", values="sql",
                    aggfunc="count", fill_value=0))
cob["total"] = cob.sum(axis=1)
for c in ["condominio", "lote", "manzana", "sin_ubicar"]:
    if c in cob:
        cob[f"%_{c}"] = (100 * cob[c] / cob["total"]).round(1)
por_anio = itbi.groupby(itbi["anio_transaccion"].fillna(itbi["anio_pago"]))
cob["compraventas"] = por_anio["es_compraventa"].sum()
cob["en_lote_madre"] = por_anio["venta_en_lote_madre"].sum()
cob["en_lote_madre_y_manzana"] = por_anio.apply(
    lambda g: int((g["venta_en_lote_madre"] & (g["precision_ubicacion"] == "manzana")).sum()))
cob.to_csv(DATA_PROCESSED / "itbi_cobertura_por_anio.csv")
print(cob.to_string())

# Ventas por celda según el nivel temporal (pendiente 6). Solo compraventas 2011–2022, en la grilla.
cv = itbi[itbi["es_compraventa"] & itbi["en_grilla"] & itbi["anio_transaccion"].isin(list(ANIOS_PANEL))]
n_celdas = len(celdas_grilla)
filas = []
for nivel, meses in [("mes", 1), ("trimestre", 3), ("semestre", 6), ("anio", 12)]:
    periodo = (cv["anio_transaccion"].astype(int) * 100
               + (cv["mes_transaccion"].astype(int) - 1) // meses)
    conteo = cv.groupby([cv["id_celda"], periodo]).size()
    n_periodos = len(ANIOS_PANEL) * (12 // meses)
    total_celda_periodo = n_celdas * n_periodos
    filas.append({
        "nivel": nivel,
        "celda_periodos": total_celda_periodo,
        "ventas_promedio_por_celda_periodo": round(len(cv) / total_celda_periodo, 2),
        "%_con_cero_ventas": round(100 * (1 - len(conteo) / total_celda_periodo), 1),
        "%_con_5_o_mas": round(100 * (conteo >= 5).sum() / total_celda_periodo, 1),
        "%_con_10_o_mas": round(100 * (conteo >= 10).sum() / total_celda_periodo, 1),
        "mediana_ventas_si_hay": float(conteo.median()),
    })
por_celda = pd.DataFrame(filas)
por_celda.to_csv(DATA_PROCESSED / "itbi_ventas_por_celda.csv", index=False)
print(por_celda.to_string(index=False))
print(f"Listo. Filas iniciales {n_inicial:,} · guardadas {len(itbi):,}")
