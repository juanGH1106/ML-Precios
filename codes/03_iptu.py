# =============================================================================
# 03_iptu.py
# Limpia el catastro del IPTU (impuesto inmobiliario) de São Paulo, 2011–2022.
# El IPTU tiene UNA FILA POR INMUEBLE (cada departamento, casa, local, terreno) de toda
# la ciudad, todos los años. Lo usamos para dos cosas:
#   1) Saber a qué EDIFICIO (condominio) pertenece cada departamento: el ITBI trae el SQL
#      del departamento, pero en el mapa de lotes el edificio entero es un solo polígono.
#   2) Describir el STOCK completo de inmuebles (no solo los que se vendieron).
#
# Cómo correrlo (desde la raíz del repo):   python codes/03_iptu.py
# Datos de entrada (bajados a mano de GeoSampa, ver README):
#   data/raw/GeoSampa/IPTU/IPTU_AAAA.zip   (uno por año, adentro hay un CSV)
# Resultados (en data/processed/iptu/):
#   iptu_AAAA.parquet  -> un archivo por año, una fila por inmueble
#   iptu_resumen.csv   -> cuántos inmuebles y condominios hay por año (para revisar)
#
# Cosas importantes de los datos:
#   * Los CSV pesan 700–900 MB cada uno: se leen de a pedazos para no llenar la memoria.
#   * El formato cambia entre años: 2011–2015 usan coma decimal ("808,00"); desde 2016,
#     punto y ceros adelante ("0003340.00"). Algunos nombres de columnas cambian un poco,
#     por eso las columnas se toman POR POSICIÓN (el orden es el mismo todos los años).
#   * SQL = setor (3) + quadra (3) + lote (4) + dígito (1). Ejemplo: 0010030001-4.
#   * NUMERO DO CONDOMINIO "00-0" = no es condominio. Otro número = edificio/condominio.
# =============================================================================

# --- Paso 0: librerías -------------------------------------------------------
import zipfile
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from comun import DATA_PROCESSED, CARPETA_IPTU_ZIPS

# --- Paso 1: parámetros ------------------------------------------------------
CARPETA_ZIPS = CARPETA_IPTU_ZIPS   # data/raw/GeoSampa/IPTU
CARPETA_SALIDA = DATA_PROCESSED / "iptu"
ANIOS = range(2011, 2023)
FILAS_POR_PEDAZO = 400_000      # cuántas filas se leen por vez (más chico = menos memoria)

# Columnas del CSV que guardamos: (posición en el CSV, nombre nuevo, tipo)
# Las posiciones son las mismas todos los años (se verifica abajo con el encabezado).
COLUMNAS = [
    (0, "sql_original", "texto"),          # NUMERO DO CONTRIBUINTE (ej. 0010030001-4)
    (1, "anio_exercicio", "numero"),       # año del impuesto
    (4, "condominio_original", "texto"),   # NUMERO DO CONDOMINIO (ej. 00-0)
    (5, "codlog", "texto"),                # código de la calle
    (7, "numero_puerta", "texto"),         # número de la dirección
    (11, "cep", "texto"),                  # código postal
    (12, "esquinas_frentes", "numero"),
    (13, "fraccion_ideal", "numero"),      # parte del terreno que le toca a la unidad (1 = todo)
    (14, "area_terreno", "numero"),        # m2
    (15, "area_construida", "numero"),     # m2
    (16, "area_ocupada", "numero"),        # m2
    (17, "valor_m2_terreno", "numero"),    # valor fiscal del m2 de terreno (R$)
    (18, "valor_m2_construccion", "numero"),
    (19, "anio_construccion", "numero"),
    (20, "pavimentos", "numero"),          # cantidad de pisos
    (21, "testada", "numero"),             # frente del terreno (m)
    (22, "tipo_uso", "texto"),             # ej. "Apartamento em condomínio", "Loja"
    (23, "tipo_padrao", "texto"),          # ej. "Residencial vertical - padrão C"
    (24, "tipo_terreno", "texto"),         # ej. "Normal", "De esquina"
    (25, "factor_obsolescencia", "numero"),
]
# Comienzo del nombre esperado de cada columna (para detectar si un año viene distinto)
ENCABEZADO_ESPERADO = {0: "NUMERO DO CONTRIBUINTE", 4: "NUMERO DO CONDOMINIO",
                       13: "FRACAO IDEAL", 15: "AREA CONSTRUIDA", 22: "TIPO DE USO"}


# --- Paso 2: funciones de ayuda ----------------------------------------------
def adivinar_codificacion(archivo_zip, nombre_csv):
    """Los CSV vienen en distintas codificaciones de texto (utf-8 o latin-1).
    Probamos leer el primer pedazo como utf-8; si falla, es latin-1."""
    with zipfile.ZipFile(archivo_zip) as z, z.open(nombre_csv) as f:
        muestra = f.read(5_000_000)
    try:
        muestra.decode("utf-8")
        return "utf-8-sig"          # "-sig" saca una marca invisible al principio del archivo
    except UnicodeDecodeError as e:
        if e.start > len(muestra) - 4:   # cortamos justo en medio de una letra: sigue siendo utf-8
            return "utf-8-sig"
        return "latin-1"


def a_numero(serie):
    """Convierte texto a número entendiendo los dos formatos:
    '1.234,56' (coma decimal, 2011–2015) y '0001234.56' (punto decimal, 2016+)."""
    s = serie.str.strip()
    con_coma = s.str.contains(",", regex=False, na=False)
    s = s.where(~con_coma, s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    return pd.to_numeric(s, errors="coerce").astype("float64")


def limpiar_pedazo(df):
    """Limpia un pedazo del CSV: tipos de dato, SQL partido en sus componentes, condominio."""
    df.columns = [nombre for _, nombre, _ in COLUMNAS]
    for _, nombre, tipo in COLUMNAS:
        if tipo == "numero":
            df[nombre] = a_numero(df[nombre])
        else:
            df[nombre] = df[nombre].str.strip().replace("", pd.NA)

    # SQL: sacamos el guion y completamos con ceros a 11 dígitos (igual que en el ITBI)
    sql = df["sql_original"].str.replace(r"\D", "", regex=True).str.zfill(11)
    df["sql"] = sql
    df["setor"] = sql.str[0:3]
    df["quadra"] = sql.str[3:6]
    df["lote"] = sql.str[6:10]

    # Condominio: "12-3" -> número "12" (el "3" es un dígito de control). "00" = no es condominio.
    cond = df["condominio_original"].fillna("").str.split("-").str[0].str.zfill(2)
    df["condominio"] = cond
    df["es_condominio"] = cond != "00"
    # Clave del EDIFICIO en el mapa de lotes: setor + quadra + condominio
    df["clave_condominio"] = (df["setor"] + df["quadra"] + cond).where(df["es_condominio"])

    # Textos de categorías en minúscula (cambian mayúsculas entre años)
    for c in ["tipo_uso", "tipo_padrao", "tipo_terreno"]:
        df[c] = df[c].str.lower()

    # Todas las columnas de texto como tipo "texto" fijo (así todos los pedazos se guardan igual,
    # aunque en algún pedazo una columna venga toda vacía)
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype).startswith("str"):
            df[c] = df[c].astype("string")
    return df


# --- Paso 3: procesar cada año -------------------------------------------------
CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
resumen = []

for anio in ANIOS:
    archivo_zip = CARPETA_ZIPS / f"IPTU_{anio}.zip"
    salida = CARPETA_SALIDA / f"iptu_{anio}.parquet"
    if salida.exists():
        print(f"{anio}: ya estaba procesado, lo salteo (borrar {salida.name} para rehacerlo)")
        tabla = pd.read_parquet(salida, columns=["sql", "es_condominio", "clave_condominio"])
    else:
        with zipfile.ZipFile(archivo_zip) as z:
            nombre_csv = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        codificacion = adivinar_codificacion(archivo_zip, nombre_csv)
        print(f"{anio}: leyendo {nombre_csv} ({codificacion})...", flush=True)

        # Verificamos que las columnas estén en el lugar esperado
        with zipfile.ZipFile(archivo_zip) as z, z.open(nombre_csv) as f:
            encabezado = pd.read_csv(f, sep=";", nrows=0, encoding=codificacion).columns
        for pos, esperado in ENCABEZADO_ESPERADO.items():
            if not encabezado[pos].upper().startswith(esperado):
                raise ValueError(f"{anio}: la columna {pos} es '{encabezado[pos]}', se esperaba '{esperado}'")

        # Leemos de a pedazos y escribimos cada pedazo al parquet
        escritor = None
        with zipfile.ZipFile(archivo_zip) as z, z.open(nombre_csv) as f:
            lector = pd.read_csv(f, sep=";", dtype=str, encoding=codificacion,
                                 encoding_errors="replace", keep_default_na=False,
                                 usecols=[pos for pos, _, _ in COLUMNAS],
                                 chunksize=FILAS_POR_PEDAZO)
            for pedazo in lector:
                pedazo = limpiar_pedazo(pedazo)
                pedazo["anio_iptu"] = anio
                t = pa.Table.from_pandas(pedazo, preserve_index=False)
                if escritor is None:
                    esquema = t.schema
                    escritor = pq.ParquetWriter(salida, esquema)
                escritor.write_table(t.cast(esquema))
        escritor.close()
        tabla = pd.read_parquet(salida, columns=["sql", "es_condominio", "clave_condominio"])

    # Resumen del año
    resumen.append({
        "anio": anio,
        "inmuebles": len(tabla),
        "sql_unicos": tabla["sql"].nunique(),
        "sql_repetidos": len(tabla) - tabla["sql"].nunique(),
        "unidades_en_condominio": int(tabla["es_condominio"].sum()),
        "condominios_unicos": tabla["clave_condominio"].nunique(),
    })
    print("   ", resumen[-1], flush=True)
    del tabla

pd.DataFrame(resumen).to_csv(CARPETA_SALIDA / "iptu_resumen.csv", index=False)
print("Listo.")
