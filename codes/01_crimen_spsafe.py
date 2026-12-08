# =============================================================================
# 01_crimen_spsafe.py
# Limpia la base de crímenes SPSafe (boletines de ocorrência de la SSP-SP, USP)
# y la deja lista para el proyecto: un delito por fila, con su tipo, su fecha,
# su coordenada y la celda de la grilla de 200 m donde ocurrió.
#
# Cómo correrlo (desde la raíz del repo):   python codes/01_crimen_spsafe.py
# Antes hay que haber corrido codes/00_grilla.py
#
# Resultados (en data/processed/):
#   crimen_sp_geo.parquet          -> BASE PRINCIPAL: delitos dentro del municipio de SP, con celda
#   crimen_sin_coordenadas.parquet -> delitos de delegacías de la capital SIN coordenadas
#                                     (guardamos la dirección por si después los geocodificamos)
#   crimen_cobertura_por_anio.csv  -> cuántos registros se pierden en cada paso, por año
#   crimen_tipos.csv               -> cómo clasificamos cada tipo de delito (para revisar)
#
# Cosas importantes que aprendimos de los datos (ver README):
#   * La base trae UNA FILA POR PERSONA u OBJETO (víctima, autor, vehículo, celular),
#     no una fila por delito. Por eso hay que eliminar duplicados.
#   * El número de BO se repite entre delegacías: un delito se identifica con
#     año + número de BO + delegacía + tipo de delito.
#   * Antes de 2011 NO hay coordenadas. Los años 2013 y 2017 vienen incompletos.
#   * Hay delitos de todo el estado; el campo CIDADE casi siempre está vacío,
#     así que filtramos São Paulo con las coordenadas y el borde oficial del municipio.
# =============================================================================

# --- Paso 0: cargar las librerías que vamos a usar ---------------------------
import re                        # para buscar patrones de texto (tipos de delito)
from pathlib import Path
import numpy as np
import pandas as pd              # para trabajar con tablas
import geopandas as gpd          # para trabajar con mapas
import shapely                   # para preguntar "¿este punto está dentro del municipio?"
from pyproj import Transformer   # para pasar de lat/long a metros
from comun import (DATA_INTERIM, DATA_PROCESSED, LIMITE_MUNICIPIO, GRILLA, CARPETA_SPSAFE,
                   CRS_LATLON, CRS_METROS, coordenadas_a_celda, id_celda)

# --- Paso 1: parámetros que se pueden cambiar ---------------------------------
CARPETA_CRUDOS = CARPETA_SPSAFE   # data/raw/SPSafe/csv: donde están los SPSafe_AAAA.csv
ANIO_INICIO, ANIO_FIN = 2006, 2022          # período del proyecto
FECHA_MIN, FECHA_MAX = "2006-01-01", "2022-12-31"

# Columnas del CSV que nos sirven (el resto son datos de personas/vehículos que no usamos)
COLUMNAS = [
    "NUM_BO", "ANO_BO", "NATUREZA_APURADA",                       # identificación y tipo de delito
    "DATA_OCORRENCIA", "HORA_OCORRENCIA", "PERIODO_OCORRENCIA",   # cuándo ocurrió
    "LATITUDE", "LONGITUDE",                                      # dónde ocurrió
    "LOGRADOURO", "NUMERO_LOGRADOURO", "BAIRRO", "TIPO_LOCAL",    # dirección y tipo de lugar
    "DELEGACIA_ELABORACAO", "DELEGACIA_CIRCUNSCRICAO",            # comisaría que hizo el BO / del área
    "DATA_COMUNICACAO", "DATA_HORA_ELABORACAO",                   # cuándo se denunció / se registró
    "FLAGRANTE", "BO_AUTORIA", "FLAG_VITIMA_FATAL",               # características del hecho
    "PLACA_VEICULO", "MARCA_VEICULO", "MARCA_CELULAR",            # para saber si hubo vehículo/celular
]
# Las 4 columnas que juntas identifican UN delito
CLAVE_DELITO = ["ANO_BO", "NUM_BO", "DELEGACIA_ELABORACAO", "NATUREZA_APURADA"]

# Rectángulo aproximado del estado de São Paulo: coordenadas fuera de esto son errores
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = -25.5, -19.5, -53.5, -44.0


# --- Paso 2: reglas para clasificar los ~550 tipos de delito ------------------
# NATUREZA_APURADA tiene textos como "ROUBO (ART. 157) - VEICULO". Los agrupamos en
# grupos más grandes. Las reglas se revisan EN ORDEN: gana la primera que coincide.
# (El texto original se guarda siempre, así que siempre se puede reclasificar.)
REGLAS_GRUPO = [
    # (grupo, patrón de texto a buscar)
    ("morte_suspeita", r"MORTE SUSPEITA|MORTE A ESCLARECER|ENCONTRO DE CADAVER"),
    ("no_delictivo", r"LOCALIZACAO|ENTREGA DE (VEICULO|OBJETO)|APREENSAO DE ADOLESCENTE|NAO CRIMINAL|"
                     r"CAPTURA DE PROCURADO|ENCONTRO DE PESSOA|PERDA/EXTRAVIO|DESAPARECIMENTO|"
                     r"MORTE NATURAL|COMUNICACAO DE OBITO|SVO-|SUICIDIO|AUTO LESAO|QUEDA ACIDENTAL|"
                     r"LEGITIMA DEFESA|ESTADO DE NECESSIDADE|ESTRITO CUMPRIMENTO|EXERCICIO REGULAR|"
                     r"CUMPRIMENTO DE MANDADO|BUSCA E APREENSAO|PRISAO TEMPORARIA|PENDENTE DE VALIDACAO|"
                     r"INDEFERIDO|FUGA CONSUMADA|FUGA TENTADA|PRESO EVADIDO|EVASAO/FUGA|TENTATIVA DE EVASAO"),
    ("transito", r"COLISAO|CHOQUE|ABALROAMENTO|CAPOTAMENTO|TOMBAMENTO|ATROPELAMENTO|ENGAVETAMENTO|"
                 r"NA DIRECAO DE VEICULO|DIRIGIR SEM|EMBRIAGUEZ AO VOLANTE|LOCAL DE ACIDENTE|TRAFEGAR|"
                 r"DIRECAO PERIGOSA|HABILITACAO PARA DIRIGIR|NAO HABILITADA|ACIDENTE AUTOMOBILISTICO|"
                 r"OMISSAO DE SOCORRO \(ART\. 304\)|VIOLACAO DE SUSPENSAO"),
    ("morte_intervencao_policial", r"MORTE DECORRENTE DE INTERVENCAO POLICIAL"),
    ("latrocinio", r"LATROCINIO"),
    ("homicidio_culposo", r"HOMICIDIO CULPOSO"),
    ("homicidio_doloso", r"HOMICIDIO|LESAO CORPORAL SEGUIDA DE MORTE"),
    ("roubo", r"^ROUBO"),                       # robo (con violencia o amenaza)
    ("furto", r"^FURTO"),                       # hurto (sin violencia)
    ("receptacao", r"^RECEPTACAO"),             # comprar/vender cosas robadas
    ("extorsao_sequestro", r"EXTORSAO|SEQ.ESTRO|CARCERE PRIVADO"),
    ("sexual", r"ESTUPRO|SEXUAL|PUDOR|LASCIVIA|PROSTITUICAO|RUFIANISMO|NUDEZ|ATO OBSCENO|ASSEDIO|"
               r"SEXO EXPLICITO|POSSE SEXUAL|FOTOGRAF|VIDEO|241[A-D]"),
    ("lesao_corporal", r"LESAO CORPORAL|VIAS DE FATO|VIOLENCIA DOMESTICA|RIXA|TORTURA|INJURIA REAL"),
    ("ameaca_constrangimento", r"AMEACA|PERSEGUIR|CONSTRANGIMENTO ILEGAL|VIOLENCIA PSICOLOGICA|VIOLACAO DE DOMICILIO"),
    ("drogas", r"DROGA|ENTORPECENTE|DEPENDENCIA|ARTS\. 33|ART\.3[3-6]\b"),
    ("armas", r"\bARMA\b|ARMA DE FOGO|DISPARO|MUNICAO|ARMAMENTO"),
    ("dano", r"^DANO|PICHAR|INCENDIO|EXPLOSAO"),
    ("estelionato_fraude", r"ESTELIONATO|FRAUDE|FALS|MOEDA|APROPRIA|INFORMATIC|COISA ALHEIA"),
    ("otros_delitos", r".*"),                   # todo lo que no entró antes
]
# Grupos que implican violencia o amenaza contra una persona
GRUPOS_VIOLENTOS = {"roubo", "latrocinio", "homicidio_doloso", "morte_intervencao_policial",
                    "extorsao_sequestro", "sexual", "lesao_corporal"}
# Grupos que NO son delitos (registros administrativos o muertes a investigar)
GRUPOS_NO_DELITO = {"no_delictivo", "morte_suspeita"}


def clasificar_naturezas(naturezas):
    """Recibe la lista de tipos de delito distintos y devuelve una tabla con su clasificación."""
    filas = []
    for nat in naturezas:
        # "A.I.-" adelante significa "ato infracional": el autor es menor de edad
        ato_infracional = nat.startswith("A.I.")
        texto = re.sub(r"^A\.I\.[- ]*", "", nat).strip()
        grupo = next(g for g, patron in REGLAS_GRUPO if re.search(patron, texto))
        # El "objeto" o lugar del robo/hurto viene después del último " - "
        # (ej.: VEICULO, TRANSEUNTE, RESIDENCIA). Solo tiene sentido para delitos contra la propiedad.
        if grupo in {"roubo", "furto", "receptacao", "extorsao_sequestro"}:
            objeto = texto.split(" - ")[-1].strip() if " - " in texto else "SIN ESPECIFICAR"
        else:
            objeto = None
        filas.append({
            "NATUREZA_APURADA": nat,
            "delito_grupo": grupo,
            "delito_objeto": objeto,
            "furto_roubo_calificado": "QUALIFICADO" in texto,
            "ato_infracional": ato_infracional,
            "violento": grupo in GRUPOS_VIOLENTOS,
            "es_delito": grupo not in GRUPOS_NO_DELITO,
        })
    return pd.DataFrame(filas)


# --- Paso 3: preparar el borde del municipio y el conversor de coordenadas ----
municipio = gpd.read_file(LIMITE_MUNICIPIO).to_crs(CRS_METROS).geometry.iloc[0]
shapely.prepare(municipio)   # esto hace mucho más rápido el chequeo "¿punto dentro?"
a_metros = Transformer.from_crs(CRS_LATLON, CRS_METROS, always_xy=True)
celdas_validas = set(gpd.read_file(GRILLA, ignore_geometry=True)["id_celda"])


def limpiar_anio(archivo):
    """Lee el CSV de un año y lo deja con un delito por fila. Devuelve la tabla limpia
    y un resumen de cuántos registros hay en cada paso."""
    anio = int(re.search(r"(\d{4})", archivo.name).group(1))
    resumen = {"anio_archivo": anio}

    # 4.1 Leer el CSV (separado por ";"), todo como texto para no perder nada
    d = pd.read_csv(archivo, sep=";", usecols=COLUMNAS, dtype=str, encoding="utf-8")
    resumen["filas_originales"] = len(d)

    # 4.2 Coordenadas: pasar de texto a número y marcar las que no sirven
    d["lat"] = pd.to_numeric(d["LATITUDE"].str.replace(",", "."), errors="coerce")
    d["lon"] = pd.to_numeric(d["LONGITUDE"].str.replace(",", "."), errors="coerce")
    xy_ok = d["lat"].between(LAT_MIN, LAT_MAX) & d["lon"].between(LON_MIN, LON_MAX)
    d.loc[~xy_ok, ["lat", "lon"]] = np.nan

    # 4.3 Marcar si la fila tiene un vehículo o un celular asociado
    d["_vehiculo"] = d["PLACA_VEICULO"].notna() | d["MARCA_VEICULO"].notna()
    d["_celular"] = d["MARCA_CELULAR"].notna()

    # 4.4 Pasar de "una fila por persona/objeto" a "una fila por delito"
    #     Primero contamos cuántas filas tenía cada delito y si involucró vehículo/celular...
    extra = d.groupby(CLAVE_DELITO, dropna=False).agg(
        n_filas_origen=("NUM_BO", "size"),
        involucra_vehiculo=("_vehiculo", "max"),
        involucra_celular=("_celular", "max"),
    ).reset_index()
    #     ...y después nos quedamos con una sola fila por delito (preferimos la que tiene coordenadas)
    d = (d.assign(_tiene_xy=d["lat"].notna())
          .sort_values("_tiene_xy", ascending=False)
          .drop_duplicates(CLAVE_DELITO)
          .merge(extra, on=CLAVE_DELITO, how="left"))
    resumen["delitos_unicos"] = len(d)

    # 4.5 Fechas: nos quedamos con la fecha del hecho lo más desagregada posible (día + hora)
    d["fecha_ocorrencia"] = pd.to_datetime(d["DATA_OCORRENCIA"].str[:10], format="%Y-%m-%d", errors="coerce")
    d["hora_ocorrencia"] = d["HORA_OCORRENCIA"].str[:5]          # "HH:MM"
    d["fecha_comunicacao"] = pd.to_datetime(d["DATA_COMUNICACAO"].str[:10], format="%Y-%m-%d", errors="coerce")
    d["fecha_elaboracao"] = pd.to_datetime(d["DATA_HORA_ELABORACAO"].str[:10], format="%Y-%m-%d", errors="coerce")

    # 4.6 ¿Está dentro del municipio de São Paulo? Pasamos a metros y preguntamos al borde oficial
    d["x_utm"], d["y_utm"] = a_metros.transform(d["lon"].to_numpy(), d["lat"].to_numpy())
    d["en_municipio_sp"] = shapely.contains_xy(municipio, d["x_utm"].to_numpy(), d["y_utm"].to_numpy())
    resumen["con_coordenadas"] = int(d["lat"].notna().sum())
    resumen["dentro_municipio_sp"] = int(d["en_municipio_sp"].sum())
    resumen["sin_coordenadas"] = int(d["lat"].isna().sum())
    return d, resumen


def preparar_salida(d, tipos):
    """Agrega la clasificación del delito, columnas de tiempo útiles y nombres prolijos."""
    d = d.merge(tipos, on="NATUREZA_APURADA", how="left")
    # Columnas de tiempo ya armadas, para poder agregar después por la unidad que elijamos
    f = d["fecha_ocorrencia"]
    d["anio"] = f.dt.year.astype("Int16")
    d["semestre"] = ((f.dt.month - 1) // 6 + 1).astype("Int8")
    d["trimestre"] = f.dt.quarter.astype("Int8")
    d["mes"] = f.dt.month.astype("Int8")
    d["anio_mes"] = f.dt.to_period("M").astype(str).replace("NaT", None)
    d["dia_semana"] = f.dt.dayofweek.astype("Int8")          # 0 = lunes ... 6 = domingo
    # Identificador único del delito
    d["id_bo"] = d["ANO_BO"] + "-" + d["NUM_BO"] + "-" + d["DELEGACIA_ELABORACAO"].fillna("")
    d = d.rename(columns={
        "ANO_BO": "anio_bo", "NUM_BO": "num_bo", "NATUREZA_APURADA": "natureza_apurada",
        "PERIODO_OCORRENCIA": "periodo_ocorrencia", "TIPO_LOCAL": "tipo_local",
        "LOGRADOURO": "logradouro", "NUMERO_LOGRADOURO": "numero_logradouro", "BAIRRO": "bairro",
        "DELEGACIA_ELABORACAO": "delegacia_elaboracao", "DELEGACIA_CIRCUNSCRICAO": "delegacia_circunscricao",
        "FLAGRANTE": "flagrante", "BO_AUTORIA": "bo_autoria", "FLAG_VITIMA_FATAL": "vitima_fatal",
    })
    columnas_finales = [
        "id_bo", "anio_bo", "num_bo",
        # tipo de delito (lo más importante)
        "natureza_apurada", "delito_grupo", "delito_objeto", "furto_roubo_calificado",
        "violento", "es_delito", "ato_infracional",
        # cuándo
        "fecha_ocorrencia", "hora_ocorrencia", "periodo_ocorrencia",
        "anio", "semestre", "trimestre", "mes", "anio_mes", "dia_semana",
        "fecha_comunicacao", "fecha_elaboracao",
        # dónde
        "lat", "lon", "x_utm", "y_utm", "id_celda", "tipo_local",
        "logradouro", "numero_logradouro", "bairro", "delegacia_circunscricao", "delegacia_elaboracao",
        # otras características
        "flagrante", "bo_autoria", "vitima_fatal", "involucra_vehiculo", "involucra_celular", "n_filas_origen",
    ]
    return d[[c for c in columnas_finales if c in d.columns]]


if __name__ == "__main__":
    DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    # --- Paso 4: limpiar año por año (los archivos son grandes) -------------
    # Guardamos cada año en un archivo intermedio para no llenar la memoria.
    resumenes, conteo_delegacias = [], []
    for anio in range(ANIO_INICIO, ANIO_FIN + 1):
        archivo = CARPETA_CRUDOS / f"SPSafe_{anio}.csv"
        print(f"Procesando {archivo.name} ...", flush=True)
        d, resumen = limpiar_anio(archivo)
        resumenes.append(resumen)
        # Para cada delegacía, cuántos de sus delitos con coordenadas caen dentro de SP
        # (lo usamos en el Paso 6 para saber qué delegacías son de la capital)
        conteo_delegacias.append(
            d[d["lat"].notna()].groupby("DELEGACIA_CIRCUNSCRICAO")["en_municipio_sp"].agg(["sum", "size"]))
        # Guardamos solo lo que puede ser de SP: con coordenadas dentro del municipio, o sin coordenadas
        guardar = d[d["en_municipio_sp"] | d["lat"].isna()].drop(
            columns=["LATITUDE", "LONGITUDE", "DATA_OCORRENCIA", "HORA_OCORRENCIA", "DATA_COMUNICACAO",
                     "DATA_HORA_ELABORACAO", "PLACA_VEICULO", "MARCA_VEICULO", "MARCA_CELULAR",
                     "_vehiculo", "_celular", "_tiene_xy"])
        guardar.to_parquet(DATA_INTERIM / f"spsafe_{anio}.parquet", index=False)
        print(f"   {resumen}", flush=True)

    # --- Paso 5: juntar todos los años --------------------------------------
    todo = pd.concat([pd.read_parquet(DATA_INTERIM / f"spsafe_{a}.parquet")
                      for a in range(ANIO_INICIO, ANIO_FIN + 1)], ignore_index=True)
    tipos = clasificar_naturezas(sorted(todo["NATUREZA_APURADA"].dropna().unique()))

    # --- Paso 6: ¿qué delegacías son de la capital? -----------------------
    # Una delegacía es "de la capital" si al menos la mitad de sus delitos con coordenadas
    # cae dentro del municipio. Esto sirve para los registros SIN coordenadas (2006-2010 y otros).
    deleg = pd.concat(conteo_delegacias).groupby(level=0).sum()
    deleg["share_en_sp"] = deleg["sum"] / deleg["size"]
    delegacias_capital = set(deleg[(deleg["share_en_sp"] >= 0.5) & (deleg["size"] >= 50)].index)
    print(f"Delegacías identificadas como de la capital: {len(delegacias_capital)}")

    # --- Paso 7: BASE PRINCIPAL = delitos con coordenadas dentro de SP -------
    geo = todo[todo["en_municipio_sp"]].copy()
    col, fila = coordenadas_a_celda(geo["x_utm"], geo["y_utm"])
    geo["id_celda"] = id_celda(col, fila)                       # en qué celda de 200 m cayó
    assert geo["id_celda"].isin(celdas_validas).all(), "Hay puntos en celdas que no están en la grilla"
    fecha_ok = geo["fecha_ocorrencia"].between(FECHA_MIN, FECHA_MAX)
    n_sin_fecha = int((~fecha_ok).sum())
    geo = preparar_salida(geo[fecha_ok], tipos).sort_values(["fecha_ocorrencia", "id_bo"])
    geo.to_parquet(DATA_PROCESSED / "crimen_sp_geo.parquet", index=False)
    print(f"Base principal: {len(geo):,} delitos en SP con coordenadas "
          f"({n_sin_fecha:,} descartados por fecha vacía o fuera de {FECHA_MIN}–{FECHA_MAX})")

    # --- Paso 8: delitos SIN coordenadas de delegacías de la capital ---------
    # No entran en la grilla, pero los guardamos con su dirección para poder geocodificarlos.
    sinxy = todo[todo["lat"].isna() & todo["DELEGACIA_CIRCUNSCRICAO"].isin(delegacias_capital)].copy()
    sinxy = preparar_salida(sinxy[sinxy["fecha_ocorrencia"].between(FECHA_MIN, FECHA_MAX)], tipos)
    sinxy = sinxy.drop(columns=["lat", "lon", "x_utm", "y_utm", "id_celda"], errors="ignore")
    sinxy.to_parquet(DATA_PROCESSED / "crimen_sin_coordenadas.parquet", index=False)
    print(f"Delitos de la capital sin coordenadas: {len(sinxy):,}")

    # --- Paso 9: tablas de control -------------------------------------------
    # 9.1 Cobertura por año: cuántos registros quedan en cada paso
    cob = pd.DataFrame(resumenes)
    sin_xy_cap = todo[todo["lat"].isna() & todo["DELEGACIA_CIRCUNSCRICAO"].isin(delegacias_capital)] \
        .groupby(todo["ANO_BO"].astype(int)).size()
    cob["sin_coordenadas_delegacia_capital"] = cob["anio_archivo"].map(sin_xy_cap).fillna(0).astype(int)
    cob["pct_capital_con_coordenadas"] = (100 * cob["dentro_municipio_sp"] /
        (cob["dentro_municipio_sp"] + cob["sin_coordenadas_delegacia_capital"])).round(1)
    cob.to_csv(DATA_PROCESSED / "crimen_cobertura_por_anio.csv", index=False)
    print(cob.to_string(index=False))

    # 9.2 Tipos de delito: clasificación + cuántos hay en la base principal (para revisarla a mano)
    cuenta = geo["natureza_apurada"].value_counts().rename("n_en_base_principal")
    tipos.rename(columns={"NATUREZA_APURADA": "natureza_apurada"}) \
        .merge(cuenta, left_on="natureza_apurada", right_index=True, how="left") \
        .fillna({"n_en_base_principal": 0}) \
        .sort_values("n_en_base_principal", ascending=False) \
        .to_csv(DATA_PROCESSED / "crimen_tipos.csv", index=False)

    # 9.3 Borrar los archivos intermedios (ya no hacen falta)
    for a in range(ANIO_INICIO, ANIO_FIN + 1):
        (DATA_INTERIM / f"spsafe_{a}.parquet").unlink()
    print("Listo.")
