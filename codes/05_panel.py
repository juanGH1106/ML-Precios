# =============================================================================
# 05_panel.py
# Arma la BASE FINAL: un panel celda × período. Cada fila es una celda de 200 m en un período
# (desde 2026-12-08, un semestre) y tiene:
#   * lo que queremos predecir: cuántos delitos hubo en esa celda en ese período
#   * las variables para predecirlo, mirando SOLO el pasado (períodos anteriores):
#     crimen pasado, cantidad de ventas y precio de los inmuebles (ITBI)
#
# Cómo correrlo (desde la raíz del repo):   python codes/05_panel.py
# Antes hay que haber corrido: 00_grilla.py, 01_crimen_spsafe.py y 04_itbi.py
#
# Resultado (en data/processed/final/):
#   panel_<nivel>.parquet   -> ej. panel_semestre.parquet  (qué es cada variable: final/DICCIONARIO.md)
#
# Para cambiar el nivel temporal: cambiar NIVEL en comun.py y volver a correr.
# Decisiones que se aplican acá (ver data/A_DISCUTIR.md):
#   * Período 2011–2022.
#   * 2013 y 2017: el crimen queda VACÍO (no en cero). El ITBI de esos años sí se usa.
#   * Delitos: TODOS los delitos (es_delito = True), sin separar por tipo: la SSP cambia las
#     etiquetas de los tipos entre años, pero el total es estable (decidido 2026-12-07).
#   * Ventas para predecir: las del período anterior (ventas_lag1, decidido 2026-12-08). También quedan
#     las variables del ITBI con ventana de los últimos 12 meses.
#   * Precio: solo reventas (sin obra nueva "en lote madre", cuya área está mal).
#   * Variables de los modelos (decidido 2026-12-08, Paso 5e): crimen de los períodos anteriores,
#     transacciones del período anterior por tipo y precio de la vivienda relativo a la ciudad.
# =============================================================================

# --- Paso 0: librerías -------------------------------------------------------
import numpy as np
import pandas as pd
import pyogrio
from comun import (DATA_PROCESSED, GRILLA, PANEL, NIVEL, MESES_POR_PERIODO, PERIODOS_POR_ANIO, ANIO_INICIO, ANIO_FIN,
                   indice_periodo, clasificar_itbi, coordenadas_por_defecto)

# --- Paso 1: parámetros que se pueden cambiar ---------------------------------
# (el nivel temporal y los años están en comun.py)
ANIOS_CRIMEN_FALTANTE = [2013, 2017]
ANIOS_PANDEMIA = [2020, 2021]
VENTANA_MESES = 12                 # cuántos meses hacia atrás miran las variables del ITBI y del crimen
PERCENTILES_PRECIO = (0.01, 0.99)  # se descartan precios por m2 extremos (el 1% más bajo y más alto de cada año)

VENTANA = max(1, VENTANA_MESES // MESES_POR_PERIODO)   # ventana medida en períodos (ej. 2 semestres)

# --- Paso 2: el esqueleto del panel: todas las celdas × todos los períodos -----
print(f"Paso 2: esqueleto del panel ({NIVEL})...", flush=True)
grilla = pyogrio.read_dataframe(GRILLA, columns=["id_celda", "share_dentro_municipio"], read_geometry=False)
n_periodos = (ANIO_FIN - ANIO_INICIO + 1) * PERIODOS_POR_ANIO
periodos = pd.DataFrame({"periodo_idx": np.arange(n_periodos)})
periodos["anio"] = ANIO_INICIO + periodos["periodo_idx"] // PERIODOS_POR_ANIO
periodos["sub_periodo"] = periodos["periodo_idx"] % PERIODOS_POR_ANIO + 1   # ej. semestre 1 o 2
periodos["periodo"] = periodos["anio"].astype(str) + {
    "mes": "M", "trimestre": "T", "semestre": "S", "anio": "A"}[NIVEL] + periodos["sub_periodo"].astype(str)
# Todas las combinaciones celda × período (el "producto cruzado")
panel = grilla.merge(periodos, how="cross")
print(f"   {len(grilla):,} celdas × {n_periodos} períodos = {len(panel):,} filas")

# --- Paso 3: crimen por celda y período ------------------------------------------
print("Paso 3: contando delitos...", flush=True)
crimen = pd.read_parquet(DATA_PROCESSED / "crimen_sp_geo.parquet",
                         columns=["id_celda", "anio", "mes", "es_delito",
                                  "lat", "lon", "logradouro", "delegacia_circunscricao"])
crimen = crimen[crimen["anio"].between(ANIO_INICIO, ANIO_FIN)]

# 3a. Sacamos las COORDENADAS POR DEFECTO (ver data/A_DISCUTIR.md, "puntos basura"):
# puntos con 100 o más delitos y al menos 40% de calles distintas, más todos los delitos de las
# comisarías del interior que caen ahí. La regla está en comun.py (coordenadas_por_defecto).
excluir, n_puntos, n_delegacias = coordenadas_por_defecto(crimen)
print(f"   puntos por defecto: {n_puntos} · comisarías del interior: {n_delegacias}"
      f" · delitos excluidos: {int(excluir.sum()):,} de {len(crimen):,}")
# 3b. Variable PRINCIPAL: TODOS los delitos (se sacan solo los registros que no son delito:
# administrativos y "morte suspeita"). No se separa por tipo: la SSP cambia las etiquetas entre
# años (ej. en 2016 cae el robo de vehículo y suben en igual medida otros robos y hurtos), pero el
# total queda estable. Ver data/A_DISCUTIR.md, punto 1.
crimen = crimen[~excluir & crimen["es_delito"]]
crimen["crimen_total"] = 1
crimen["periodo_idx"] = indice_periodo(crimen["anio"], crimen["mes"])
TIPOS_CRIMEN = ["crimen_total"]
conteo_crimen = crimen.groupby(["id_celda", "periodo_idx"])[TIPOS_CRIMEN].sum().reset_index()
del crimen

panel = panel.merge(conteo_crimen, on=["id_celda", "periodo_idx"], how="left")
# Donde no hubo delitos el conteo es 0... salvo en 2013 y 2017, donde queda VACÍO (dato faltante)
panel["crimen_faltante"] = panel["anio"].isin(ANIOS_CRIMEN_FALTANTE)
for c in TIPOS_CRIMEN:
    panel[c] = panel[c].fillna(0).astype("float64")
    panel.loc[panel["crimen_faltante"], c] = np.nan

# --- Paso 4: ventas (ITBI) por celda y período -------------------------------------
print("Paso 4: ventas del ITBI...", flush=True)
itbi = pd.read_parquet(DATA_PROCESSED / "itbi_ventas.parquet",
                       columns=["id_celda", "en_grilla", "es_compraventa", "venta_en_lote_madre",
                                "anio_transaccion", "mes_transaccion", "precio_m2", "precision_ubicacion",
                                "valor_transaccion"])
# Solo compraventas, dentro de la grilla, con fecha de transacción en el período
itbi = itbi[itbi["es_compraventa"] & itbi["en_grilla"]
            & itbi["anio_transaccion"].between(ANIO_INICIO, ANIO_FIN)].copy()
itbi["periodo_idx"] = indice_periodo(itbi["anio_transaccion"], itbi["mes_transaccion"])
itbi["es_reventa"] = ~itbi["venta_en_lote_madre"]
itbi["ubicada_por_manzana"] = itbi["precision_ubicacion"] == "manzana"

# Precio por m2: solo reventas; descartamos extremos (errores de carga) año por año
reventa = itbi[itbi["es_reventa"] & itbi["precio_m2"].notna()].copy()
lim = reventa.groupby("anio_transaccion")["precio_m2"].quantile(list(PERCENTILES_PRECIO)).unstack()
bajo = reventa["anio_transaccion"].map(lim[PERCENTILES_PRECIO[0]])
alto = reventa["anio_transaccion"].map(lim[PERCENTILES_PRECIO[1]])
reventa = reventa[(reventa["precio_m2"] >= bajo) & (reventa["precio_m2"] <= alto)]
reventa["log_precio_m2"] = np.log(reventa["precio_m2"])

# Conteos del período (contemporáneos: sirven para describir, NO para predecir el mismo período)
conteo_itbi = itbi.groupby(["id_celda", "periodo_idx"]).agg(
    ventas=("es_compraventa", "size"),
    ventas_reventa=("es_reventa", "sum"),
    ventas_obra_nueva=("venta_en_lote_madre", "sum"),
    ventas_por_manzana=("ubicada_por_manzana", "sum"),
    volumen_ventas=("valor_transaccion", "sum"),      # precio × cantidad: suma de lo pagado
).reset_index()
conteo_itbi["volumen_ventas"] /= 1e6                  # en millones de R$ (nominales)
panel = panel.merge(conteo_itbi, on=["id_celda", "periodo_idx"], how="left")
for c in ["ventas", "ventas_reventa", "ventas_obra_nueva", "ventas_por_manzana"]:
    panel[c] = panel[c].fillna(0).astype("int32")
panel["volumen_ventas"] = panel["volumen_ventas"].fillna(0)      # sin ventas → volumen cero

# --- Paso 5: variables para predecir (solo PASADO) ----------------------------------
# Para la fila del período t, todas estas variables usan los períodos t-1, t-2, ... (nunca t).
print(f"Paso 5: variables del pasado (ventana de {VENTANA} períodos = {VENTANA_MESES} meses)...", flush=True)
panel = panel.sort_values(["id_celda", "periodo_idx"]).reset_index(drop=True)
por_celda = panel.groupby("id_celda", sort=False)


def suma_ventana_pasada(columna, ventana, exigir_completa):
    """Suma de los `ventana` períodos ANTERIORES (sin incluir el actual).
    Si exigir_completa=True y algún período de la ventana está vacío (2013/2017), da vacío."""
    previo = por_celda[columna].shift(1)          # el valor del período anterior
    minimo = ventana if exigir_completa else 1
    return (previo.groupby(panel["id_celda"], sort=False)
            .rolling(ventana, min_periods=minimo).sum()
            .reset_index(level=0, drop=True))


# 5a. Crimen pasado
panel["crimen_total_lag1"] = por_celda["crimen_total"].shift(1)                     # período anterior
panel["crimen_total_lag2"] = por_celda["crimen_total"].shift(2)                     # dos períodos atrás
panel["crimen_total_lag_anio"] = por_celda["crimen_total"].shift(PERIODOS_POR_ANIO)   # mismo período del año anterior
panel[f"crimen_total_ult{VENTANA_MESES}m"] = suma_ventana_pasada("crimen_total", VENTANA, exigir_completa=True)

# 5b. Ventas pasadas (el ITBI no tiene huecos: la ventana siempre está completa salvo al principio)
panel["ventas_lag1"] = por_celda["ventas"].shift(1)       # período anterior: PREDICTORA PRINCIPAL (2026-12-08)
panel["volumen_ventas_lag1"] = por_celda["volumen_ventas"].shift(1)   # millones de R$ del período anterior (control)
for c in ["ventas", "ventas_reventa", "ventas_obra_nueva"]:
    panel[f"{c}_ult{VENTANA_MESES}m"] = suma_ventana_pasada(c, VENTANA, exigir_completa=True)
# Cambio en la actividad: ventas de los últimos 12 meses vs. los 12 meses anteriores a esos
anteriores = por_celda[f"ventas_ult{VENTANA_MESES}m"].shift(VENTANA)
panel[f"ventas_cambio_ult{VENTANA_MESES}m"] = panel[f"ventas_ult{VENTANA_MESES}m"] - anteriores

# 5c. Precio pasado: mediana del log del precio por m2 de las reventas de la ventana anterior.
# Para cada período t juntamos las ventas de t-1, ..., t-VENTANA y calculamos la mediana.
partes = []
for k in range(1, VENTANA + 1):
    p = reventa[["id_celda", "periodo_idx", "log_precio_m2"]].copy()
    p["periodo_idx"] = p["periodo_idx"] + k       # una venta de t-k "se ve" desde el período t
    partes.append(p)
ventana_precios = pd.concat(partes, ignore_index=True)
ventana_precios = ventana_precios[ventana_precios["periodo_idx"] < n_periodos]
precio = ventana_precios.groupby(["id_celda", "periodo_idx"])["log_precio_m2"].agg(["median", "size"])
precio.columns = [f"log_precio_m2_mediana_ult{VENTANA_MESES}m", f"n_precios_ult{VENTANA_MESES}m"]
del partes, ventana_precios
panel = panel.merge(precio.reset_index(), on=["id_celda", "periodo_idx"], how="left")
panel[f"n_precios_ult{VENTANA_MESES}m"] = panel[f"n_precios_ult{VENTANA_MESES}m"].fillna(0).astype("int32")
# Al principio (2011) la ventana no está completa: el precio y las ventas pasadas quedan vacíos
incompleta = panel["periodo_idx"] < VENTANA
panel.loc[incompleta, f"log_precio_m2_mediana_ult{VENTANA_MESES}m"] = np.nan

# --- Paso 5d: variables de GeoSampa que cambian en el tiempo (de 07_variables_geosampa.py) ---
# Están medidas al 1 de enero de cada año, así que se pegan por celda y año sin "mirar el futuro".
archivo_geosampa = DATA_PROCESSED / "variables_geosampa.parquet"
if archivo_geosampa.exists():
    geosampa = pd.read_parquet(archivo_geosampa)
    panel = panel.merge(geosampa, on=["id_celda", "anio"], how="left")
    print(f"   + {geosampa.shape[1] - 2} variables de GeoSampa")
else:
    print("   OJO: falta variables_geosampa.parquet (correr 07_variables_geosampa.py y volver a correr este)")

# --- Paso 5e: variables de los modelos (candidatas del ITBI, decidido 2026-12-08) -----------
print("Paso 5e: transacciones por tipo y precio de la vivienda...", flush=True)
del itbi, reventa
itbi = pd.read_parquet(DATA_PROCESSED / "itbi_ventas.parquet",
                       columns=["id_celda", "en_grilla", "es_compraventa", "venta_en_lote_madre", "naturaleza",
                                "desc_uso_iptu", "anio_transaccion", "mes_transaccion", "precio_m2",
                                "proporcion_transmitida"])
# Se usa también 2010, para que las primeras filas de 2011 tengan su pasado completo
itbi = itbi[itbi["en_grilla"] & itbi["anio_transaccion"].between(ANIO_INICIO - 1, ANIO_FIN)].copy()
itbi["periodo_idx"] = indice_periodo(itbi["anio_transaccion"], itbi["mes_transaccion"])
itbi = clasificar_itbi(itbi)                      # la regla está en comun.py

# Transacciones del período anterior: {compraventa, remate o ejecución, otras} × {vivienda, comercio, otro}
NOMBRE_TRANSACCION = {"Compraventa": "compraventa", "Remate o ejecución": "remate", "Otras": "otras"}
itbi["grupo"] = (itbi["transaccion_modelo"].map(NOMBRE_TRANSACCION) + "_" + itbi["inmueble_modelo"].str.lower() + "_lag1")
grupos = [f"{t}_{i}_lag1" for t in NOMBRE_TRANSACCION.values() for i in ["vivienda", "comercio", "otro"]]
por_tipo = itbi.groupby(["id_celda", "periodo_idx", "grupo"]).size().unstack(fill_value=0)[grupos].reset_index()
por_tipo["periodo_idx"] += 1                      # una transacción de t-1 "se ve" desde el período t
panel = panel.merge(por_tipo, on=["id_celda", "periodo_idx"], how="left")
panel[grupos] = panel[grupos].fillna(0).astype("int16")
# Control: las tres columnas de compraventas tienen que sumar lo mismo que ventas_lag1
suma = panel[[g for g in grupos if g.startswith("compraventa")]].sum(axis=1)
assert (suma == panel["ventas_lag1"])[panel["ventas_lag1"].notna()].all()

# Precio de la vivienda. Solo compraventas del inmueble COMPLETO: si se vende una parte (8,5% de los casos), el
# valor pagado es por esa parte, pero el área es la total, y el precio por m2 sale muy bajo.
vivienda = itbi[itbi["es_compraventa"] & (itbi["tipo_inmueble"] == "Vivienda") & (itbi["precio_m2"] > 0)
                & itbi["proporcion_transmitida"].between(99.5, 100.5)].copy()
limites = vivienda.groupby("anio_transaccion")["precio_m2"].quantile(list(PERCENTILES_PRECIO)).unstack()
vivienda = vivienda[vivienda["precio_m2"].between(vivienda["anio_transaccion"].map(limites[PERCENTILES_PRECIO[0]]),
                                                  vivienda["anio_transaccion"].map(limites[PERCENTILES_PRECIO[1]]))]
# Relativo a la ciudad: a cada venta se le resta la mediana de la ciudad en ese mismo período (saca la inflación).
# En logaritmos: 0 = igual que la ciudad; 0,10 = aproximadamente 10% más cara.
log_precio = np.log(vivienda["precio_m2"])
vivienda["relativo"] = log_precio - log_precio.groupby(vivienda["periodo_idx"]).transform("median")
# Para cada período: la mediana de las ventas de los 12 meses anteriores en la celda
ventana = pd.concat([vivienda[["id_celda", "relativo"]].assign(periodo_idx=vivienda["periodo_idx"] + k)
                     for k in range(1, VENTANA + 1)])
precio_vivienda = ventana.groupby(["id_celda", "periodo_idx"])["relativo"].median()
panel = panel.merge(precio_vivienda.rename(f"precio_vivienda_rel_ult{VENTANA_MESES}m").astype("float32").reset_index(),
                    on=["id_celda", "periodo_idx"], how="left")
del itbi, vivienda, ventana

# --- Paso 6: indicadoras y guardado --------------------------------------------------
panel["pandemia"] = panel["anio"].isin(ANIOS_PANDEMIA)
# ¿Esta fila sirve para entrenar/evaluar? Necesita el crimen actual y el crimen pasado completos
panel["fila_utilizable"] = panel["crimen_total"].notna() & panel[f"crimen_total_ult{VENTANA_MESES}m"].notna()
# Para los MODELOS alcanza con el período anterior: se pierden menos filas (decidido 2026-12-08)
panel["fila_modelo"] = panel["crimen_total"].notna() & panel["crimen_total_lag1"].notna()

PANEL.parent.mkdir(parents=True, exist_ok=True)      # la base final va en su propia carpeta
panel.to_parquet(PANEL, index=False)
print(f"Guardado: {PANEL.name} · {len(panel):,} filas · {panel.shape[1]} columnas")

# Resumen rápido para revisar
resumen = panel.groupby("anio").agg(
    crimen_total=("crimen_total", "sum"),
    ventas=("ventas", "sum"),
    ventas_obra_nueva=("ventas_obra_nueva", "sum"),
    filas_utilizables=("fila_utilizable", "sum"),
    filas_modelo=("fila_modelo", "sum"),
    pct_celdas_con_precio=(f"log_precio_m2_mediana_ult{VENTANA_MESES}m", lambda s: round(100 * s.notna().mean(), 1)),
)
print(resumen.to_string())
for columna in ["fila_utilizable", "fila_modelo"]:
    print(f"{columna}: {int(panel[columna].sum()):,} filas ({panel.loc[panel[columna], 'periodo_idx'].nunique()} períodos)")
