# =============================================================================
# comun_modelos.py
# Lo que comparten TODOS los modelos (11_modelos.py y 13_arboles.py): las mismas filas, las mismas 56 variables, los
# mismos años de prueba, la misma preparación de los datos y las mismas medidas. Así la comparación es justa.
# No se corre solo: los otros scripts lo "importan".
#
# Regla: se entrena con el pasado y se prueba en el futuro. 2022 queda guardado: ni siquiera se carga.
# =============================================================================
import numpy as np
import pandas as pd
from comun import PANEL, NIVEL, ANIO_DUMMY, ANIO_GUARDADO, ETIQUETAS_ITBI

ANIOS_PRUEBA = [2016, 2019, 2020, 2021]     # en cada uno se prueba; se entrena con todos los años anteriores
SHARE_CELDAS = 0.05                         # para la segunda medida: el 5% de celdas con más delitos previstos
OBJETIVO = "crimen_total"

# --- Las 56 candidatas -------------------------------------------------
CRIMEN = ["crimen_total_lag1", "crimen_total_lag2"]               # último semestre y anteúltimo
TRANSACCIONES, INMUEBLES = ["compraventa", "remate", "otras"], ["vivienda", "comercio", "otro"]
CRUCES = [f"{t}_{i}_lag1" for t in TRANSACCIONES for i in INMUEBLES]    # ej. remate_vivienda_lag1 ("remate" = remate o ejecución)
PRECIO = ["precio_vivienda_rel_ult12m"]

panel = pd.read_parquet(PANEL, columns=["id_celda", "anio", "periodo_idx", "fila_modelo", OBJETIVO, "crimen_total_ult12m"]
                        + CRIMEN + CRUCES + PRECIO + list(ETIQUETAS_ITBI), filters=[("anio", "<", ANIO_GUARDADO)])
panel = panel[panel["fila_modelo"]].reset_index(drop=True)
# En 2011, 2014 y 2018 no hay dato del anteúltimo período (cae en un año sin crimen): se repite el último,
# así no se pierden esas filas
panel["crimen_total_lag2"] = panel["crimen_total_lag2"].fillna(panel["crimen_total_lag1"])
# Los 6 totales: por tipo de transacción (sumando inmuebles) y por tipo de inmueble (sumando transacciones)
suma_de = {f"{t}_total_lag1": [f"{t}_{i}_lag1" for i in INMUEBLES] for t in TRANSACCIONES}
suma_de |= {f"total_{i}_lag1": [f"{t}_{i}_lag1" for t in TRANSACCIONES] for i in INMUEBLES}
for total, partes in suma_de.items():
    panel[total] = panel[partes].sum(axis=1)
TOTALES = list(suma_de)
CANDIDATAS = CRIMEN + CRUCES + TOTALES + PRECIO + list(ETIQUETAS_ITBI)
I_CRIMEN = [CANDIDATAS.index(c) for c in CRIMEN]
panel[[OBJETIVO] + CANDIDATAS] = panel[[OBJETIVO] + CANDIDATAS].astype("float64")
print(f"{len(panel):,} filas: {panel['id_celda'].nunique():,} celdas × {panel['periodo_idx'].nunique()} períodos ({NIVEL}s, "
      f"sin {ANIO_GUARDADO}) · {len(CANDIDATAS)} candidatas")


# --- Preparar los datos --------------------------------------------------
def preparar(anio_prueba, candidatas=None):
    """Separa entrenamiento (todos los años anteriores) y prueba, saca el efecto fijo y la dummy, y estandariza.
    Todo se calcula SOLO con el entrenamiento: si no, se filtraría el futuro.
    candidatas: qué variables preparar. Si no se dice nada, las 56 de siempre (14_construccion.py usa otras)."""
    variables = CANDIDATAS if candidatas is None else candidatas
    columnas = [OBJETIVO] + variables
    entrenar, probar = panel[panel["anio"] < anio_prueba], panel[panel["anio"] == anio_prueba]
    promedio = entrenar.groupby("id_celda")[columnas].mean()        # el efecto fijo: un promedio por celda
    preparados = []
    for filas in [entrenar, probar]:
        desvio = filas[columnas] - promedio.loc[filas["id_celda"]].to_numpy()
        preparados.append(desvio.fillna(0))         # vacío (no hubo ventas) → igual al promedio de la celda
    # Dummy de 2020: siempre está en el modelo, no compite con las candidatas. Solo actúa cuando 2020 está en el
    # entrenamiento (pruebas 2021 y 2022). Para predecir el propio 2020 no sirve: antes siempre vale cero.
    es_dummy = (entrenar["anio"] == ANIO_DUMMY).to_numpy(dtype=float)
    efecto_dummy = pd.Series(0.0, index=columnas)
    if es_dummy.any():
        dummy = es_dummy - es_dummy.mean()          # sin efecto fijo (todas las celdas tienen los mismos períodos)
        efecto_dummy = (preparados[0].T @ dummy) / (dummy @ dummy)
        preparados[0] = preparados[0] - np.outer(dummy, efecto_dummy)           # teorema FWL
        preparados[1] = preparados[1] + es_dummy.mean() * efecto_dummy          # en la prueba la dummy vale cero
    escala = preparados[0][variables].std()
    for datos in preparados:
        datos[variables] /= escala
    # "Nivel" de cada celda: lo que predice el modelo si las candidatas están en su promedio
    return *preparados, promedio[OBJETIVO] - es_dummy.mean() * efecto_dummy[OBJETIVO]


# --- Medir -------------------------------------------------------------------------
def medir(filas, prediccion):
    """Dos medidas: el error (raíz del error cuadrático medio) y qué parte de los delitos cae en el 5% de celdas con más
    delitos previstos para ese período."""
    puesto = pd.Series(prediccion, index=filas.index).groupby(filas["periodo_idx"]).rank(ascending=False, method="first")
    en_el_top = puesto <= SHARE_CELDAS * filas["id_celda"].nunique()
    return {"rmse": np.sqrt(np.mean((filas[OBJETIVO] - prediccion) ** 2)),
            "capturados_5pct": filas.loc[en_el_top, OBJETIVO].sum() / filas[OBJETIVO].sum()}


def tabla_comparacion(resultados):
    """Una fila por modelo: el error en cada año de prueba, el promedio y los delitos capturados."""
    resultados = pd.DataFrame(resultados)
    tabla = resultados.pivot(index="modelo", columns="anio", values="rmse").loc[resultados["modelo"].unique()]
    tabla["promedio"] = tabla.mean(axis=1)
    tabla["capturados_5pct"] = resultados.groupby("modelo")["capturados_5pct"].mean()
    return tabla
