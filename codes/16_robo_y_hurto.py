# =============================================================================
# 16_robo_y_hurto.py
# ¿Cambia el resultado si predecimos los robos y los hurtos por separado, en vez de todos los delitos juntos?
# Pregunta de Ignacio (2026-12-10: "¿reduce el error si se centran en delitos a la propiedad?") y de Juan (2026-12-11).
#
# Robo (roubo) = con violencia o amenaza. Hurto (furto) = sin violencia. Juntos son el 98,6% de los delitos.
# Ojo: por separado son menos estables que el total. La SSP pasa delitos de una etiqueta a otra entre años
# (ej. 2014: suben los robos y bajan los hurtos; 2018: robos muy bajos). Por eso el TP predice el total.
#
# Todo igual que en 11 y 13 (comun_modelos.py): mismas filas, efecto fijo de celda, dummy de 2020, estandarizar,
# las 54 variables del ITBI, años de prueba 2016, 2019, 2020 y 2021, y 2022 sin usar. Lo único que cambia es qué se
# predice: robos, hurtos (y el total, para chequear que da lo mismo que en 11). El crimen pasado es el del mismo tipo.
#
# Cómo correrlo (desde la raíz del repo):
#   python codes/16_robo_y_hurto.py              → modelos lineales (~3 min) y Random Forest (~40 min)
#   python codes/16_robo_y_hurto.py lineales     → solo los lineales
#   python codes/16_robo_y_hurto.py arboles      → solo el Random Forest
# Antes hay que haber corrido: 00_grilla.py, 01_crimen_spsafe.py y 05_panel.py
# Resultado: data/processed/modelos/robo_y_hurto_<lineales|arboles>_<nivel>.csv
# =============================================================================

# --- Paso 0: librerías ----------------------------------------------------------
import sys
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from comun import DATA_PROCESSED, PANEL, NIVEL, ANIO_INICIO, ANIO_FIN, ANIO_GUARDADO, indice_periodo, coordenadas_por_defecto
import comun_modelos as cm

QUE_CORRER = sys.argv[1] if len(sys.argv) > 1 else "todo"
LAMBDAS = np.geomspace(100, 0.0001, 121)          # las mismas penalizaciones que en 11
SEMILLAS, N_ARBOLES, HOJA, FILAS_POR_ARBOL = [1234, 1235, 1236], 50, 20, 100_000     # el Random Forest de 13
SALIDA = DATA_PROCESSED / "modelos"
ITBI = cm.CANDIDATAS[len(cm.CRIMEN):]             # las 54 variables del ITBI (todo menos el crimen pasado)

# --- Paso 1: contar robos y hurtos por celda y período (con las mismas reglas que 05_panel.py) ---------------------
print("Paso 1: contando robos y hurtos...", flush=True)
crimen = pd.read_parquet(DATA_PROCESSED / "crimen_sp_geo.parquet",
                         columns=["id_celda", "anio", "mes", "es_delito", "delito_grupo",
                                  "lat", "lon", "logradouro", "delegacia_circunscricao"])
crimen = crimen[crimen["anio"].between(ANIO_INICIO, ANIO_FIN)]
excluir, _, _ = coordenadas_por_defecto(crimen)    # se calcula con 2011–2022, igual que en el panel...
crimen = crimen[~excluir & crimen["es_delito"] & (crimen["anio"] < ANIO_GUARDADO)]   # ...y después se saca 2022
crimen["robo"] = crimen["delito_grupo"].eq("roubo").astype(int)
crimen["hurto"] = crimen["delito_grupo"].eq("furto").astype(int)
crimen["periodo_idx"] = indice_periodo(crimen["anio"], crimen["mes"])
conteo = crimen.groupby(["id_celda", "periodo_idx"])[["robo", "hurto"]].sum().reset_index()
del crimen

# Todas las celdas × todos los períodos (sin 2022), para poder mirar el período anterior de cada celda
todo = pd.read_parquet(PANEL, columns=["id_celda", "periodo_idx", "crimen_faltante", "crimen_total"],
                       filters=[("anio", "<", ANIO_GUARDADO)])
todo = todo.merge(conteo, on=["id_celda", "periodo_idx"], how="left").sort_values(["id_celda", "periodo_idx"])
for tipo in ["robo", "hurto"]:
    todo[tipo] = todo[tipo].fillna(0).astype("float64")
    todo.loc[todo["crimen_faltante"], tipo] = np.nan        # 2013 y 2017: vacíos, no cero (como el total)
# Chequeo: robos + hurtos no pueden ser más que el total
assert (todo["crimen_total"].isna() | (todo["robo"] + todo["hurto"] <= todo["crimen_total"])).all()
por_celda = todo.groupby("id_celda")
for tipo in ["robo", "hurto"]:
    todo[f"{tipo}_lag1"] = por_celda[tipo].shift(1)          # semestre anterior
    todo[f"{tipo}_lag2"] = por_celda[tipo].shift(2)          # anteúltimo
columnas = [f"{t}{s}" for t in ["robo", "hurto"] for s in ["", "_lag1", "_lag2"]]
cm.panel = cm.panel.merge(todo[["id_celda", "periodo_idx"] + columnas], on=["id_celda", "periodo_idx"], how="left")
for tipo in ["robo", "hurto"]:
    cm.panel[f"{tipo}_sin_modelo"] = (cm.panel[f"{tipo}_lag1"] + cm.panel[f"{tipo}_lag2"]) / 2     # antes de rellenar
    cm.panel[f"{tipo}_lag2"] = cm.panel[f"{tipo}_lag2"].fillna(cm.panel[f"{tipo}_lag1"])         # como en comun_modelos
cm.panel["crimen_total_sin_modelo"] = cm.panel["crimen_total_ult12m"] / 2
del todo
total = cm.panel[["crimen_total", "robo", "hurto"]].sum()
print(f"   en las filas de los modelos: {total['robo'] / total['crimen_total']:.1%} robos y "
      f"{total['hurto'] / total['crimen_total']:.1%} hurtos")

OBJETIVOS = {"Todos los delitos": "crimen_total", "Robos": "robo", "Hurtos": "hurto"}


def crimen_pasado(objetivo):
    return ["crimen_total_lag1", "crimen_total_lag2"] if objetivo == "crimen_total" else [f"{objetivo}_lag1", f"{objetivo}_lag2"]


# --- Paso 2: modelos lineales ---------------------------------------------------------
# Sin modelo · OLS solo con crimen pasado (lo que eligió mejor conjunto en 11) · OLS con las 56 · Ridge con las 56 y
# Ridge solo con crimen pasado (penalización elegida por el error promedio en las cuatro pruebas, como en 11)
if QUE_CORRER in ("todo", "lineales"):
    print("Paso 2: modelos lineales...", flush=True)
    resultados = []
    for nombre, objetivo in OBJETIVOS.items():
        cm.OBJETIVO = objetivo                              # preparar y medir usan esta variable
        pasado = crimen_pasado(objetivo)
        variables = pasado + ITBI
        ridge, prueba = {}, {}
        for anio in cm.ANIOS_PRUEBA:
            entrenar, probar, nivel_celda = cm.preparar(anio, variables)
            filas = cm.panel.loc[probar.index]
            base = nivel_celda.loc[filas["id_celda"]].to_numpy()
            X, y, X_prueba = entrenar[variables].to_numpy(), entrenar[objetivo].to_numpy(), probar[variables].to_numpy()
            XX, Xy, n = X.T @ X, X.T @ y, len(X)
            predicciones = {"Sin modelo": filas[f"{objetivo}_sin_modelo"].to_numpy()}
            for etiqueta, j in [("OLS, solo crimen pasado", [0, 1]), ("OLS, con ITBI", list(range(len(variables))))]:
                b = np.linalg.pinv(XX[np.ix_(j, j)], rcond=1e-9, hermitian=True) @ Xy[j]
                predicciones[etiqueta] = base + X_prueba[:, j] @ b
            for etiqueta, j in [("Ridge, solo crimen pasado", [0, 1]), ("Ridge, con ITBI", list(range(len(variables))))]:
                A, c = XX[np.ix_(j, j)], Xy[j]
                coeficientes = np.array([np.linalg.solve(A / n + l * np.eye(len(j)), c / n) for l in LAMBDAS])
                prediccion = base[:, None] + X_prueba[:, j] @ coeficientes.T          # una columna por λ
                ridge[etiqueta, anio] = coeficientes, np.sqrt(((filas[objetivo].to_numpy()[:, None] - prediccion) ** 2).mean(axis=0))
                del prediccion
            prueba[anio] = filas, base, X_prueba
            resultados += [{"objetivo": nombre, "modelo": m, "anio": anio} | cm.medir(filas, p) for m, p in predicciones.items()]
            del entrenar, probar, X
        # Ridge: la penalización con menor error promedio en las cuatro pruebas
        for etiqueta, j in [("Ridge, solo crimen pasado", [0, 1]), ("Ridge, con ITBI", list(range(len(variables))))]:
            mejor = int(np.mean([ridge[etiqueta, a][1] for a in cm.ANIOS_PRUEBA], axis=0).argmin())
            print(f"   {nombre} · {etiqueta}: λ = {LAMBDAS[mejor]:.4f}")
            for a in cm.ANIOS_PRUEBA:
                filas, base, X_prueba = prueba[a]
                p = base + X_prueba[:, j] @ ridge[etiqueta, a][0][mejor]
                resultados.append({"objetivo": nombre, "modelo": etiqueta, "anio": a} | cm.medir(filas, p))
        del ridge, prueba
    tabla = pd.concat({o: cm.tabla_comparacion([r for r in resultados if r["objetivo"] == o]) for o in OBJETIVOS})
    tabla.to_csv(SALIDA / f"robo_y_hurto_lineales_{NIVEL}.csv")
    print(tabla.round(3).to_string())

# --- Paso 3: Random Forest con y sin ITBI (como 13: hojas de 20, promedio de 3 corridas) --------------------------
if QUE_CORRER in ("todo", "arboles"):
    print("Paso 3: Random Forest...", flush=True)
    resultados = []
    for nombre, objetivo in [("Robos", "robo"), ("Hurtos", "hurto")]:
        cm.OBJETIVO = objetivo
        pasado = crimen_pasado(objetivo)
        for anio in cm.ANIOS_PRUEBA:
            inicio = time.time()
            entrenar, probar, nivel_celda = cm.preparar(anio, pasado + ITBI)
            filas = cm.panel.loc[probar.index]
            base = nivel_celda.loc[filas["id_celda"]].to_numpy()
            y = entrenar[objetivo].to_numpy()
            for etiqueta, variables in [("Random Forest, solo crimen pasado", pasado), ("Random Forest, con ITBI", pasado + ITBI)]:
                X, X_prueba = entrenar[variables].to_numpy("float32"), probar[variables].to_numpy("float32")
                prediccion = np.mean([RandomForestRegressor(N_ARBOLES, min_samples_leaf=HOJA, max_samples=FILAS_POR_ARBOL,
                                                            max_features=max(1, X.shape[1] // 3), random_state=s,
                                                            n_jobs=-1).fit(X, y).predict(X_prueba) for s in SEMILLAS], axis=0)
                resultados.append({"objetivo": nombre, "modelo": etiqueta, "anio": anio} | cm.medir(filas, base + prediccion))
                del X, X_prueba
            del entrenar, probar
            print(f"   {nombre} {anio}: {(time.time() - inicio) / 60:.0f} min", flush=True)
    tabla = pd.concat({o: cm.tabla_comparacion([r for r in resultados if r["objetivo"] == o]) for o in ["Robos", "Hurtos"]})
    tabla.to_csv(SALIDA / f"robo_y_hurto_arboles_{NIVEL}.csv")
    print(tabla.round(3).to_string())
