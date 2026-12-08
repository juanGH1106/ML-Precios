# =============================================================================
# 13_arboles.py
# Random Forest y gradient boosting: ¿predicen mejor que los modelos lineales? ¿Les sirven los datos inmobiliarios?
# Los árboles pueden encontrar relaciones que una recta no ve: umbrales ("recién a partir de 5 ventas...") y
# combinaciones ("los remates importan solo si además subió el crimen").
#
# Todo es igual que en 11_modelos.py (está en comun_modelos.py): mismas filas, mismas 56 variables sin efecto fijo ni
# dummy de 2020, mismos años de prueba y mismas medidas. 2022 no se carga.
#
# Cada modelo se corre de tres formas:
#   * con datos inmobiliarios: las 56 variables
#   * solo crimen pasado: 2 variables
#   * placebo: las 56, pero con los datos inmobiliarios MEZCLADOS al azar entre celdas. No tienen información. Sirve
#     porque un árbol con muchas variables es más "cauto", y eso solo ya puede bajar el error. Si con los datos
#     verdaderos no le va mejor que con los mezclados, los datos inmobiliarios no aportan nada.
#
# La configuración se elige igual que en los otros modelos: la de menor error promedio en las cuatro pruebas.
# Como los árboles tienen una parte de azar, el modelo final promedia 3 corridas.
#
# Cómo correrlo (desde la raíz del repo):   python codes/13_arboles.py      (tarda cerca de una hora)
# Antes hay que haber corrido: 11_modelos.py (para el gráfico que compara todos los modelos)
#
# Resultado (en data/processed/modelos/): arboles_semestre.csv (los modelos finales) y arboles_configuraciones_semestre.csv
# (todo lo que se probó). Y el gráfico con_y_sin_itbi_semestre, en Presentacion/nueva/figuras/.
# =============================================================================

# --- Paso 0: librerías -------------------------------------------------------
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # dibuja sin abrir ventanas
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from comun import DATA_PROCESSED, FIGURAS, NIVEL
from comun_modelos import ANIOS_PRUEBA, OBJETIVO, CRIMEN, CANDIDATAS, panel, preparar, medir, tabla_comparacion

# --- Paso 1: parámetros ------------------------------------------------------
SEMILLAS = [1234, 1235, 1236]               # tres corridas; siempre las mismas, para que dé igual en cualquier compu
CON, SIN, PLACEBO = "con datos inmobiliarios", "solo crimen pasado", "datos inmobiliarios mezclados"
FILAS_POR_ARBOL = 100_000                   # cada árbol ve 100 mil filas al azar y, en cada división, un tercio de las variables
# Random Forest: promedio de muchos árboles grandes
N_ARBOLES_RF, HOJAS_RF = 50, [5, 20, 50]    # hojas: mínimo de filas en cada una (menos = árbol más detallado)
# Gradient boosting: árboles chicos en cadena; cada uno corrige un poco (5%) los errores de los anteriores.
# Se usa la versión clásica, con valores exactos. La rápida (HistGradientBoosting) agrupa cada variable en 255 tramos y
# pone todas las celdas con muchísimos delitos en el mismo: acá predice mucho peor (error de 5,2).
PASO_GB, MAX_ARBOLES_GB, HOJA_GB = 0.05, 200, 20
PROFUNDIDADES_GB = [2, 4, 6]                # cuántas preguntas seguidas hace cada árbol (la cantidad de árboles también se elige)


# --- Paso 2: los dos modelos ----------------------------------------------------------
def random_forest(X, y, X_prueba, hoja, semilla):
    modelo = RandomForestRegressor(N_ARBOLES_RF, min_samples_leaf=hoja, max_samples=FILAS_POR_ARBOL, random_state=semilla,
                                   max_features=max(1, X.shape[1] // 3), n_jobs=-1).fit(X, y)
    return {f"hojas de {hoja}": modelo.predict(X_prueba)}


def gradient_boosting(X, y, X_prueba, profundidad, semilla):
    """Devuelve una predicción cada 10 árboles, para poder elegir cuántos usar."""
    modelo = GradientBoostingRegressor(learning_rate=PASO_GB, n_estimators=MAX_ARBOLES_GB, max_depth=profundidad,
                                       min_samples_leaf=HOJA_GB, subsample=FILAS_POR_ARBOL / len(X),
                                       max_features=max(1, X.shape[1] // 3), random_state=semilla).fit(X, y)
    return {f"profundidad {profundidad}, {n} árboles": p.astype("float32")
            for n, p in enumerate(modelo.staged_predict(X_prueba), start=1) if n % 10 == 0}


def correr(anio, tareas):
    """Corre una lista de tareas (modelo, conjunto de variables, parámetro, semilla) para un año de prueba."""
    entrenar, probar, nivel_celda = preparar(anio)
    y = entrenar[OBJETIVO].to_numpy()
    azar = np.random.default_rng(SEMILLAS[0])
    matrices = {}
    for conjunto in {t[1] for t in tareas}:
        matrices[conjunto] = [d[CRIMEN if conjunto == SIN else CANDIDATAS].to_numpy("float32") for d in (entrenar, probar)]
        if conjunto == PLACEBO:             # se mezclan las filas del ITBI; el crimen pasado (las 2 primeras columnas) queda igual
            for m in matrices[conjunto]:
                m[:, len(CRIMEN):] = m[azar.permutation(len(m)), len(CRIMEN):]
    filas = panel.loc[probar.index]
    efecto_fijo = nivel_celda.loc[filas["id_celda"]].to_numpy()             # se suma de vuelta al final
    del entrenar, probar
    inicio, salida = time.time(), {}
    una = lambda f, c, parametro, semilla: f(matrices[c][0], y, matrices[c][1], parametro, semilla)
    bosques, cadenas = ([t for t in tareas if t[0] is f] for f in (random_forest, gradient_boosting))
    for t, r in zip(bosques + cadenas, [una(*t) for t in bosques]           # Random Forest ya usa todos los núcleos
                    + Parallel(n_jobs=-1, backend="threading")(delayed(una)(*t) for t in cadenas)):
        salida |= {(t[0].__name__, t[1], configuracion, t[3]): efecto_fijo + p for configuracion, p in r.items()}
    print(f"   {anio}: {len(tareas)} modelos en {(time.time() - inicio) / 60:.0f} minutos", flush=True)
    return filas, salida


# --- Paso 3: elegir la configuración (una corrida) ---------------------------------------
print("\nPaso 3: probando configuraciones...", flush=True)
tareas = ([(random_forest, c, h, SEMILLAS[0]) for c in (CON, SIN) for h in HOJAS_RF]
          + [(gradient_boosting, c, p, SEMILLAS[0]) for c in (CON, SIN) for p in PROFUNDIDADES_GB])
guardado, errores = {}, []
for anio in ANIOS_PRUEBA:
    filas, guardado[anio] = correr(anio, tareas)
    errores += [{"modelo": m, "variables": c, "configuracion": k, "anio": anio, "rmse": medir(filas, p)["rmse"]}
                for (m, c, k, _), p in guardado[anio].items()]
configuraciones = pd.DataFrame(errores).pivot(index=["modelo", "variables", "configuracion"], columns="anio", values="rmse")
configuraciones["promedio"] = configuraciones.mean(axis=1)
elegida = configuraciones["promedio"].groupby(["modelo", "variables"]).idxmin()
print(configuraciones.loc[elegida].round(3).to_string())

# --- Paso 4: el modelo final promedia 3 corridas; se suma el placebo ------------------------
print("\nPaso 4: modelos finales...", flush=True)
funciones = {f.__name__: f for f in (random_forest, gradient_boosting)}
NOMBRE = {"random_forest": "Random Forest", "gradient_boosting": "Gradient boosting"}
parametro = lambda configuracion: int("".join(c for c in configuracion.split(",")[0] if c.isdigit()))
tareas, finales = [], []
for (m, c, configuracion) in elegida:
    tareas += [(funciones[m], c, parametro(configuracion), s) for s in SEMILLAS[1:]]
    finales.append((m, c, configuracion))
    if c == CON:                            # el placebo usa la misma configuración que los datos verdaderos
        tareas += [(funciones[m], PLACEBO, parametro(configuracion), s) for s in SEMILLAS]
        finales.append((m, PLACEBO, configuracion))
resultados, corridas = [], []
for anio in ANIOS_PRUEBA:
    filas, nuevas = correr(anio, tareas)
    todas = guardado.pop(anio) | nuevas
    for m, c, configuracion in finales:
        tres = [todas[m, c, configuracion, s] for s in SEMILLAS]
        resultados.append({"modelo": f"{NOMBRE[m]} ({c})", "anio": anio} | medir(filas, np.mean(tres, axis=0)))
        corridas += [{"modelo": f"{NOMBRE[m]} ({c})", "semilla": s, "rmse": medir(filas, p)["rmse"]} for s, p in zip(SEMILLAS, tres)]
comparacion = tabla_comparacion(resultados)
por_corrida = pd.DataFrame(corridas).groupby(["modelo", "semilla"])["rmse"].mean().unstack()
comparacion["corrida_minima"], comparacion["corrida_maxima"] = por_corrida.min(axis=1), por_corrida.max(axis=1)
print("\nError de cada modelo y delitos en el 5% de celdas con más riesgo previsto (y cuánto cambia entre corridas):")
print(comparacion.round(3).to_string())
salida = DATA_PROCESSED / "modelos"
configuraciones.round(4).to_csv(salida / f"arboles_configuraciones_{NIVEL}.csv")
comparacion.round(4).to_csv(salida / f"arboles_{NIVEL}.csv")
print(f"\nGuardado en {salida}")

# --- Paso 5: gráfico: todos los modelos, con y sin datos inmobiliarios ------------------------
error = pd.concat([pd.read_csv(salida / f"{archivo}_{NIVEL}.csv", index_col=0)["promedio"] for archivo in ("comparacion", "arboles")])
FILAS = [("OLS", "Solo crimen pasado", "OLS con todas las candidatas", None),
         ("Lasso", "Lasso (solo crimen pasado)", "Lasso", None), ("Ridge", "Ridge (solo crimen pasado)", "Ridge", None)]
FILAS += [(m, f"{m} ({SIN})", f"{m} ({CON})", f"{m} ({PLACEBO})") for m in ("Random Forest", "Gradient boosting")]
TIPOS = [("Solo crimen pasado", "#8a8a8a", "#8a8a8a"), ("Con datos inmobiliarios", "#257de0", "#257de0"),
         ("Con datos inmobiliarios mezclados (placebo)", "white", "#257de0")]
plt.rcParams.update({"font.size": 8, "text.color": "#191919", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#191919"})
sin_modelo = error.iloc[0]
fig, eje = plt.subplots(figsize=(5.6, 2.6), layout="constrained")
eje.axvline(sin_modelo, color="#8a8a8a", linewidth=1, linestyle=(0, (4, 3)), zorder=0)
eje.text(sin_modelo - 0.0015, -0.42, f"Sin modelo: {sin_modelo:.2f}".replace(".", ","), ha="right", va="center", color="#666666")
for i, (_, *versiones) in enumerate(FILAS):
    eje.plot(error[versiones[:2]], [i, i], color="#d0d0d0", linewidth=2, zorder=1)           # une "con" y "sin"
    for (nombre, relleno, borde), v in zip(TIPOS, versiones):
        if v:                               # el placebo va un poco más abajo, para que no tape a los otros puntos
            eje.scatter(error[v], i + (0.22 if relleno == "white" else 0), s=42, color=relleno, edgecolors=borde,
                        linewidths=1.2, zorder=3, label=nombre if i == len(FILAS) - 1 else None)
eje.set_yticks(range(len(FILAS)), [f[0] for f in FILAS])
eje.set_ylim(len(FILAS) - 0.5, -0.7)
eje.xaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
eje.set_xlabel("Error promedio en las cuatro pruebas (más a la izquierda, mejor)")
fig.legend(loc="outside upper center", ncols=3, fontsize=7, frameon=False, handletextpad=0.1, columnspacing=1)
eje.spines[["top", "right", "left"]].set_visible(False)
eje.spines["bottom"].set_color("#b0b0b0")
eje.tick_params(length=0)
for extension in ["pdf", "png"]:
    fig.savefig(FIGURAS / f"con_y_sin_itbi_{NIVEL}.{extension}", dpi=400)
