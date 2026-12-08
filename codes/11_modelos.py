# =============================================================================
# 11_modelos.py
# Busca el mejor modelo lineal para predecir los delitos de cada celda en el próximo semestre.
# Hace los pasos 1 a 5 de la diapositiva "¿Cómo elegimos el mejor modelo?":
#   1) predecir sin modelo, para comparar: el promedio de los últimos dos semestres de la celda
#   2) armar las 18 variables candidatas: crimen pasado, transacciones del semestre anterior y precio
#   3) preparar los datos: sacar el efecto fijo de cada celda y la dummy de 2020, y estandarizar
#   4) mejor conjunto: probar TODAS las combinaciones de candidatas con OLS
#   5) Lasso y Ridge, con las mismas variables y los mismos años
# Los árboles todavía no están (ver CLAUDE.md).
#
# Regla: se entrena con el pasado y se prueba en el futuro. 2022 queda guardado: ni siquiera se carga.
#
# Cómo correrlo (desde la raíz del repo):   python codes/11_modelos.py
# Antes no hay que correr nada: usa data/processed/final/panel_semestre.parquet, que está en git.
# Con trimestres (robustez): cambiar NIVEL en comun.py.
#
# Resultado (en data/processed/modelos/; terminan en _semestre o _trimestre):
#   comparacion      -> el error de cada modelo en cada año de prueba
#   mejor_conjunto   -> el mejor modelo de cada tamaño (1 variable, 2 variables, ...)
#   lasso_ridge      -> el error con cada penalización
#   coeficientes     -> los coeficientes de cada modelo, estimado con todos los años hasta 2021
# Y dos gráficos: el error según la cantidad de variables, en Presentacion/nueva/figuras/ (mejor_conjunto_semestre),
# y el de Lasso y Ridge (lasso_ridge_semestre).
# =============================================================================

# --- Paso 0: librerías -------------------------------------------------------
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # dibuja sin abrir ventanas
import matplotlib.pyplot as plt
from sklearn.linear_model import lasso_path
from comun import DATA_PROCESSED, PANEL, FIGURAS, NIVEL, PERIODOS_POR_ANIO, ANIO_DUMMY, ANIO_GUARDADO

# --- Paso 1: parámetros ------------------------------------------------------
ANIOS_PRUEBA = [2016, 2019, 2020, 2021]     # en cada uno se prueba; se entrena con todos los años anteriores
SHARE_CELDAS = 0.05                         # para la segunda medida: el 5% de celdas con más delitos previstos
OBJETIVO = "crimen_total"
LAMBDAS = np.geomspace(100, 0.0001, 121)    # penalizaciones a probar en Lasso y Ridge, de mucha a casi nada (0 = OLS)

# --- Paso 2: las 18 candidatas -------------------------------------------------
CRIMEN = ["crimen_total_lag1", "crimen_total_lag2"]               # último semestre y anteúltimo
TRANSACCIONES, INMUEBLES = ["compraventa", "remate", "otras"], ["vivienda", "comercio", "otro"]
CRUCES = [f"{t}_{i}_lag1" for t in TRANSACCIONES for i in INMUEBLES]    # ej. remate_vivienda_lag1 ("remate" = remate o ejecución)
PRECIO = ["precio_vivienda_rel_ult12m"]

panel = pd.read_parquet(PANEL, columns=["id_celda", "anio", "periodo_idx", "fila_modelo", OBJETIVO, "crimen_total_ult12m"]
                        + CRIMEN + CRUCES + PRECIO, filters=[("anio", "<", ANIO_GUARDADO)])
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
CANDIDATAS = CRIMEN + CRUCES + TOTALES + PRECIO
panel[[OBJETIVO] + CANDIDATAS] = panel[[OBJETIVO] + CANDIDATAS].astype("float64")
print(f"{len(panel):,} filas: {panel['id_celda'].nunique():,} celdas × {panel['periodo_idx'].nunique()} períodos ({NIVEL}s, "
      f"sin {ANIO_GUARDADO}) · {len(CANDIDATAS)} candidatas")


# --- Paso 3: preparar los datos --------------------------------------------------
def preparar(anio_prueba):
    """Separa entrenamiento (todos los años anteriores) y prueba, saca el efecto fijo y la dummy, y estandariza.
    Todo se calcula SOLO con el entrenamiento: si no, se filtraría el futuro."""
    columnas = [OBJETIVO] + CANDIDATAS
    entrenar, probar = panel[panel["anio"] < anio_prueba], panel[panel["anio"] == anio_prueba]
    promedio = entrenar.groupby("id_celda")[columnas].mean()        # el efecto fijo: un promedio por celda
    preparados = []
    for filas in [entrenar, probar]:
        desvio = filas[columnas] - promedio.loc[filas["id_celda"]].to_numpy()
        preparados.append(desvio.fillna(0))         # precio vacío (no hubo ventas) → igual al promedio de la celda
    # Dummy de 2020: siempre está en el modelo, no compite con las candidatas. Solo actúa cuando 2020 está en el
    # entrenamiento (pruebas 2021 y 2022). Para predecir el propio 2020 no sirve: antes siempre vale cero.
    es_dummy = (entrenar["anio"] == ANIO_DUMMY).to_numpy(dtype=float)
    efecto_dummy = pd.Series(0.0, index=columnas)
    if es_dummy.any():
        dummy = es_dummy - es_dummy.mean()          # sin efecto fijo (todas las celdas tienen los mismos períodos)
        efecto_dummy = (preparados[0].T @ dummy) / (dummy @ dummy)
        preparados[0] = preparados[0] - np.outer(dummy, efecto_dummy)           # teorema FWL
        preparados[1] = preparados[1] + es_dummy.mean() * efecto_dummy          # en la prueba la dummy vale cero
    escala = preparados[0][CANDIDATAS].std()
    for datos in preparados:
        datos[CANDIDATAS] /= escala
    # "Nivel" de cada celda: lo que predice el modelo si las candidatas están en su promedio
    return *preparados, promedio[OBJETIVO] - es_dummy.mean() * efecto_dummy[OBJETIVO]


# --- Paso 4: mejor conjunto --------------------------------------------------------
# 4a. Qué combinaciones probar. Los totales son sumas de los cruces, así que algunas combinaciones repiten
# información (ej. los tres tipos de compraventa y además su total). Esas dan lo mismo que una más chica: se saltean.
basicas = CRIMEN + CRUCES + PRECIO
composicion = np.array([[float(b == c or b in suma_de.get(c, [])) for b in basicas] for c in CANDIDATAS])
combinaciones = {}
for k in range(1, len(basicas) + 1):
    todas = np.array(list(combinations(range(len(CANDIDATAS)), k)))
    combinaciones[k] = todas[np.linalg.matrix_rank(composicion[todas]) == k]
print(f"Combinaciones: {2 ** len(CANDIDATAS):,} en total · {1 + sum(map(len, combinaciones.values())):,} sin repetir información")


# Truco para que sea rápido: OLS no necesita todas las filas, solo las sumas de productos entre variables.
# Se calculan una vez por año de prueba y después cada modelo es instantáneo.
def sumas(datos):
    X, y = datos[CANDIDATAS].to_numpy(), datos[OBJETIVO].to_numpy()
    return X.T @ X, X.T @ y, y @ y


def estimar(XX, Xy, s):
    """Coeficientes de OLS de muchos modelos a la vez. Cada fila de s dice qué variables usa un modelo."""
    return np.linalg.solve(XX[s[:, :, None], s[:, None, :]], Xy[s][:, :, None])[:, :, 0]


def error_cuadrado(b, s, XX, Xy, yy):
    """Suma de los errores al cuadrado de cada modelo: (y - Xb)²."""
    return yy - 2 * (b * Xy[s]).sum(axis=1) + np.einsum("ni,nij,nj->n", b, XX[s[:, :, None], s[:, None, :]], b)


def el_menor(error):
    """Posición del menor error. Si hay empate exacto (ej. un total y dos de sus partes = las tres partes), el primero."""
    return np.flatnonzero(error <= error.min() * (1 + 1e-10))[0]


# Lasso y Ridge (paso 5). Los datos ya vienen SIN el promedio de cada celda: así la penalización no toca los efectos
# fijos. Y estandarizados: así trata a todas las variables por igual.
def penalizar(datos, XX, Xy):
    """Coeficientes de Lasso y de Ridge con cada penalización (una fila por λ). Con todas las candidatas y, para ver si
    los datos inmobiliarios aportan algo, también solo con el crimen pasado."""
    n, resultado = len(datos), {}
    for sufijo, variables in [("", CANDIDATAS), (" (solo crimen pasado)", CRIMEN)]:
        j = [CANDIDATAS.index(v) for v in variables]
        A, c = XX[np.ix_(j, j)], Xy[j]
        lasso, ridge = np.zeros((2, len(LAMBDAS), len(CANDIDATAS)))          # las variables que no entran quedan en cero
        lasso[:, j] = lasso_path(datos[variables].to_numpy(), datos[OBJETIVO].to_numpy(), alphas=LAMBDAS, precompute=A,
                                 Xy=c, tol=1e-8, max_iter=100_000)[1].T
        ridge[:, j] = [np.linalg.solve(A / n + l * np.eye(len(j)), c / n) for l in LAMBDAS]      # la fórmula de la clase
        resultado |= {"Lasso" + sufijo: lasso, "Ridge" + sufijo: ridge}
    return resultado


# 4b. El algoritmo de la clase: para cada tamaño, el mejor modelo en el ENTRENAMIENTO; después se elige el
# tamaño según el error en los años de PRUEBA.
print("\nProbando todas las combinaciones en cada año de prueba...", flush=True)
pruebas, elegidas, rmse, rmse_todas = {}, {}, {}, dict.fromkeys(combinaciones, 0)
penalizados, rmse_lambda = {}, {}
todas_juntas = np.tile(np.arange(len(CANDIDATAS)), (len(LAMBDAS), 1))
for anio in ANIOS_PRUEBA:
    entrenar, probar, nivel_celda = preparar(anio)
    sumas_entrenar, sumas_probar = sumas(entrenar), sumas(probar)
    pruebas[anio] = sumas_entrenar, probar, nivel_celda
    for k, s in combinaciones.items():
        b = estimar(*sumas_entrenar[:2], s)
        mejor = el_menor(error_cuadrado(b, s, *sumas_entrenar))
        rmse_prueba = np.sqrt(error_cuadrado(b, s, *sumas_probar) / len(probar))
        elegidas[k, anio], rmse[k, anio] = s[mejor], rmse_prueba[mejor]
        rmse_todas[k] = rmse_todas[k] + rmse_prueba / len(ANIOS_PRUEBA)
    penalizados[anio] = penalizar(entrenar, *sumas_entrenar[:2])
    for nombre, b in penalizados[anio].items():
        rmse_lambda[nombre, anio] = np.sqrt(error_cuadrado(b, todas_juntas, *sumas_probar) / len(probar))
    del entrenar
tabla = pd.Series(rmse).unstack().rename_axis("variables")
tabla["promedio"] = tabla.mean(axis=1)
tamanio = tabla["promedio"].idxmin()
print(tabla.round(3).to_string())
print(f"Tamaño elegido: {tamanio}")
for anio in ANIOS_PRUEBA:
    tabla[f"elegidas_{anio}"] = [", ".join(CANDIDATAS[j] for j in elegidas[k, anio]) for k in tabla.index]
    print(f"   entrenando hasta {anio - 1}: {tabla.loc[tamanio, f'elegidas_{anio}']}")

# 4c. Otra forma de elegir, como control: la combinación con menor error promedio en las cuatro pruebas
k_directo = min(rmse_todas, key=lambda k: rmse_todas[k].min())
directo = combinaciones[k_directo][el_menor(rmse_todas[k_directo])]
print(f"Menor error promedio entre todas: {rmse_todas[k_directo].min():.4f} con {', '.join(CANDIDATAS[j] for j in directo)}")

# --- Paso 5: Lasso y Ridge: elegir la penalización ------------------------------------
# Misma regla que en mejor conjunto: la de menor error promedio en las cuatro pruebas
curvas = pd.DataFrame(rmse_lambda, index=pd.Index(LAMBDAS, name="lambda"))
promedios = pd.DataFrame({m: curvas[m].mean(axis=1) for m in penalizados[ANIOS_PRUEBA[0]]})
elegido = {m: int(promedios[m].to_numpy().argmin()) for m in promedios}       # la posición del λ elegido
print("\nLasso y Ridge:")
for m, i in elegido.items():
    print(f"   {m:27s} λ = {LAMBDAS[i]:.4f} · error promedio {promedios[m].iloc[i]:.4f} (casi sin penalizar: {promedios[m].iloc[-1]:.4f})")
for anio in ANIOS_PRUEBA:
    print(f"   entrenando hasta {anio - 1}, Lasso deja: {', '.join(np.array(CANDIDATAS)[penalizados[anio]['Lasso'][elegido['Lasso']] != 0])}")

# --- Paso 6: comparar con las predicciones sin modelo --------------------------------
resultados = []
for anio, (sumas_entrenar, probar, nivel_celda) in pruebas.items():
    filas = panel.loc[probar.index]
    efecto_fijo = nivel_celda.loc[filas["id_celda"]].to_numpy()
    predicciones = {"Sin modelo: promedio de los últimos 12 meses": filas["crimen_total_ult12m"].to_numpy() / PERIODOS_POR_ANIO,
                    f"Sin modelo: repetir el último {NIVEL}": filas["crimen_total_lag1"].to_numpy(),
                    "Solo efecto fijo": efecto_fijo}
    modelos = {"Solo crimen pasado": [CANDIDATAS.index(c) for c in CRIMEN], "Mejor conjunto": elegidas[tamanio, anio],
               "Menor error entre todas (control)": directo, "Todas las candidatas": [CANDIDATAS.index(c) for c in basicas]}
    for nombre, s in modelos.items():
        b = estimar(*sumas_entrenar[:2], np.array([s]))[0]
        predicciones[nombre] = efecto_fijo + probar[CANDIDATAS].to_numpy()[:, s] @ b      # se suma de vuelta el efecto fijo
    for nombre, i in elegido.items():
        predicciones[nombre] = efecto_fijo + probar[CANDIDATAS].to_numpy() @ penalizados[anio][nombre][i]
    for nombre, p in predicciones.items():
        # Segunda medida: ¿qué parte de los delitos cae en el 5% de celdas con más delitos previstos para ese período?
        puesto = pd.Series(p, index=filas.index).groupby(filas["periodo_idx"]).rank(ascending=False, method="first")
        en_el_top = puesto <= SHARE_CELDAS * filas["id_celda"].nunique()
        resultados.append({"modelo": nombre, "anio": anio, "rmse": np.sqrt(np.mean((filas[OBJETIVO] - p) ** 2)),
                           "capturados_5pct": filas.loc[en_el_top, OBJETIVO].sum() / filas[OBJETIVO].sum()})
resultados = pd.DataFrame(resultados)
comparacion = resultados.pivot(index="modelo", columns="anio", values="rmse").loc[resultados["modelo"].unique()]
comparacion["promedio"] = comparacion.mean(axis=1)
comparacion["capturados_5pct"] = resultados.groupby("modelo")["capturados_5pct"].mean()
print("\nError de cada modelo (raíz del error cuadrático medio) y qué parte de los delitos cae en el 5% de celdas con más riesgo previsto:")
print(comparacion.round(3).to_string())

# --- Paso 7: los modelos elegidos, estimados con todos los años hasta 2021 (2022 sigue guardado) ----
entrenar, s = preparar(ANIO_GUARDADO)[0], combinaciones[tamanio]
sumas_todo = sumas(entrenar)
b = estimar(*sumas_todo[:2], s)
mejor = el_menor(error_cuadrado(b, s, *sumas_todo))
coeficientes = pd.DataFrame({"Mejor conjunto": pd.Series(b[mejor], index=np.array(CANDIDATAS)[s[mejor]])}, index=CANDIDATAS).fillna(0)
for nombre, b_penalizado in penalizar(entrenar, *sumas_todo[:2]).items():
    coeficientes[nombre] = b_penalizado[elegido[nombre]]
print("\nCoeficientes hasta 2021 (delitos más por cada desvío estándar de la variable):")
print(coeficientes.round(3).to_string())

# --- Paso 8: gráfico: ¿el error baja al sumar variables? -----------------------------------
sin_modelo, solo_efecto_fijo = (comparacion["promedio"].iloc[i] for i in (0, 2))
curva = pd.concat([pd.Series({0: solo_efecto_fijo}), tabla["promedio"]])     # 0 variables = solo el efecto fijo
assert set(s[mejor]) == {CANDIDATAS.index(c) for c in CRIMEN}, "cambió el modelo elegido: revisar los textos del gráfico"
minimo, rango = min(curva.min(), sin_modelo), curva.max() - curva.min()
coma = lambda numero: f"{numero:.2f}".replace(".", ",")
plt.rcParams.update({"font.size": 8, "text.color": "#191919", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})
fig, eje = plt.subplots(figsize=(5.4, 2.5), layout="constrained")
eje.axhline(sin_modelo, color="#8a8a8a", linewidth=1, linestyle=(0, (4, 3)))
eje.plot(curva.index, curva, color="#257de0", linewidth=1.6, marker="o", markersize=4)
eje.plot(tamanio, curva[tamanio], color="#c8501e", marker="o", markersize=8, markeredgecolor="white")
eje.text(0.25, curva[0], f"Solo efecto fijo: {coma(curva[0])}", va="center")
eje.text(12, sin_modelo + 0.03 * rango, f"Sin modelo: {coma(sin_modelo)}", ha="right", va="bottom", color="#666666")
eje.text(12, minimo - 0.05 * rango, "Sumando datos inmobiliarios, el error no baja", ha="right", va="top")
eje.annotate(f"{tamanio} variables, las dos de crimen pasado: {coma(curva[tamanio])}", (tamanio, curva[tamanio]),
             xytext=(tamanio + 0.7, curva[tamanio] + 0.33 * rango), fontweight="bold", va="center",
             arrowprops={"arrowstyle": "-", "relpos": (0, 0), "color": "#8a8a8a", "linewidth": 0.8, "shrinkB": 5})
eje.set_ylim(minimo - 0.22 * rango, curva.max() + 0.08 * rango)
eje.set_xticks(curva.index)
eje.set_yticks(eje.get_yticks()[1:-1], [f"{m:.1f}".replace(".", ",") for m in eje.get_yticks()[1:-1]])
eje.set_xlabel("Cantidad de variables en el modelo")
eje.set_ylabel("Error promedio\nen las cuatro pruebas")
eje.spines[["top", "right"]].set_visible(False)
eje.spines[["left", "bottom"]].set_color("#b0b0b0")
eje.tick_params(length=2, color="#b0b0b0")
for extension in ["pdf", "png"]:
    fig.savefig(FIGURAS / f"mejor_conjunto_{NIVEL}.{extension}", dpi=400)

# --- Paso 9: gráfico de Lasso y Ridge: el error según la penalización, y los coeficientes ------------
COLOR = {"Lasso": "#f47230", "Ridge": "#257de0"}
fig, (eje, eje_b) = plt.subplots(1, 2, figsize=(5.8, 2.5), layout="constrained", width_ratios=[1.15, 1])
eje.axhline(sin_modelo, color="#8a8a8a", linewidth=1, linestyle=(0, (4, 3)))
eje.text(LAMBDAS[-1], sin_modelo + 0.02 * rango, f"Sin modelo: {coma(sin_modelo)}", va="bottom", color="#666666", fontsize=7)
for k, (m, color) in enumerate(COLOR.items()):
    i = elegido[m]
    eje.plot(LAMBDAS, promedios[m], color=color, linewidth=1.6)
    eje.plot(LAMBDAS[i], promedios[m].iloc[i], color=color, marker="o", markersize=7, markeredgecolor="white", zorder=3)
    eje.text(LAMBDAS[i], minimo - 0.06 * rango, f"{m}: {coma(promedios[m].iloc[i])}", ha=["right", "left"][k], va="top",
             fontweight="bold")
    eje_b.scatter(coeficientes[m], np.arange(len(CANDIDATAS)) + (k - 0.5) * 0.3, s=14, color=color, label=m, zorder=3)
eje.set_xscale("log")
eje.set_xticks([0.001, 0.1, 10], ["0,001", "0,1", "10"])
eje.minorticks_off()
eje.set_ylim(minimo - 0.25 * rango, curva.max() + 0.08 * rango)
eje.set_yticks([5, 5.5, 6] if NIVEL == "semestre" else eje.get_yticks()[1:-1])
eje.set_yticks(eje.get_yticks(), [f"{v:.1f}".replace(".", ",") for v in eje.get_yticks()])
eje.set_xlabel("Penalización (λ)")
eje.set_ylabel("Error promedio\nen las cuatro pruebas")
eje_b.axvline(0, color="#b0b0b0", linewidth=0.8, zorder=0)
mayor = coeficientes.loc[[c for c in CANDIDATAS if c not in CRIMEN], list(COLOR)].abs().to_numpy().max()
eje_b.text(0.15, 9.5, f"16 variables\ninmobiliarias:\nla mayor, {coma(mayor)}", va="center")
eje_b.text(coeficientes.loc[CRIMEN[0], list(COLOR)].min() - 0.12, 0, f"Crimen, último {NIVEL}", ha="right", va="center", fontsize=6.5)
eje_b.text(coeficientes.loc[CRIMEN[1], list(COLOR)].min() - 0.12, 1, "Crimen, anteúltimo", ha="right", va="center", fontsize=6.5)
eje_b.set_yticks([])
eje_b.set_ylim(len(CANDIDATAS) - 0.3, -0.9)
eje_b.set_xlabel("Coeficiente: delitos más\npor cada desvío estándar")
eje_b.legend(loc="lower right", fontsize=7, frameon=False, handletextpad=0.1)
for e in (eje, eje_b):
    e.spines[["top", "right"]].set_visible(False)
    e.spines[["left", "bottom"]].set_color("#b0b0b0")
    e.tick_params(length=2, color="#b0b0b0")
    e.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
eje_b.spines["left"].set_visible(False)
for extension in ["pdf", "png"]:
    fig.savefig(FIGURAS / f"lasso_ridge_{NIVEL}.{extension}", dpi=400)

salida = DATA_PROCESSED / "modelos"
salida.mkdir(parents=True, exist_ok=True)
comparacion.round(4).to_csv(salida / f"comparacion_{NIVEL}.csv")
tabla.round(4).to_csv(salida / f"mejor_conjunto_{NIVEL}.csv")
promedios.round(4).to_csv(salida / f"lasso_ridge_{NIVEL}.csv")
coeficientes.round(4).to_csv(salida / f"coeficientes_{NIVEL}.csv")
print(f"\nGuardado en {salida}")
