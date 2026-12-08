# =============================================================================
# 11_modelos.py
# Busca el mejor modelo lineal para predecir los delitos de cada celda en el próximo semestre.
# Hace los pasos 1 a 5 de la diapositiva "¿Cómo elegimos el mejor modelo?":
#   1) predecir sin modelo, para comparar: el promedio de los últimos dos semestres de la celda
#   2) armar las 56 variables candidatas: 2 de crimen pasado y 54 del ITBI (todas del pasado)
#   3) preparar los datos: sacar el efecto fijo de cada celda y la dummy de 2020, y estandarizar
#   4) mejor conjunto: filtrar las 16 variables del ITBI más relacionadas con el crimen y probar TODAS las combinaciones con OLS
#   5) Lasso y Ridge, con las mismas variables y los mismos años
# Los árboles (Random Forest y gradient boosting) están en 13_arboles.py.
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
from comun import DATA_PROCESSED, FIGURAS, NIVEL, PERIODOS_POR_ANIO, ANIO_GUARDADO
from comun_modelos import (ANIOS_PRUEBA, OBJETIVO, CRIMEN, CANDIDATAS, I_CRIMEN, panel, preparar, medir, tabla_comparacion)

# --- Paso 1: parámetros ------------------------------------------------------
N_FILTRO = 16                               # cuántas variables del ITBI pasan el filtro previo de mejor conjunto
# Las dos que encontró 12_mineria_itbi.py mirando todos los años: para ver si ayudan a predecir
SIGNIFICATIVAS = ["itbi_viv_calidad_alta_lag1", "itbi_terrenos_lag1"]
LAMBDAS = np.geomspace(100, 0.0001, 121)    # penalizaciones a probar en Lasso y Ridge, de mucha a casi nada (0 = OLS)

# --- Pasos 2 y 3: las 56 candidatas y la preparación de los datos están en comun_modelos.py ---

# --- Paso 4: mejor conjunto --------------------------------------------------------
# Truco para que sea rápido: OLS no necesita todas las filas, solo las sumas de productos entre variables.
# Se calculan una vez por año de prueba y después cada modelo es instantáneo.
def sumas(datos):
    X, y = datos[CANDIDATAS].to_numpy(), datos[OBJETIVO].to_numpy()
    return X.T @ X, X.T @ y, y @ y


def error_cuadrado(b, s, XX, Xy, yy):
    """Suma de los errores al cuadrado de muchos modelos a la vez: (y - Xb)². Cada fila de s dice qué variables usa."""
    return yy - 2 * (b * Xy[s]).sum(axis=1) + np.einsum("ni,nij,nj->n", b, XX[s[:, :, None], s[:, None, :]], b)


def filtrar(XX, Xy):
    """4a. Con 56 candidatas hay 2^56 combinaciones: imposible probarlas. Nos quedamos con el crimen pasado y las 16
    variables del ITBI que más ayudan a explicar los delitos DEL ENTRENAMIENTO, descontado el crimen pasado."""
    otras = np.setdiff1d(np.arange(len(CANDIDATAS)), I_CRIMEN)
    cruzado, entre_crimen = XX[np.ix_(I_CRIMEN, otras)], XX[np.ix_(I_CRIMEN, I_CRIMEN)]
    con_y = Xy[otras] - cruzado.T @ np.linalg.solve(entre_crimen, Xy[I_CRIMEN])                     # teorema FWL
    propia = XX[otras, otras] - (cruzado * np.linalg.solve(entre_crimen, cruzado)).sum(axis=0)
    return np.concatenate([I_CRIMEN, np.sort(otras[np.argsort(-con_y ** 2 / propia)[:N_FILTRO]])])


# Todas las combinaciones de las 18 que quedan: 2^18 = 262 mil
combinaciones = {k: np.array(list(combinations(range(2 + N_FILTRO), k))) for k in range(1, 2 + N_FILTRO + 1)}


def mejor_de_cada_tamanio(XX, Xy, yy):
    """4b. Estima con OLS todas las combinaciones y devuelve, para cada tamaño, la de menor error en el entrenamiento:
    qué variables usa y sus coeficientes."""
    filtro, mejores = filtrar(XX, Xy), {}
    for k, s in combinaciones.items():
        s = filtro[s]
        A = XX[s[:, :, None], s[:, None, :]]
        # Algunas combinaciones repiten información (ej. con crédito + al contado = todas las ventas): se saltean
        sirve = np.linalg.eigvalsh(A / XX[0, 0])[:, 0] > 1e-6
        s, A = s[sirve], A[sirve]
        if len(s):
            b = np.linalg.solve(A, Xy[s][:, :, None])[:, :, 0]
            mejor = error_cuadrado(b, s, XX, Xy, yy).argmin()
            mejores[k] = s[mejor], b[mejor]
    return mejores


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


# 4c. El algoritmo de la clase: para cada tamaño, el mejor modelo en el ENTRENAMIENTO; después se elige el
# tamaño según el error en los años de PRUEBA.
print("\nProbando todas las combinaciones en cada año de prueba...", flush=True)
pruebas, elegidas, rmse, penalizados, rmse_lambda = {}, {}, {}, {}, {}
todas_juntas = np.tile(np.arange(len(CANDIDATAS)), (len(LAMBDAS), 1))
for anio in ANIOS_PRUEBA:
    entrenar, probar, nivel_celda = preparar(anio)
    sumas_entrenar, sumas_probar = sumas(entrenar), sumas(probar)
    pruebas[anio] = sumas_entrenar, probar, nivel_celda
    for k, (s, b) in mejor_de_cada_tamanio(*sumas_entrenar).items():
        elegidas[k, anio] = s, b
        rmse[k, anio] = np.sqrt(error_cuadrado(b[None], s[None], *sumas_probar)[0] / len(probar))
    penalizados[anio] = penalizar(entrenar, *sumas_entrenar[:2])
    for nombre, b in penalizados[anio].items():
        rmse_lambda[nombre, anio] = np.sqrt(error_cuadrado(b, todas_juntas, *sumas_probar) / len(probar))
    del entrenar
tabla = pd.Series(rmse).unstack().rename_axis("variables").dropna()      # tamaños posibles en las cuatro pruebas
tabla["promedio"] = tabla.mean(axis=1)
tamanio = tabla["promedio"].idxmin()
print(tabla.round(3).to_string())
print(f"Tamaño elegido: {tamanio}")
for anio in ANIOS_PRUEBA:
    tabla[f"elegidas_{anio}"] = [", ".join(CANDIDATAS[j] for j in elegidas[k, anio][0]) for k in tabla.index]
    print(f"   entrenando hasta {anio - 1}: {tabla.loc[tamanio, f'elegidas_{anio}']} (con una más: {tabla.loc[tamanio + 1, f'elegidas_{anio}']})")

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
    modelos = {"Solo crimen pasado": I_CRIMEN, "Mejor conjunto": elegidas[tamanio, anio][0],
               "Crimen pasado + las 2 significativas": I_CRIMEN + [CANDIDATAS.index(c) for c in SIGNIFICATIVAS],
               "OLS con todas las candidatas": list(range(len(CANDIDATAS)))}
    XX, Xy, _ = sumas_entrenar
    for nombre, s in modelos.items():
        b = np.linalg.pinv(XX[np.ix_(s, s)], rcond=1e-9, hermitian=True) @ Xy[s]       # OLS (pinv: tolera variables repetidas)
        predicciones[nombre] = efecto_fijo + probar[CANDIDATAS].to_numpy()[:, s] @ b      # se suma de vuelta el efecto fijo
    for nombre, i in elegido.items():
        predicciones[nombre] = efecto_fijo + probar[CANDIDATAS].to_numpy() @ penalizados[anio][nombre][i]
    resultados += [{"modelo": nombre, "anio": anio} | medir(filas, p) for nombre, p in predicciones.items()]
comparacion = tabla_comparacion(resultados)
print("\nError de cada modelo (raíz del error cuadrático medio) y qué parte de los delitos cae en el 5% de celdas con más riesgo previsto:")
print(comparacion.round(3).to_string())

# --- Paso 7: los modelos elegidos, estimados con todos los años hasta 2021 (2022 sigue guardado) ----
entrenar = preparar(ANIO_GUARDADO)[0]
sumas_todo = sumas(entrenar)
s, b = mejor_de_cada_tamanio(*sumas_todo)[tamanio]
coeficientes = pd.DataFrame({"Mejor conjunto": pd.Series(b, index=np.array(CANDIDATAS)[s])}, index=CANDIDATAS).fillna(0)
for nombre, b_penalizado in penalizar(entrenar, *sumas_todo[:2]).items():
    coeficientes[nombre] = b_penalizado[elegido[nombre]]
print("\nCoeficientes hasta 2021 (delitos más por cada desvío estándar de la variable):")
print(coeficientes.round(3).to_string())

# --- Paso 8: gráfico: ¿el error baja al sumar variables? -----------------------------------
sin_modelo, solo_efecto_fijo = (comparacion["promedio"].iloc[i] for i in (0, 2))
curva = pd.concat([pd.Series({0: solo_efecto_fijo}), tabla["promedio"]])     # 0 variables = solo el efecto fijo
assert set(s) == set(I_CRIMEN), "cambió el modelo elegido: revisar los textos del gráfico"
minimo, rango = min(curva.min(), sin_modelo), curva.max() - curva.min()
coma = lambda numero: f"{numero:.2f}".replace(".", ",")
plt.rcParams.update({"font.size": 8, "text.color": "#191919", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})
fig, eje = plt.subplots(figsize=(5.4, 2.5), layout="constrained")
eje.axhline(sin_modelo, color="#8a8a8a", linewidth=1, linestyle=(0, (4, 3)))
eje.plot(curva.index, curva, color="#257de0", linewidth=1.6, marker="o", markersize=4)
eje.plot(tamanio, curva[tamanio], color="#c8501e", marker="o", markersize=8, markeredgecolor="white")
eje.text(0.25, curva[0], f"Solo efecto fijo: {coma(curva[0])}", va="center")
eje.text(curva.index[-1], sin_modelo + 0.03 * rango, f"Sin modelo: {coma(sin_modelo)}", ha="right", va="bottom", color="#666666")
eje.text(curva.index[-1], minimo - 0.05 * rango, "Sumando datos inmobiliarios, el error no baja", ha="right", va="top")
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
    es_crimen = np.isin(CANDIDATAS, CRIMEN)                                    # el crimen va arriba y con puntos más grandes
    alto = np.where(es_crimen, np.arange(len(CANDIDATAS)) * 4, np.arange(len(CANDIDATAS)) + 8) + (k - 0.5) * np.where(es_crimen, 1.2, 0.5)
    eje_b.scatter(coeficientes[m], alto, s=np.where(es_crimen, 14, 6), color=color, label=m, zorder=3)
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
eje_b.text(0.15, 36, f"{len(CANDIDATAS) - 2} variables\ninmobiliarias:\nla mayor, {coma(mayor)}", va="center")
eje_b.text(coeficientes.loc[CRIMEN[0], list(COLOR)].min() - 0.12, 0, f"Crimen, último {NIVEL}", ha="right", va="center", fontsize=6.5)
eje_b.text(coeficientes.loc[CRIMEN[1], list(COLOR)].min() - 0.12, 4, "Crimen, anteúltimo", ha="right", va="center", fontsize=6.5)
eje_b.set_yticks([])
eje_b.set_ylim(len(CANDIDATAS) + 9, -3)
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
