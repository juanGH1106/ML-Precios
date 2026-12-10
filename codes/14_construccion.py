# =============================================================================
# 14_construccion.py
# ¿La CONSTRUCCIÓN NUEVA ayuda a predecir el crimen, una vez que conocemos el crimen pasado?
# Idea: si en una celda se construyen edificios, llega más gente y más comercios (más "blancos" para robos y hurtos).
# El ITBI (ventas) no ayudó (scripts 11 a 13). Acá se prueba otra señal del mercado inmobiliario: el catastro del IPTU,
# que tiene TODOS los inmuebles de la ciudad cada año, no solo los que se vendieron.
#
# Todo es igual que en 11_modelos.py y 13_arboles.py (está en comun_modelos.py): mismas filas, efecto fijo de celda,
# dummy de 2020, mismos años de prueba (2016, 2019, 2020, 2021), mismas medidas. 2022 no se carga.
# Modelos: Lasso, Random Forest y gradient boosting, cada uno de tres formas:
#   * solo crimen pasado: 2 variables (las mismas de siempre)
#   * crimen pasado + construcción: 2 + 3 variables
#   * placebo: las mismas 5, pero con la construcción MEZCLADA al azar entre filas (no tiene información)
#
# Las 3 variables de construcción (por celda y año, del catastro del IPTU al 1 de enero):
#   * unidades nuevas: cuántas unidades (departamentos, casas, locales, cocheras) se sumaron respecto del año anterior
#   * m² nuevos: cuántos m² construidos se sumaron
#   * unidades nuevas en edificios: lo mismo, solo unidades en condominio (construcción en altura)
# Solo miden CAMBIOS (con efecto fijo de celda, lo que no cambia ya queda absorbido).
# Se cuentan solo los aumentos: las bajas son casi siempre cambios del registro (ej. en 2021 más de la mitad de las
# celdas "pierden" unidades de golpe), no demoliciones. Se usa el logaritmo (log(1 + x)): unos pocos edificios
# enormes (más de 1.000 unidades) no deben dominar.
# No se usa el tipo de uso (residencial, comercial...): las categorías del IPTU cambian de nombre en 2016.
#
# Para el semestre de un año A se usa el cambio entre el catastro de A y el de A-1: es lo que se construyó durante
# el año anterior, y ya se conoce al empezar el año A (no se usa información del futuro). En 2011 no hay dato (falta
# el catastro de 2010): queda vacío y se trata como "igual al promedio de la celda", como las ventas en 11.
#
# Cómo correrlo (desde la raíz del repo):   python codes/14_construccion.py      (tarda ~20-40 minutos)
# Antes hay que haber corrido: 03_iptu.py y 04_itbi.py (deja en data/interim/ los puntos de lotes y manzanas)
#
# Resultados:
#   data/processed/construccion_celda_anio.parquet     -> stock y construcción nueva por celda y año
#   data/processed/modelos/construccion_<nivel>.csv     -> error de cada modelo en cada año de prueba
#   data/processed/modelos/construccion_configuraciones_<nivel>.csv -> todo lo que se probó
#   Presentacion/nueva/figuras/con_y_sin_construccion_<nivel>.pdf y .png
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
from sklearn.linear_model import lasso_path
from comun import DATA_PROCESSED, DATA_INTERIM, FIGURAS, NIVEL, PERIODOS_POR_ANIO, coordenadas_a_celda, id_celda
from comun_modelos import ANIOS_PRUEBA, OBJETIVO, CRIMEN, panel, preparar, medir, tabla_comparacion

# --- Paso 1: parámetros ------------------------------------------------------
# Los mismos que en 11_modelos.py y 13_arboles.py, para que la comparación sea justa
LAMBDAS = np.geomspace(100, 0.0001, 121)    # penalizaciones de Lasso, de mucha a casi nada
SEMILLAS = [1234, 1235, 1236]
FILAS_POR_ARBOL = 100_000
N_ARBOLES_RF, HOJAS_RF = 50, [5, 20, 50]
PASO_GB, MAX_ARBOLES_GB, HOJA_GB = 0.05, 200, 20
PROFUNDIDADES_GB = [2, 4, 6]
CONSTRUCCION = ["unidades_nuevas", "m2_nuevos", "unidades_nuevas_edificios"]
SIN, CON, PLACEBO = "solo crimen pasado", "con construcción", "construcción mezclada"
VARIABLES = {SIN: CRIMEN, CON: CRIMEN + CONSTRUCCION, PLACEBO: CRIMEN + CONSTRUCCION}
ARCHIVO_CONSTRUCCION = DATA_PROCESSED / "construccion_celda_anio.parquet"


# --- Paso 2: construcción por celda y año (del IPTU) --------------------------------------
def stock_por_celda():
    """Ubica cada inmueble del IPTU en su celda (edificio → lote → manzana, como las ventas en 04_itbi.py) y suma,
    por celda y año, las unidades, los m² construidos y las unidades en edificios. Se guarda para no repetirlo."""
    if ARCHIVO_CONSTRUCCION.exists():
        return pd.read_parquet(ARCHIVO_CONSTRUCCION)
    print("Paso 2: ubicando el IPTU en la grilla (una sola vez, unos minutos)...", flush=True)
    lotes = pd.read_parquet(DATA_INTERIM / "lotes_puntos.parquet")
    lotes["orden"] = lotes["situacion"].map({"ATIVO": 0, "CANCELADO": 1}).fillna(2)
    lotes = lotes.sort_values("orden")                         # si una clave se repite, gana el lote activo
    es_edificio = lotes["condominio"].fillna("00") != "00"
    puntos_edificio = (lotes[es_edificio].assign(clave=lambda d: d["setor"] + d["quadra"] + d["condominio"])
                       .drop_duplicates("clave").set_index("clave")[["x", "y"]])
    puntos_lote = (lotes[~es_edificio].assign(clave=lambda d: d["setor"] + d["quadra"] + d["lote"])
                   .drop_duplicates("clave").set_index("clave")[["x", "y"]])
    puntos_manzana = pd.read_parquet(DATA_INTERIM / "manzanas_puntos.parquet").set_index("clave_manzana")[["x", "y"]]
    del lotes
    partes = []
    for archivo in sorted((DATA_PROCESSED / "iptu").glob("iptu_*.parquet")):
        t = pd.read_parquet(archivo, columns=["setor", "quadra", "lote", "condominio", "es_condominio",
                                              "area_construida", "anio_iptu"])
        # Primero el edificio (si es una unidad en condominio), después el lote, por último la manzana
        x = pd.Series(np.nan, index=t.index)
        y = pd.Series(np.nan, index=t.index)
        for claves, puntos in [((t["setor"] + t["quadra"] + t["condominio"]).where(t["es_condominio"]), puntos_edificio),
                               (t["setor"] + t["quadra"] + t["lote"], puntos_lote),
                               (t["setor"] + t["quadra"], puntos_manzana)]:
            falta = x.isna()
            x[falta] = claves[falta].map(puntos["x"])
            y[falta] = claves[falta].map(puntos["y"])
        ubicado = x.notna()
        t = t[ubicado]
        t["id_celda"] = id_celda(*coordenadas_a_celda(x[ubicado], y[ubicado]))
        partes.append(t.groupby("id_celda").agg(anio=("anio_iptu", "first"), unidades=("lote", "size"),
                                                m2=("area_construida", "sum"),
                                                unidades_edificios=("es_condominio", "sum")).reset_index())
        print(f"   {archivo.stem}: {ubicado.mean():.1%} de los inmuebles ubicados", flush=True)
    stock = pd.concat(partes, ignore_index=True)
    # Construcción nueva = aumento respecto del año anterior (las bajas cuentan como cero; ver arriba)
    ancho = stock.pivot(index="id_celda", columns="anio").fillna(0)
    for medida, nombre in [("unidades", "unidades_nuevas"), ("m2", "m2_nuevos"),
                           ("unidades_edificios", "unidades_nuevas_edificios")]:
        nuevo = ancho[medida].diff(axis=1).clip(lower=0)            # el primer año (2011) queda vacío
        stock = stock.merge(nuevo.reset_index().melt(id_vars="id_celda", var_name="anio", value_name=nombre),
                            on=["id_celda", "anio"], how="left")
    stock.to_parquet(ARCHIVO_CONSTRUCCION, index=False)
    return stock


construccion = stock_por_celda()
print("Construcción nueva en toda la ciudad, por año (unidades y m²):")
print(construccion.groupby("anio")[["unidades_nuevas", "m2_nuevos", "unidades_nuevas_edificios"]].sum().round(0).to_string())

# --- Paso 3: sumar la construcción al panel de los modelos ----------------------------------
# Cada fila (celda, semestre del año A) recibe la construcción del año anterior (catastro de A menos catastro de A-1)
clave = pd.MultiIndex.from_frame(panel[["id_celda", "anio"]])
tabla = construccion.set_index(["id_celda", "anio"])
for v in CONSTRUCCION:
    # celda que no aparece en el IPTU = no tiene inmuebles = no se construyó nada; 2011 queda vacío
    valores = tabla[v].reindex(clave).to_numpy(dtype="float64", copy=True)
    valores[np.isnan(valores) & (panel["anio"] > 2011).to_numpy()] = 0
    panel[v] = np.log1p(valores)                     # log(1 + x): los edificios enormes no dominan
print(f"\nFilas del panel con algo de construcción nueva: {(panel['unidades_nuevas'] > 0).mean():.1%}")


# --- Paso 4: preparar los datos de cada año de prueba ----------------------------------------
def matrices(anio):
    """Para un año de prueba: las matrices de cada conjunto de variables (entrenamiento y prueba), el objetivo y el
    efecto fijo de cada celda. El placebo mezcla las filas de la construcción; el crimen pasado queda igual."""
    entrenar, probar, nivel_celda = preparar(anio, CRIMEN + CONSTRUCCION)
    azar = np.random.default_rng(SEMILLAS[0])
    X = {}
    for conjunto, variables in VARIABLES.items():
        X[conjunto] = [d[variables].to_numpy("float32") for d in (entrenar, probar)]
        if conjunto == PLACEBO:
            for m in X[conjunto]:
                m[:, len(CRIMEN):] = m[azar.permutation(len(m)), len(CRIMEN):]
    filas = panel.loc[probar.index]
    efecto_fijo = nivel_celda.loc[filas["id_celda"]].to_numpy()             # se suma de vuelta al final
    return X, entrenar[OBJETIVO].to_numpy(), filas, efecto_fijo


# --- Paso 5: Lasso -------------------------------------------------------------------
# Igual que en 11_modelos.py: los datos ya vienen sin el promedio de cada celda (no se penalizan los efectos fijos)
# y estandarizados. La penalización se elige por el menor error promedio en las cuatro pruebas.
print("\nPaso 5: Lasso...", flush=True)
datos, curvas = {}, {}
for anio in ANIOS_PRUEBA:
    datos[anio] = matrices(anio)
    X, y, filas, efecto_fijo = datos[anio]
    for conjunto in VARIABLES:
        coeficientes = lasso_path(X[conjunto][0].astype("float64"), y, alphas=LAMBDAS, tol=1e-8, max_iter=100_000)[1]
        prediccion = efecto_fijo[:, None] + X[conjunto][1] @ coeficientes           # una columna por penalización
        curvas[conjunto, anio] = [medir(filas, prediccion[:, i])["rmse"] for i in range(len(LAMBDAS))]
curvas = pd.DataFrame(curvas, index=pd.Index(LAMBDAS, name="lambda"))
resultados = []
for conjunto in VARIABLES:
    promedio = curvas[conjunto].mean(axis=1)
    i = int(promedio.to_numpy().argmin())
    print(f"   Lasso ({conjunto}): λ = {LAMBDAS[i]:.4f} · error promedio {promedio.iloc[i]:.4f}")
    for anio in ANIOS_PRUEBA:
        X, y, filas, efecto_fijo = datos[anio]
        b = lasso_path(X[conjunto][0].astype("float64"), y, alphas=[LAMBDAS[i]], tol=1e-8, max_iter=100_000)[1][:, 0]
        resultados.append({"modelo": f"Lasso ({conjunto})", "anio": anio} | medir(filas, efecto_fijo + X[conjunto][1] @ b))
        if conjunto == CON:
            print(f"      entrenando hasta {anio - 1}, coeficientes: "
                  + ", ".join(f"{v} {c:+.3f}" for v, c in zip(VARIABLES[CON], b)))
# Sin modelo: el promedio de los últimos 12 meses (la referencia de siempre)
for anio in ANIOS_PRUEBA:
    filas = datos[anio][2]
    resultados.append({"modelo": "Sin modelo", "anio": anio}
                      | medir(filas, filas["crimen_total_ult12m"].to_numpy() / PERIODOS_POR_ANIO))


# --- Paso 6: Random Forest y gradient boosting (igual que en 13_arboles.py) -----------------------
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
    X, y, filas, efecto_fijo = datos[anio]
    inicio, salida = time.time(), {}
    una = lambda f, c, parametro, semilla: f(X[c][0], y, X[c][1], parametro, semilla)
    bosques, cadenas = ([t for t in tareas if t[0] is f] for f in (random_forest, gradient_boosting))
    for t, r in zip(bosques + cadenas, [una(*t) for t in bosques]           # Random Forest ya usa todos los núcleos
                    + Parallel(n_jobs=-1, backend="threading")(delayed(una)(*t) for t in cadenas)):
        salida |= {(t[0].__name__, t[1], configuracion, t[3]): efecto_fijo + p for configuracion, p in r.items()}
    print(f"   {anio}: {len(tareas)} modelos en {(time.time() - inicio) / 60:.1f} minutos", flush=True)
    return filas, salida


# 6a. Elegir la configuración (una corrida): la de menor error promedio en las cuatro pruebas
print("\nPaso 6: árboles. Probando configuraciones...", flush=True)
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

# 6b. El modelo final promedia 3 corridas; el placebo usa la misma configuración que la construcción verdadera
print("\nModelos finales...", flush=True)
funciones = {f.__name__: f for f in (random_forest, gradient_boosting)}
NOMBRE = {"random_forest": "Random Forest", "gradient_boosting": "Gradient boosting"}
parametro = lambda configuracion: int("".join(c for c in configuracion.split(",")[0] if c.isdigit()))
tareas, finales = [], []
for (m, c, configuracion) in elegida:
    tareas += [(funciones[m], c, parametro(configuracion), s) for s in SEMILLAS[1:]]
    finales.append((m, c, configuracion))
    if c == CON:
        tareas += [(funciones[m], PLACEBO, parametro(configuracion), s) for s in SEMILLAS]
        finales.append((m, PLACEBO, configuracion))
corridas = []
for anio in ANIOS_PRUEBA:
    filas, nuevas = correr(anio, tareas)
    todas = guardado.pop(anio) | nuevas
    for m, c, configuracion in finales:
        tres = [todas[m, c, configuracion, s] for s in SEMILLAS]
        resultados.append({"modelo": f"{NOMBRE[m]} ({c})", "anio": anio} | medir(filas, np.mean(tres, axis=0)))
        corridas += [{"modelo": f"{NOMBRE[m]} ({c})", "semilla": s, "rmse": medir(filas, p)["rmse"]}
                     for s, p in zip(SEMILLAS, tres)]

# --- Paso 7: guardar ---------------------------------------------------------------
comparacion = tabla_comparacion(resultados)
por_corrida = pd.DataFrame(corridas).groupby(["modelo", "semilla"])["rmse"].mean().unstack()
comparacion["corrida_minima"], comparacion["corrida_maxima"] = por_corrida.min(axis=1), por_corrida.max(axis=1)
print("\nError de cada modelo y delitos en el 5% de celdas con más riesgo previsto (y cuánto cambia entre corridas):")
print(comparacion.round(4).to_string())
salida = DATA_PROCESSED / "modelos"
comparacion.round(4).to_csv(salida / f"construccion_{NIVEL}.csv")
configuraciones.round(4).to_csv(salida / f"construccion_configuraciones_{NIVEL}.csv")
print(f"\nGuardado en {salida}")

# --- Paso 8: gráfico (como el de 13_arboles.py, la slide "con y sin datos inmobiliarios") ---------
error = comparacion["promedio"]
FILAS = [(m, f"{m} ({SIN})", f"{m} ({CON})", f"{m} ({PLACEBO})") for m in ("Lasso", "Random Forest", "Gradient boosting")]
COLOR = "#e07b25"                           # naranja: distinto del azul del ITBI, para no confundir las dos pruebas
TIPOS = [("Solo crimen pasado", "#8a8a8a", "#8a8a8a"), ("Con construcción nueva", COLOR, COLOR),
         ("Con construcción mezclada (placebo)", "white", COLOR)]
plt.rcParams.update({"font.size": 8, "text.color": "#191919", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#191919"})
sin_modelo = error["Sin modelo"]
fig, eje = plt.subplots(figsize=(5.6, 2.0), layout="constrained")
eje.axvline(sin_modelo, color="#8a8a8a", linewidth=1, linestyle=(0, (4, 3)), zorder=0)
eje.text(sin_modelo - 0.0015, -0.42, f"Sin modelo: {sin_modelo:.2f}".replace(".", ","), ha="right", va="center",
         color="#666666")
for i, (_, *versiones) in enumerate(FILAS):
    eje.plot(error[versiones[:2]], [i, i], color="#d0d0d0", linewidth=2, zorder=1)           # une "con" y "sin"
    for (nombre, relleno, borde), v in zip(TIPOS, versiones):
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
    fig.savefig(FIGURAS / f"con_y_sin_construccion_{NIVEL}.{extension}", dpi=400)
print(f"Gráfico guardado en {FIGURAS}")
