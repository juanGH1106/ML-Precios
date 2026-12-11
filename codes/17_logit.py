# =============================================================================
# 17_logit.py
# El modelo económico de Ignacio (mail del 2026-12-10): ¿en qué celda ocurre el próximo delito?
#
# Quien delinque elige la celda j con mayor beneficio neto esperado:
#     U_ij = V_j + e_ij,    V_j,t+1 = a_j + rho * crimen pasado_jt + beta * ITBI_jt
# Con e de valor extremo tipo I (independiente), la probabilidad de que un delito caiga en la celda j es un LOGIT:
#     p_j = exp(V_j) / suma_k exp(V_k)        y los delitos esperados en j son  M * p_j  (M = delitos de toda la ciudad)
#
# Cómo se estima: este logit da exactamente los mismos coeficientes que un Poisson con efecto fijo de celda (a_j) y de
# semestre (lo común a toda la ciudad, que absorbe M y la dummy de 2020) (Guimarães, Figueiredo y Woodward, 2003). Ese
# Poisson se estima "condicional": dentro de cada celda, cómo se reparten sus delitos entre los semestres. Así no hace
# falta estimar los 39 mil a_j: se calculan al final.
#
# Para predecir hace falta M, el total de la ciudad del semestre que viene. Usamos el mismo que la predicción sin
# modelo: el promedio de los últimos dos semestres. Así el logit solo puede ganar o perder por CÓMO REPARTE los delitos
# entre las celdas, que es la pregunta de Ignacio.
#
# Todo lo demás igual que en 11 y 13 (comun_modelos.py): mismas filas, mismas 54 variables del ITBI (desvío del promedio
# de la celda, estandarizadas con el entrenamiento), años de prueba 2016/2019/2020/2021, 2022 sin usar, mismas medidas.
# El crimen pasado entra en logaritmo, log(1 + delitos): en niveles, dentro de la exponencial, explota.
# Por lo mismo, las variables del ITBI (ya estandarizadas) se recortan a ±5 desvíos: hay celdas con saltos de hasta 2.800
# desvíos (ej. una celda con muchas ventas de empresas en un semestre), y dentro de la exponencial eso multiplica la
# predicción de la celda por mil. El umbral se fijó antes de mirar el error de prueba.
# Tres versiones: solo crimen pasado, con ITBI y con el ITBI mezclado al azar entre celdas (placebo, como en 13).
#
# Una celda sin ningún delito en el entrenamiento queda con probabilidad cero (su a_j es menos infinito), igual que en
# los otros modelos con efecto fijo. Son ~42% de las filas de prueba, pero tienen solo el 0,2% de los delitos.
#
# Cómo correrlo (desde la raíz del repo):   python codes/17_logit.py      (~2 min)
# Antes hay que haber corrido: 05_panel.py (y 11 y 13 para el gráfico con todos los modelos)
# Resultado: data/processed/modelos/logit_semestre.csv y el gráfico con_y_sin_itbi_semestre (ahora con el logit)
# =============================================================================

# --- Paso 0: librerías -------------------------------------------------------------
import numpy as np
import pandas as pd
from comun import DATA_PROCESSED, NIVEL
import comun_modelos as cm

SALIDA = DATA_PROCESSED / "modelos"
ITBI = cm.CANDIDATAS[len(cm.CRIMEN):]                  # las 54 variables del ITBI
SIN, CON, PLACEBO = "solo crimen pasado", "con ITBI", "placebo"
RECORTE = 5                                             # las variables del ITBI se recortan a ±5 desvíos estándar
panel = cm.panel
panel["log_lag1"] = np.log1p(panel["crimen_total_lag1"])
panel["log_lag2"] = np.log1p(panel["crimen_total_lag2"])
PASADO = ["log_lag1", "log_lag2"]


# --- Paso 1: el Poisson condicional (= el logit de Ignacio) ----------------------------------
def a_matriz(filas, columnas, n_celdas):
    """Pasa una tabla larga (celda × semestre, ordenada) a un arreglo celdas × semestres × variables."""
    return filas[columnas].to_numpy("float64").reshape(n_celdas, -1, len(columnas))


def estimar(Y, Z, iteraciones=50):
    """Máxima verosimilitud del Poisson con efecto fijo de celda, condicional en el total de cada celda.
    Y: delitos (celdas × semestres). Z: variables (celdas × semestres × K), con las dummies de semestre incluidas.
    Método de Newton: en cada paso, gradiente y matriz de segundas derivadas exactas."""
    n = Y.sum(axis=1)
    theta = np.zeros(Z.shape[2])
    anterior = -np.inf
    for _ in range(iteraciones):
        eta = Z @ theta
        eta -= eta.max(axis=1, keepdims=True)                       # para que exp no explote
        p = np.exp(eta)
        p /= p.sum(axis=1, keepdims=True)                           # reparto de los delitos de la celda entre semestres
        verosimilitud = np.sum(Y * np.log(np.clip(p, 1e-300, None)))
        if verosimilitud < anterior - 1e-9:                         # si empeora, medio paso para atrás
            theta = theta - paso / 2
            paso = paso / 2
            continue
        anterior = verosimilitud
        resto = Y - n[:, None] * p
        gradiente = np.einsum("jt,jtk->k", resto, Z)
        promedio = np.einsum("jt,jtk->jk", p, Z)                    # lo esperado de cada variable en la celda
        W = (np.sqrt(n[:, None] * p)[:, :, None] * Z).reshape(-1, Z.shape[2])
        M = np.sqrt(n)[:, None] * promedio
        hessiano = W.T @ W - M.T @ M                                # menos la matriz de segundas derivadas
        # pinv: tolera variables repetidas (ej. los totales son sumas de los cruces), como el OLS de 11
        paso = np.linalg.pinv(hessiano, rcond=1e-10, hermitian=True) @ gradiente
        theta = theta + paso
        if np.max(np.abs(paso)) < 1e-8:
            break
    return theta


# --- Paso 2: entrenar con el pasado y predecir cada año de prueba ------------------------------
print("Paso 2: logit de elección de celda...", flush=True)
resultados, coeficientes = [], []
for anio in cm.ANIOS_PRUEBA:
    entrenar, probar, _ = cm.preparar(anio, ITBI)               # el ITBI preparado igual que para los otros modelos
    # preparar devuelve el delito como desvío; acá hace falta en niveles (cuántos delitos hubo)
    entrenar, probar = entrenar[ITBI].clip(-RECORTE, RECORTE), probar[ITBI].clip(-RECORTE, RECORTE)
    entrenar = entrenar.join(panel[["id_celda", "periodo_idx", "crimen_total"] + PASADO])
    probar = probar.join(panel[["id_celda", "periodo_idx", "crimen_total", "crimen_total_ult12m"] + PASADO])
    azar = np.random.default_rng(1234)                         # el mismo tipo de placebo que en 13
    mezcla_entrenar, mezcla_probar = azar.permutation(len(entrenar)), azar.permutation(len(probar))
    entrenar = entrenar.sort_values(["id_celda", "periodo_idx"])
    celdas = entrenar["id_celda"].unique()
    semestres = np.sort(entrenar["periodo_idx"].unique())
    assert len(entrenar) == len(celdas) * len(semestres)       # todas las celdas tienen los mismos semestres
    Y = entrenar["crimen_total"].to_numpy().reshape(len(celdas), -1)
    dummies = np.broadcast_to(np.eye(len(semestres))[None, :, 1:], (len(celdas), len(semestres), len(semestres) - 1))
    tiene = Y.sum(axis=1) > 0                                  # las celdas sin delitos no aportan a la estimación
    filas = cm.panel.loc[probar.index]
    for version in (SIN, CON, PLACEBO):
        columnas = PASADO + ([] if version == SIN else ITBI)
        X_entrenar, X_probar = entrenar[columnas].copy(), probar[columnas].copy()
        if version == PLACEBO:                                 # se mezclan las filas del ITBI; el crimen pasado queda igual
            X_entrenar[ITBI] = entrenar[ITBI].to_numpy()[mezcla_entrenar]
            X_probar[ITBI] = probar[ITBI].to_numpy()[mezcla_probar]
        Z = np.concatenate([a_matriz(X_entrenar, columnas, len(celdas)), dummies], axis=2)
        theta = estimar(Y[tiene], Z[tiene])
        b = theta[:len(columnas)]                              # rho y beta (sin las dummies de semestre)
        # a_j: el nivel de cada celda, para que el modelo reproduzca sus delitos del entrenamiento
        eta = Z @ theta
        a = np.full(len(celdas), -np.inf)
        a[tiene] = np.log(Y[tiene].sum(axis=1)) - np.log(np.exp(eta[tiene]).sum(axis=1))
        a = pd.Series(a, index=celdas)
        # Predicción: M × p_j, con M = promedio de los últimos dos semestres de toda la ciudad
        v = a.loc[probar["id_celda"]].to_numpy() + X_probar[columnas].to_numpy() @ b
        v = pd.Series(v, index=probar.index)
        p = np.exp(v - v.groupby(probar["periodo_idx"]).transform("max"))
        p = p / p.groupby(probar["periodo_idx"]).transform("sum")
        M = (probar["crimen_total_ult12m"] / 2).groupby(probar["periodo_idx"]).transform("sum")
        resultados.append({"modelo": f"Logit ({version})", "anio": anio} | cm.medir(filas, (M * p).loc[filas.index].to_numpy()))
        if version != PLACEBO:
            coeficientes.append({"anio": anio, "version": version, "rho_ult": b[0], "rho_anteult": b[1]})
    del entrenar, probar, Z
    print(f"   {anio}: listo", flush=True)

tabla = cm.tabla_comparacion(resultados)
tabla.to_csv(SALIDA / f"logit_{NIVEL}.csv")
print(tabla.round(3).to_string())
print("\nCoeficientes del crimen pasado (log(1 + delitos) del último y del anteúltimo semestre):")
print(pd.DataFrame(coeficientes).round(3).to_string(index=False))

# --- Paso 3: el gráfico con todos los modelos, ahora con el logit --------------------------------
cm.grafico_con_y_sin()
print(f"Guardado en {SALIDA}")
