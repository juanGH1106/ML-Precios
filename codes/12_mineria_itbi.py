# =============================================================================
# 12_mineria_itbi.py
# Data mining: ¿alguna variable del ITBI se relaciona con los delitos del semestre siguiente?
# Prueba las 54 variables del ITBI de a una. En cada caso estima (con OLS):
#   delitos de hoy = variable del semestre anterior + efecto fijo de celda + dummy de 2020 + delitos de los dos semestres anteriores
#
# El riesgo del data mining: si se prueban 54 variables, 2 o 3 dan "significativas" por pura casualidad.
# Por eso una variable PASA solo si:
#   1) supera un límite más exigente que el de siempre (Bonferroni: t de 3,3 en vez de 1,96)
#   2) aparece, con el mismo signo, en las dos mitades de la ciudad por separado
#   3) aguanta con un efecto por semestre en vez de la dummy, y sin el 1% de delitos más extremos de cada lado
#   4) pasa el placebo: lo que se vende en el semestre SIGUIENTE no tiene que relacionarse con los delitos de hoy
#
# Cómo correrlo (desde la raíz del repo):   python codes/12_mineria_itbi.py
# Antes no hay que correr nada: usa la base final, que está en git. No usa 2022 (guardado para la prueba final).
#
# Resultado: data/processed/modelos/mineria_itbi_semestre.csv (o _trimestre) y la figura mineria_itbi_semestre.
# =============================================================================

# --- Paso 0: librerías -------------------------------------------------------
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")                       # dibuja sin abrir ventanas
import matplotlib.pyplot as plt
from comun import DATA_PROCESSED, PANEL, FIGURAS, NIVEL, ANIO_DUMMY, ANIO_GUARDADO, ETIQUETAS_ITBI

# --- Paso 1: parámetros ------------------------------------------------------
CELDAS_POR_ZONA = 10         # errores agrupados por zonas de 2 km (10 celdas de 200 m): las celdas vecinas se parecen
SEMILLA = 1234               # para partir la ciudad siempre igual
LIMITE = 1.96                # el límite habitual (5%)
CRIMEN = ["crimen_total_lag1", "crimen_total_lag2"]

# --- Paso 2: las 54 variables del ITBI -------------------------------------------
TRANSACCIONES = {"compraventa": "Compraventas", "remate": "Remates o ejecuciones", "otras": "Otras transacciones"}
INMUEBLES = {"vivienda": "vivienda", "comercio": "comercio", "otro": "otro inmueble"}
etiquetas = {f"{t}_{i}_lag1": f"{T}, {I}" for t, T in TRANSACCIONES.items() for i, I in INMUEBLES.items()}
cruces = list(etiquetas)
panel = pd.read_parquet(PANEL, columns=["id_celda", "anio", "periodo_idx", "crimen_total", "ventas", "fila_modelo",
                                        "precio_vivienda_rel_ult12m"] + CRIMEN + cruces + list(ETIQUETAS_ITBI),
                        filters=[("anio", "<", ANIO_GUARDADO)]).sort_values(["id_celda", "periodo_idx"], ignore_index=True)
for t, T in TRANSACCIONES.items():
    panel[f"{t}_total_lag1"] = panel[[f"{t}_{i}_lag1" for i in INMUEBLES]].sum(axis=1)
    etiquetas[f"{t}_total_lag1"] = f"{T}, total"
for i, I in INMUEBLES.items():
    panel[f"total_{i}_lag1"] = panel[[f"{t}_{i}_lag1" for t in TRANSACCIONES]].sum(axis=1)
    etiquetas[f"total_{i}_lag1"] = f"Transacciones, {I}"
etiquetas |= {"precio_vivienda_rel_ult12m": "Precio por m² de la vivienda"} | ETIQUETAS_ITBI
variables = list(etiquetas)

# Placebo: lo que se vendió en el semestre siguiente. La columna "_lag1" de dentro de dos semestres mide justo eso.
siguiente = panel.groupby("id_celda", sort=False)[variables].shift(-2)
# Mismas celdas y semestres que los scatters: celdas que alguna vez tuvieron delitos y ventas
totales = panel.groupby("id_celda")[["crimen_total", "ventas"]].transform("sum")
usar = panel["fila_modelo"] & (totales > 0).all(axis=1)
datos, siguiente = panel[usar].reset_index(drop=True), siguiente[usar].reset_index(drop=True)
del panel, totales
datos["crimen_total_lag2"] = datos["crimen_total_lag2"].fillna(datos["crimen_total_lag1"])      # igual que en 11_modelos.py
celda, periodo = datos["id_celda"], datos["periodo_idx"]
partes = celda.str.extract(r"c(\d+)_f(\d+)").astype(int) // CELDAS_POR_ZONA
zona = (partes[0].astype(str) + "_" + partes[1].astype(str)).astype("category").cat.codes.to_numpy()
n_zonas = zona.max() + 1
print(f"{len(datos):,} observaciones: {celda.nunique():,} celdas × {periodo.nunique()} {NIVEL}s · {n_zonas} zonas de 2 km · {len(variables)} variables")


# --- Paso 3: herramientas ----------------------------------------------------------
def sin_efecto_fijo(tabla):
    """Resta el promedio de cada celda. Si el dato falta (no hubo ventas), queda igual al promedio: cero."""
    tabla = tabla.astype(float)
    return (tabla - tabla.groupby(celda).transform("mean")).fillna(0).to_numpy()


crimen_pasado = sin_efecto_fijo(datos[CRIMEN])
dummy = sin_efecto_fijo(pd.DataFrame({"dummy": datos["anio"] == ANIO_DUMMY}))
efecto_periodo = sin_efecto_fijo(pd.get_dummies(periodo).iloc[:, 1:])


def limpiar(tabla, tiempo):
    """Saca lo que explican el efecto fijo, el crimen pasado y el tiempo (la dummy de 2020 o un efecto por período).
    Por el teorema FWL, la pendiente entre lo que queda es la de la regresión completa."""
    controles, valores = np.column_stack([crimen_pasado, tiempo]), sin_efecto_fijo(tabla)
    return valores - controles @ np.linalg.lstsq(controles, valores, rcond=None)[0]


def pendiente_y_t(x, y, filas=None):
    """Pendiente de cada variable y su estadístico t, con errores agrupados por zona de 2 km."""
    if filas is not None:
        x, y = x * filas[:, None], y * filas
    xx = (x * x).sum(axis=0)
    pendiente = (x * y[:, None]).sum(axis=0) / xx
    residuo = y[:, None] - x * pendiente
    por_zona = np.stack([np.bincount(zona, x[:, j] * residuo[:, j], n_zonas) for j in range(x.shape[1])], axis=1)
    return pendiente, pendiente * xx / np.sqrt((por_zona ** 2).sum(axis=0))


# --- Paso 4: probar cada variable ----------------------------------------------------
x, y = limpiar(datos[variables], dummy), limpiar(datos[["crimen_total"]], dummy)[:, 0]
mitad = np.random.default_rng(SEMILLA).permutation(n_zonas)[zona] < n_zonas / 2             # media ciudad, por zonas al azar
centro = (y > np.percentile(y, 1)) & (y < np.percentile(y, 99))
con_siguiente = siguiente["compraventa_total_lag1"].notna().to_numpy()                      # los últimos no tienen "siguiente"
r = pd.DataFrame({"variable": etiquetas})
r["delitos_por_unidad"], r["t"] = pendiente_y_t(x, y)
r["t_mitad_1"], r["t_mitad_2"] = pendiente_y_t(x, y, mitad)[1], pendiente_y_t(x, y, ~mitad)[1]
r["t_efecto_periodo"] = pendiente_y_t(limpiar(datos[variables], efecto_periodo), limpiar(datos[["crimen_total"]], efecto_periodo)[:, 0])[1]
r["t_sin_extremos"] = pendiente_y_t(x, y, centro)[1]
r["t_placebo"] = pendiente_y_t(limpiar(siguiente, dummy), y, con_siguiente)[1]
limite_exigente = stats.norm.isf(0.025 / len(variables))                                    # Bonferroni
signo, pruebas = np.sign(r["t"]), r[["t_mitad_1", "t_mitad_2", "t_efecto_periodo", "t_sin_extremos"]]
r["supera_limite"] = r["t"].abs() > limite_exigente
r["pasa_todo"] = r["supera_limite"] & (pruebas.mul(signo, axis=0) > LIMITE).all(axis=1) & (r["t_placebo"].abs() < LIMITE)
r = r.sort_values("t", key=abs, ascending=False)
print(f"\nCon el límite habitual (1,96) hay {(r['t'].abs() > LIMITE).sum()} significativas; por casualidad se esperan {0.05 * len(r):.1f}")
print(f"Con el límite exigente ({limite_exigente:.2f}): {r['supera_limite'].sum()} · además pasan todas las pruebas: {r['pasa_todo'].sum()}")
print(r.head(15).round(3).to_string(index=False))
print("\nCrédito:")
print(r[r.index.isin([f"itbi_{v}_lag1" for v in ["credito", "credito_alto", "mcmv", "share_credito", "prestamo_precio", "contado"]])].round(3).to_string(index=False))
salida = DATA_PROCESSED / "modelos"
salida.mkdir(parents=True, exist_ok=True)
r.round(4).to_csv(salida / f"mineria_itbi_{NIVEL}.csv", index_label="columna")

# --- Paso 5: gráfico: el estadístico t de las 54 variables, ordenadas -------------------
plt.rcParams.update({"font.size": 8, "text.color": "#191919", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})
g = r.sort_values("t").reset_index()
color = np.select([g["pasa_todo"] & (g["t"] > 0), g["pasa_todo"]], ["#c8501e", "#257de0"], "#a8a8a8")
fig, eje = plt.subplots(figsize=(5.6, 2.6), layout="constrained")
eje.axvspan(-limite_exigente, limite_exigente, color="#f1f1f1", zorder=0)
eje.axvline(0, color="#c0c0c0", linewidth=0.8, zorder=1)
eje.scatter(g["t"], g.index, s=np.where(g["pasa_todo"], 36, 11), color=color, zorder=3)
for i, f in g[g["pasa_todo"]].iterrows():
    eje.text(f["t"] + 0.75 * np.sign(f["t"]), i + (-7 if f["t"] > 0 else 5), f["variable"].replace(" de ", " de\n"), ha="center",
             va="center", fontweight="bold")
i = g.index[g["index"] == "itbi_credito_lag1"][0]             # la que preguntamos: el crédito
eje.annotate(g.loc[i, "variable"], (g.loc[i, "t"], i), xytext=(-2.1, i + 12), va="center", ha="center",
             arrowprops={"arrowstyle": "-", "color": "#8a8a8a", "linewidth": 0.8})
eje.text(0.15, 2, f"zona gris: puede ser casualidad\n(probamos {len(g)} variables)", va="center", color="#666666", fontsize=7)
eje.set_xlim(-5.2, 5.2)
eje.set_ylim(-2, len(g) + 1)
eje.set_yticks([])
eje.set_ylabel(f"{len(g)} variables, ordenadas")
eje.set_xlabel("← menos delitos después        Estadístico t        más delitos después →")
eje.spines[["top", "right", "left"]].set_visible(False)
eje.spines["bottom"].set_color("#b0b0b0")
eje.tick_params(length=2, color="#b0b0b0")
for extension in ["pdf", "png"]:
    fig.savefig(FIGURAS / f"mineria_itbi_{NIVEL}.{extension}", dpi=400)
print(f"\nGuardado en {salida} y en {FIGURAS}")
