# =============================================================================
# 15_errores_espaciales.py
# ¿Dónde de la ciudad mejora (o empeora) la predicción del crimen al sumar el ITBI?
# Pedido de Ignacio (2026-12-10): el error promedio puede esconder mucha diferencia entre zonas. Una celda sin
# delitos observados no tiene por qué tener probabilidad cero el período siguiente: hay que mirar cómo se reparte
# el error en el mapa, no solo su promedio.
#
# Se usa el Random Forest de 13_arboles.py (la configuración elegida ahí: hojas de 20, promedio de 3 corridas), en las
# mismas cuatro pruebas (2016, 2019, 2020 y 2021; 2022 no se carga), de tres formas:
#   * solo crimen pasado            (el mejor modelo del TP)
#   * con datos inmobiliarios       (las 56 variables)
#   * placebo: datos inmobiliarios mezclados al azar entre celdas. Sirve de vara: un mapa de "mejoras" y "empeoras"
#     aparece aunque el ITBI no tenga información, solo por el azar del modelo. Si el mapa del ITBI se parece al del
#     placebo, las zonas donde "mejora" son ruido.
#
# Error de cada celda: la raíz del error cuadrático medio en sus períodos de prueba (8 semestres o 16 trimestres), en
# delitos por período.
# Cambio = error con ITBI − error sin ITBI (negativo = el ITBI mejora la predicción en esa celda).
#
# Cómo correrlo (desde la raíz del repo):   python codes/15_errores_espaciales.py     (~15 min la 1ª vez; después ~1 min)
# Versión trimestral (mismo script, otro panel):   NIVEL_TP=trimestre python codes/15_errores_espaciales.py
# Los archivos de cada versión terminan en _semestre o _trimestre.
# Antes hay que haber corrido: 00_grilla.py y 05_panel.py
#
# Resultado: modelos/predicciones_rf_<nivel>.parquet (una fila por celda y período de prueba, con las tres
# predicciones: si ya existe no se vuelven a correr los modelos) y modelos/errores_por_celda_<nivel>.csv.
# Figuras (en Presentacion/nueva/figuras/): mapa_errores_rf (error sin ITBI, cambio con ITBI y cambio con el placebo),
# distribucion_errores_rf (cómo se reparte el cambio entre las celdas) y errores_por_grupo_rf (por tipo de celda).
# =============================================================================

# --- Paso 0: librerías -------------------------------------------------------
import time
import numpy as np
import pandas as pd
import geopandas as gpd
import pyogrio
import matplotlib
matplotlib.use("Agg")                       # dibuja sin abrir ventanas
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, SymLogNorm
from sklearn.ensemble import RandomForestRegressor
from comun import DATA_PROCESSED, FIGURAS, NIVEL, GRILLA, LIMITE_MUNICIPIO, TAMANIO_CELDA, CRS_METROS, PANEL, PERIODOS_POR_ANIO
from comun_modelos import ANIOS_PRUEBA, OBJETIVO, CRIMEN, CANDIDATAS, panel, preparar

# --- Paso 1: parámetros (los mismos de 13_arboles.py) -------------------------------
SEMILLAS = [1234, 1235, 1236]
N_ARBOLES, HOJA, FILAS_POR_ARBOL = 50, 20, 100_000       # hojas de 20: la configuración que eligió 13 con y sin ITBI
SIN, CON, PLACEBO = "sin", "con", "placebo"
SALIDA = DATA_PROCESSED / "modelos"
ARCHIVO_PREDICCIONES = SALIDA / f"predicciones_rf_{NIVEL}.parquet"
# Colores: error en naranja (como el crimen); cambio en una escala de dos colores: azul = mejora, rojo = empeora
COLORES_ERROR = ["#fde3d3", "#f9b48a", "#f47230", "#c8501e", "#7a2c0c"]
COLORES_CAMBIO = ["#0e3d7e", "#338ced", "#cce3fd", "#f7f7f7", "#fbd0c5", "#e0553a", "#8c1d0e"]
COLOR_TEXTO, COLOR_TEXTO_2 = "#191919", "#666666"


# --- Paso 2: predicciones (solo si no están guardadas) -------------------------------
def random_forest(X, y, X_prueba, semilla):
    modelo = RandomForestRegressor(N_ARBOLES, min_samples_leaf=HOJA, max_samples=FILAS_POR_ARBOL, random_state=semilla,
                                   max_features=max(1, X.shape[1] // 3), n_jobs=-1).fit(X, y)
    return modelo.predict(X_prueba)


if not ARCHIVO_PREDICCIONES.exists():
    print("Paso 2: corriendo los Random Forest...", flush=True)
    partes = []
    for anio in ANIOS_PRUEBA:
        inicio = time.time()
        entrenar, probar, nivel_celda = preparar(anio)
        y = entrenar[OBJETIVO].to_numpy()
        filas = panel.loc[probar.index, ["id_celda", "anio", "periodo_idx", OBJETIVO]].copy()
        efecto_fijo = nivel_celda.loc[filas["id_celda"]].to_numpy()        # se suma de vuelta al final
        azar = np.random.default_rng(SEMILLAS[0])                          # el mismo placebo que en 13
        for conjunto in (SIN, CON, PLACEBO):
            X, X_prueba = (d[CRIMEN if conjunto == SIN else CANDIDATAS].to_numpy("float32") for d in (entrenar, probar))
            if conjunto == PLACEBO:         # se mezclan las filas del ITBI; el crimen pasado queda igual
                for m in (X, X_prueba):
                    m[:, len(CRIMEN):] = m[azar.permutation(len(m)), len(CRIMEN):]
            filas[f"pred_{conjunto}"] = efecto_fijo + np.mean([random_forest(X, y, X_prueba, s) for s in SEMILLAS], axis=0)
            del X, X_prueba
        partes.append(filas)
        del entrenar, probar
        print(f"   {anio}: listo en {(time.time() - inicio) / 60:.0f} minutos", flush=True)
    pd.concat(partes).to_parquet(ARCHIVO_PREDICCIONES)
predicciones = pd.read_parquet(ARCHIVO_PREDICCIONES)

# --- Paso 3: error de cada celda ----------------------------------------------------
print("Paso 3: error por celda...", flush=True)
for c in (SIN, CON, PLACEBO):
    predicciones[f"e2_{c}"] = (predicciones[OBJETIVO] - predicciones[f"pred_{c}"]) ** 2
celdas = predicciones.groupby("id_celda").agg(delitos=(OBJETIVO, "mean"), **{f"e2_{c}": (f"e2_{c}", "mean")
                                                                             for c in (SIN, CON, PLACEBO)})
for c in (SIN, CON, PLACEBO):
    celdas[f"error_{c}"] = np.sqrt(celdas[f"e2_{c}"])
celdas["cambio_itbi"] = celdas[f"error_{CON}"] - celdas[f"error_{SIN}"]
celdas["cambio_placebo"] = celdas[f"error_{PLACEBO}"] - celdas[f"error_{SIN}"]
# Para los grupos: delitos y compraventas POR AÑO de cada celda (así los grupos son las mismas celdas en semestres y en
# trimestres), ANTES de la primera prueba (2011–2015). Si se
# usaran los años de prueba, las celdas con mucho crimen en la prueba (y por eso con más error) caerían en los grupos altos.
pasado = pd.read_parquet(PANEL, columns=["id_celda", "anio", "crimen_total", "ventas"],
                         filters=[("anio", "<", ANIOS_PRUEBA[0])])
pasado = pasado.groupby("id_celda").agg(crimen_medio=("crimen_total", "mean"), ventas_medias=("ventas", "mean")) * PERIODOS_POR_ANIO
celdas = celdas.join(pasado)
celdas.round(4).to_csv(SALIDA / f"errores_por_celda_{NIVEL}.csv")

# Números para la presentación
total = {c: np.sqrt(predicciones[f"e2_{c}"].mean()) for c in (SIN, CON, PLACEBO)}
print(f"   error total: sin ITBI {total[SIN]:.3f} · con ITBI {total[CON]:.3f} · placebo {total[PLACEBO]:.3f}")
UMBRAL = 0.01                               # menos de 0,01 delitos por período: "no cambia"
for nombre, col in [("ITBI", "cambio_itbi"), ("placebo", "cambio_placebo")]:
    cambio = celdas[col]
    print(f"   {nombre}: mejora en {(cambio < -UMBRAL).mean():.0%} de las celdas, empeora en {(cambio > UMBRAL).mean():.0%},"
          f" no cambia en {(cambio.abs() <= UMBRAL).mean():.0%} · desvío del cambio {cambio.std():.3f} · "
          f"percentiles 1 y 99: {cambio.quantile(0.01):.2f} y {cambio.quantile(0.99):.2f}")
# ¿Las celdas donde el ITBI mejora son las mismas donde mejora el placebo? (si sí, es el azar del modelo, no el ITBI)
print(f"   correlación entre el cambio con ITBI y con placebo, celda a celda: "
      f"{celdas['cambio_itbi'].corr(celdas['cambio_placebo']):.2f}")
# ¿Las mejoras se repiten de una prueba a otra? Si una zona "de verdad" mejora con el ITBI, debería mejorar en 2016 y
# en 2019, 2020 y 2021. Correlación del cambio (en error cuadrático) entre pares de años, celda a celda.
por_anio = predicciones.assign(d=predicciones[f"e2_{CON}"] - predicciones[f"e2_{SIN}"]) \
    .groupby(["id_celda", "anio"])["d"].mean().unstack()
print("   ¿se repite? correlación celda a celda del cambio con ITBI entre años de prueba:")
print(por_anio.corr(method="spearman").round(2).to_string())

# --- Paso 4: mapas --------------------------------------------------------------------
print("Paso 4: mapas...", flush=True)
grilla = pyogrio.read_dataframe(GRILLA, columns=["id_celda", "col", "fila"], read_geometry=False)
grilla = grilla.merge(celdas, left_on="id_celda", right_index=True, how="left")
c0, f0 = grilla["col"].min(), grilla["fila"].min()
n_col, n_fila = grilla["col"].max() - c0 + 1, grilla["fila"].max() - f0 + 1
borde = (c0 * TAMANIO_CELDA, (c0 + n_col) * TAMANIO_CELDA, f0 * TAMANIO_CELDA, (f0 + n_fila) * TAMANIO_CELDA)
limite = gpd.read_file(LIMITE_MUNICIPIO).to_crs(CRS_METROS)


def a_imagen(columna):
    """Matriz con el valor de cada celda; afuera del municipio (o sin dato) queda vacío → blanco."""
    imagen = np.full((n_fila, n_col), np.nan)
    imagen[grilla["fila"] - f0, grilla["col"] - c0] = grilla[columna].to_numpy()
    return imagen


plt.rcParams.update({"font.size": 7, "text.color": COLOR_TEXTO, "xtick.color": COLOR_TEXTO_2,
                     "ytick.color": COLOR_TEXTO_2})
ALTO_MAPA, ALTO_TITULO, ALTO_BARRA, MARGEN, SEPARACION = 2.25, 0.42, 0.40, 0.04, 0.22
ancho_mapa = ALTO_MAPA * n_col / n_fila
ancho, alto = 3 * ancho_mapa + 2 * SEPARACION + 2 * MARGEN, ALTO_TITULO + ALTO_MAPA + ALTO_BARRA
fig = plt.figure(figsize=(ancho, alto))
# El cambio, en escala "simétrica logarítmica": lineal cerca de cero y logarítmica en las colas, para ver a la vez
# las muchas celdas con cambios chicos y las pocas con cambios grandes. Misma escala en el ITBI y el placebo.
tope = np.nanpercentile(np.abs(celdas[["cambio_itbi", "cambio_placebo"]].to_numpy()), 99.5)
mapas = [("error_sin", f"Error sin ITBI\n(delitos por {NIVEL})", LinearSegmentedColormap.from_list("e", COLORES_ERROR),
          LogNorm(vmin=0.1, vmax=np.nanpercentile(celdas["error_sin"], 99.5))),
         ("cambio_itbi", "Cambio al sumar el ITBI\n(azul = mejora, rojo = empeora)",
          LinearSegmentedColormap.from_list("c", COLORES_CAMBIO), SymLogNorm(0.05, vmin=-tope, vmax=tope, base=10)),
         ("cambio_placebo", "Cambio con ITBI mezclado\n(placebo: solo azar)",
          LinearSegmentedColormap.from_list("c", COLORES_CAMBIO), SymLogNorm(0.05, vmin=-tope, vmax=tope, base=10))]
for i, (columna, titulo, escala, norma) in enumerate(mapas):
    x = MARGEN + i * (ancho_mapa + SEPARACION)
    eje = fig.add_axes([x / ancho, ALTO_BARRA / alto, ancho_mapa / ancho, ALTO_MAPA / alto])
    eje_barra = fig.add_axes([(x + 0.12 * ancho_mapa) / ancho, 0.17 / alto, 0.84 * ancho_mapa / ancho, 0.07 / alto])
    escala.set_bad("white")
    escala.set_under(escala(0.0) if columna != "error_sin" else "#e6e6e6")
    imagen = a_imagen(columna)
    dibujo = eje.imshow(np.ma.masked_invalid(imagen), origin="lower", extent=borde, cmap=escala, norm=norma,
                        interpolation="nearest")
    limite.boundary.plot(ax=eje, color=COLOR_TEXTO_2, linewidth=0.4)
    eje.set_xlim(borde[0], borde[1])
    eje.set_ylim(borde[2], borde[3])
    eje.set_title(titulo, fontsize=7, fontweight="bold", pad=3)
    eje.set_axis_off()
    barra = plt.colorbar(dibujo, cax=eje_barra, orientation="horizontal", extend="both")
    barra.ax.tick_params(labelsize=5.5, length=1.5, pad=1)
    barra.outline.set_visible(False)
    marcas = [0.1, 1, 10, 100] if columna == "error_sin" else [-1, -0.1, 0, 0.1, 1]
    barra.set_ticks([t for t in marcas if norma.vmin <= t <= norma.vmax])
    barra.set_ticklabels([f"{t:g}".replace(".", ",") for t in barra.get_ticks()])
    if i == 0:                              # escala gráfica de 10 km
        xe, ye = borde[1] - 15_000, borde[2] + 4_000
        eje.plot([xe, xe + 10_000], [ye, ye], color=COLOR_TEXTO, linewidth=1)
        eje.text(xe + 5_000, ye + 1_200, "10 km", ha="center", fontsize=6)
for extension in ["pdf", "png"]:
    fig.savefig(FIGURAS / f"mapa_errores_rf_{NIVEL}.{extension}", dpi=400)
plt.close(fig)

# --- Paso 5: distribución del cambio entre las celdas -----------------------------------
# Solo las celdas donde algo cambia (en la mayoría, sin delitos ni ventas, el cambio es casi cero)
print("Paso 5: distribución...", flush=True)
fig, eje = plt.subplots(figsize=(4.6, 2.4), layout="constrained")
cortes = np.concatenate([-np.logspace(1.5, -2, 36), np.logspace(-2, 1.5, 36)])
for col, nombre, color, estilo in [("cambio_itbi", "Con ITBI", "#257de0", "-"),
                                   ("cambio_placebo", "Con ITBI mezclado (placebo)", "#8a8a8a", "--")]:
    cuenta, _ = np.histogram(celdas[col].clip(cortes[0], cortes[-1]), bins=cortes)
    eje.stairs(cuenta, cortes, color=color, linestyle=estilo, linewidth=1.3, label=nombre)
eje.set_xscale("symlog", linthresh=0.01)
eje.set_yscale("log")
eje.axvline(0, color="#b0b0b0", linewidth=0.8, zorder=0)
eje.set_xlabel(f"Cambio en el error de la celda (delitos por {NIVEL})\n← mejora          empeora →")
eje.set_ylabel("Celdas")
eje.legend(frameon=False, fontsize=7)
eje.spines[["top", "right"]].set_visible(False)
for extension in ["pdf", "png"]:
    fig.savefig(FIGURAS / f"distribucion_errores_rf_{NIVEL}.{extension}", dpi=400)
plt.close(fig)

# --- Paso 6: ¿en qué tipo de celda mejora o empeora? -----------------------------------------
# Grupos por cuánto crimen y cuántas ventas tuvo la celda. Lo que se reparte es el error cuadrático total: así se ve
# qué grupos explican que el ITBI no mejore el error promedio.
print("Paso 6: por grupos de celdas...", flush=True)
celdas["grupo_crimen"] = pd.cut(celdas["crimen_medio"], [-np.inf, 0, 2, 10, 40, np.inf],
                                labels=["0", "hasta 2", "2 a 10", "10 a 40", "más de 40"])
celdas["grupo_ventas"] = pd.cut(celdas["ventas_medias"], [-np.inf, 0, 2, 10, np.inf],
                                labels=["0", "hasta 2", "2 a 10", "más de 10"])
n_celdas = len(celdas)
for grupo, titulo in [("grupo_crimen", "delitos por año (promedio 2011–2015)"),
                      ("grupo_ventas", "compraventas por año (promedio 2011–2015)")]:
    tabla = celdas.groupby(grupo, observed=True).agg(
        celdas=("delitos", "size"), error_sin=("error_sin", "mean"),
        mejora=("cambio_itbi", lambda c: (c < -UMBRAL).mean()), empeora=("cambio_itbi", lambda c: (c > UMBRAL).mean()),
        aporte_itbi=("e2_con", "sum"), aporte_placebo=("e2_placebo", "sum"), base=("e2_sin", "sum"))
    # Aporte de cada grupo al cambio del error cuadrático medio de toda la ciudad
    tabla["aporte_itbi"] = (tabla["aporte_itbi"] - tabla["base"]) / n_celdas
    tabla["aporte_placebo"] = (tabla["aporte_placebo"] - tabla["base"]) / n_celdas
    print(f"\n   Según {titulo}:")
    print(tabla.drop(columns="base").round(3).to_string())

fig, ejes = plt.subplots(1, 2, figsize=(6.2, 2.4), layout="constrained", sharey=True)
for eje, (grupo, titulo) in zip(ejes, [("grupo_crimen", "Delitos por año"), ("grupo_ventas", "Compraventas por año")]):
    tabla = celdas.groupby(grupo, observed=True)[["e2_sin", "e2_con", "e2_placebo"]].sum()
    aporte = tabla[["e2_con", "e2_placebo"]].sub(tabla["e2_sin"], axis=0) / n_celdas
    posicion = np.arange(len(aporte))
    eje.bar(posicion - 0.2, aporte["e2_con"], 0.4, color="#257de0", label="Con ITBI")
    eje.bar(posicion + 0.2, aporte["e2_placebo"], 0.4, color="white", edgecolor="#257de0", label="Placebo")
    eje.axhline(0, color="#b0b0b0", linewidth=0.8)
    eje.set_xticks(posicion, aporte.index, fontsize=6.5)
    eje.set_xlabel(titulo + " (2011–2015)")
    eje.spines[["top", "right"]].set_visible(False)
ejes[0].set_ylabel("Aporte al cambio del\nerror cuadrático (↓ mejora)")
ejes[0].legend(frameon=False, fontsize=7)
for extension in ["pdf", "png"]:
    fig.savefig(FIGURAS / f"errores_por_grupo_rf_{NIVEL}.{extension}", dpi=400)
plt.close(fig)
print(f"\nGuardado en {SALIDA} y {FIGURAS}")
