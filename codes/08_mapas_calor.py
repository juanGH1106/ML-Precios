# =============================================================================
# 08_mapas_calor.py
# Mapas de calor de São Paulo sobre la grilla de 200 m, para la motivación de la presentación:
# ¿el crimen y el mercado inmobiliario se concentran en los mismos lugares?
# Una figura con dos mapas: todos los delitos a la izquierda (crimen_total del panel, lo que
# predecimos) y las compraventas del ITBI a la derecha.
#
# Cómo correrlo (desde la raíz del repo):   python codes/08_mapas_calor.py
# Antes hay que haber corrido: 00_grilla.py y 05_panel.py
#
# Resultado (en Presentacion/nueva/figuras/): mapa_calor_delitos_ventas.pdf (para el Beamer) y .png.
# Las figuras tienen el tamaño de la diapositiva, así la letra se lee igual que en el PDF.
# Además imprime cuánto se concentran el crimen y las ventas, cuánto se parecen los mapas y los
# números de la diapositiva "Estadísticas descriptivas".
# =============================================================================

# --- Paso 0: librerías -------------------------------------------------------
import numpy as np
import pandas as pd
import geopandas as gpd
import pyogrio
import matplotlib
matplotlib.use("Agg")                       # dibuja sin abrir ventanas
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from comun import DATA_PROCESSED, GRILLA, LIMITE_MUNICIPIO, FIGURAS, TAMANIO_CELDA, CRS_METROS

# --- Paso 1: parámetros ------------------------------------------------------
ANIO_INICIO, ANIO_FIN = 2011, 2022
ANIOS_CRIMEN_FALTANTE = [2013, 2017]        # años incompletos en SPSafe: no se cuentan
# Colores: una escala de un solo color, de claro (poco) a oscuro (mucho).
# Crimen en naranja (el color de acento de la presentación), ventas en azul.
COLORES_CRIMEN = ["#fde3d3", "#f9b48a", "#f47230", "#c8501e", "#7a2c0c"]
COLORES_VENTAS = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
COLOR_CERO = "#e6e6e6"        # celdas sin ningún delito / ninguna venta en todo el período
COLOR_TEXTO = "#191919"
COLOR_TEXTO_2 = "#666666"
# Tamaño (pulgadas): pensado para la diapositiva 16:9, así la letra se lee igual que en el Beamer
ALTO_MAPA = 2.25             # alto de cada mapa (el ancho sale de la forma del municipio)
ALTO_TITULO, ALTO_BARRA = 0.22, 0.36    # franja de arriba (título) y de abajo (barra de colores)
MARGEN, SEPARACION = 0.04, 0.18         # bordes y espacio entre los dos mapas

# --- Paso 2: promedio anual por celda ----------------------------------------
print("Paso 2: promedio anual de delitos y ventas por celda...", flush=True)
anios_crimen = (ANIO_FIN - ANIO_INICIO + 1) - len(ANIOS_CRIMEN_FALTANTE)   # 10 años
anios_ventas = ANIO_FIN - ANIO_INICIO + 1                                 # 12 años

# Delitos (crimen_total = todos los delitos) y compraventas: salen del panel
panel = pd.read_parquet(DATA_PROCESSED / "final" / "panel_trimestre.parquet",
                        columns=["id_celda", "crimen_total", "ventas"])
por_celda = panel.groupby("id_celda").agg(delitos=("crimen_total", "sum"), ventas=("ventas", "sum"))
print(f"   delitos: {por_celda['delitos'].sum():,.0f} en {anios_crimen} años · "
      f"compraventas: {por_celda['ventas'].sum():,.0f} en {anios_ventas} años")
por_celda["delitos"] /= anios_crimen               # el panel deja 2013 y 2017 vacíos: no suman
por_celda["ventas"] /= anios_ventas

# --- Paso 3: pasar las celdas a una "imagen" (una matriz fila × columna) -----
# Como la grilla está anclada a múltiplos de 200 m, cada celda es un píxel de la imagen.
grilla = pyogrio.read_dataframe(GRILLA, columns=["id_celda", "col", "fila"], read_geometry=False)
grilla = grilla.merge(por_celda, left_on="id_celda", right_index=True, how="left")
grilla[["delitos", "ventas"]] = grilla[["delitos", "ventas"]].fillna(0)
c0, f0 = grilla["col"].min(), grilla["fila"].min()
n_col, n_fila = grilla["col"].max() - c0 + 1, grilla["fila"].max() - f0 + 1
borde = (c0 * TAMANIO_CELDA, (c0 + n_col) * TAMANIO_CELDA, f0 * TAMANIO_CELDA, (f0 + n_fila) * TAMANIO_CELDA)
limite = gpd.read_file(LIMITE_MUNICIPIO).to_crs(CRS_METROS)


def a_imagen(columna):
    """Matriz con el valor de cada celda; afuera del municipio queda vacío (NaN → blanco)."""
    imagen = np.full((n_fila, n_col), np.nan)
    imagen[grilla["fila"] - f0, grilla["col"] - c0] = grilla[columna].to_numpy()
    return imagen


# --- Paso 4: dibujar ---------------------------------------------------------
plt.rcParams.update({"font.size": 7, "text.color": COLOR_TEXTO, "xtick.color": COLOR_TEXTO_2,
                     "ytick.color": COLOR_TEXTO_2})


def dibujar_mapa(eje, columna, colores, titulo, escala_grafica=False):
    """Un mapa de calor con su barra de colores abajo."""
    escala = LinearSegmentedColormap.from_list(columna, colores)
    escala.set_under(COLOR_CERO)            # los ceros quedan en gris claro
    escala.set_bad("white")                 # afuera del municipio, blanco
    eje, eje_barra = eje
    imagen = a_imagen(columna)
    positivos = imagen[imagen > 0]
    # Escala logarítmica: hay pocas celdas con muchísimo y muchas con casi nada.
    # Mínimo = el valor positivo más chico (1 caso en todo el período), así el gris queda solo para el cero.
    # Tope = percentil 99,5, para que una celda extrema no "apague" el resto.
    norma = LogNorm(vmin=positivos.min(), vmax=np.percentile(positivos, 99.5), clip=False)
    valores = np.ma.masked_invalid(np.where(imagen == 0, 1e-9, imagen))   # 0 → debajo del mínimo → gris
    dibujo = eje.imshow(valores, origin="lower", extent=borde, cmap=escala, norm=norma,
                        interpolation="nearest")
    limite.boundary.plot(ax=eje, color=COLOR_TEXTO_2, linewidth=0.4)
    eje.set_xlim(borde[0], borde[1])
    eje.set_ylim(borde[2], borde[3])
    eje.set_title(titulo, fontsize=8, fontweight="bold", y=1.0, pad=3)   # y fija: misma altura en los dos
    eje.set_axis_off()
    barra = plt.colorbar(dibujo, cax=eje_barra, orientation="horizontal",
                         extend="min")      # el triángulo gris de la izquierda = cero
    barra.ax.tick_params(labelsize=6, length=1.5, pad=1)
    barra.outline.set_visible(False)
    barra.set_ticks([t for t in [0.1, 1, 10, 100, 1000] if norma.vmin <= t <= norma.vmax])
    barra.set_ticklabels([f"{t:g}" for t in barra.get_ticks()])
    if escala_grafica:                      # 10 km, en el espacio vacío de abajo a la derecha
        x, y = borde[1] - 15_000, borde[2] + 4_000
        eje.plot([x, x + 10_000], [y, y], color=COLOR_TEXTO, linewidth=1)
        eje.text(x + 5_000, y + 1_200, "10 km", ha="center", fontsize=6)


def share_top(valores, pct=0.10):
    """Qué parte del total se concentra en el pct% de celdas con más."""
    v = np.sort(valores.to_numpy())[::-1]
    return v[: int(len(v) * pct)].sum() / v.sum()


FIGURAS.mkdir(parents=True, exist_ok=True)
figuras = [("mapa_calor_delitos_ventas", "delitos", "Delitos por año")]
for nombre, columna_crimen, titulo_crimen in figuras:
    print(f"\nPaso 4: {nombre}", flush=True)
    # Ubicación fija de cada mapa y de su barra de colores (en pulgadas, pasadas a fracción)
    ancho_mapa = ALTO_MAPA * n_col / n_fila
    ancho = 2 * ancho_mapa + SEPARACION + 2 * MARGEN
    alto = ALTO_TITULO + ALTO_MAPA + ALTO_BARRA
    fig = plt.figure(figsize=(ancho, alto))
    ejes = []
    for i in range(2):
        x = MARGEN + i * (ancho_mapa + SEPARACION)
        eje = fig.add_axes([x / ancho, ALTO_BARRA / alto, ancho_mapa / ancho, ALTO_MAPA / alto])
        eje_barra = fig.add_axes([(x + 0.12 * ancho_mapa) / ancho, 0.17 / alto,
                                  0.84 * ancho_mapa / ancho, 0.07 / alto])
        ejes.append((eje, eje_barra))
    dibujar_mapa(ejes[0], columna_crimen, COLORES_CRIMEN, titulo_crimen, escala_grafica=True)
    dibujar_mapa(ejes[1], "ventas", COLORES_VENTAS, "Compraventas por año")
    for extension in ["pdf", "png"]:
        fig.savefig(FIGURAS / f"{nombre}.{extension}", dpi=400)
    plt.close(fig)
    # --- Paso 5: números para acompañar el mapa
    print(f"   10% de celdas con más crimen: {share_top(grilla[columna_crimen]):.0%} del crimen · "
          f"10% con más ventas: {share_top(grilla['ventas']):.0%} de las ventas")
    print(f"   celdas sin crimen: {(grilla[columna_crimen] == 0).mean():.0%} · "
          f"sin ventas: {(grilla['ventas'] == 0).mean():.0%}")
    rho = grilla[[columna_crimen, "ventas"]].corr(method="spearman").iloc[0, 1]
    # Ojo: con todas las celdas, la correlación sale alta en buena parte por las celdas vacías
    # (zona rural: cero crimen y cero ventas). Por eso también se calcula solo donde hay de las dos cosas.
    con_ambos = grilla[(grilla[columna_crimen] > 0) & (grilla["ventas"] > 0)]
    rho_ambos = con_ambos[[columna_crimen, "ventas"]].corr(method="spearman").iloc[0, 1]
    print(f"   correlación de rangos (Spearman) crimen-ventas por celda: {rho:.2f} con todas las celdas · "
          f"{rho_ambos:.2f} entre las {len(con_ambos):,} celdas con crimen y ventas")

# --- Paso 6: números de la diapositiva "Estadísticas descriptivas" ------------
print("\nPaso 6: descriptivas por celda (sin contar las celdas en cero)")
for columna, anios in [("delitos", anios_crimen), ("ventas", anios_ventas)]:
    por_anio = grilla.loc[grilla[columna] > 0, columna]      # promedio anual de cada celda
    total = por_anio * anios                                 # total de la celda en todo el período
    print(f"   {columna}: {len(por_anio):,} celdas")
    for nombre, t, a in [("promedio", total.mean(), por_anio.mean()), ("mediana", total.median(), por_anio.median()),
                         ("mínimo", total.min(), por_anio.min()), ("máximo", total.max(), por_anio.max())]:
        print(f"      {nombre}: {t:,.1f} en el período · {a:,.2f} por año")
print("   cantidad de celdas según tengan o no delitos y ventas:")
print(pd.crosstab((grilla["delitos"] > 0).map({True: "con delitos", False: "sin delitos"}),
                  (grilla["ventas"] > 0).map({True: "con ventas", False: "sin ventas"}), margins=True,
                  margins_name="total", rownames=[""], colnames=[""]))
con_ambos = grilla[(grilla["delitos"] > 0) & (grilla["ventas"] > 0)]
print(f"   correlación entre las celdas con delitos y ventas: {con_ambos['delitos'].corr(con_ambos['ventas']):.2f} "
      f"(Pearson) · {con_ambos['delitos'].corr(con_ambos['ventas'], method='spearman'):.2f} (Spearman, de rangos)")

print(f"\nGuardado en {FIGURAS}")
