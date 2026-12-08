# =============================================================================
# 09_scatter_efectos_fijos.py
# ¿Cuando en una celda se vende más que lo habitual, después hay más (o menos) denuncias que lo habitual?
# Dos scatters de delitos de hoy contra ventas del semestre anterior:
#   1) sacándole a cada celda su efecto fijo (su propio promedio) y el efecto de la dummy de 2020
#   2) además, controlando por el volumen de transacciones (precio × cantidad) del semestre anterior,
#      con el teorema FWL: residuos de los delitos contra residuos de las ventas
#
# Cómo correrlo (desde la raíz del repo):   python codes/09_scatter_efectos_fijos.py
# Antes hay que haber corrido: 05_panel.py
#
# Resultado (en Presentacion/nueva/figuras/): scatter_efectos_fijos y scatter_fwl_volumen (.pdf y .png).
# Además imprime la pendiente y la correlación, y varias pruebas para ver si el resultado cambia.
# =============================================================================

# --- Paso 0: librerías -------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # dibuja sin abrir ventanas
import matplotlib.pyplot as plt
from comun import PANEL, NIVEL, ANIO_GUARDADO, FIGURAS, sacar_efecto_fijo, relacion

# --- Paso 1: parámetros ------------------------------------------------------
N_GRUPOS = 20                # grupos de igual tamaño para los puntos naranjas (promedios)
N_PUNTOS = 20_000            # puntos que se dibujan (todos no se verían: son más de 250 mil)
SEMILLA = 1234               # para que siempre salgan los mismos puntos
CELDAS_POR_LADO = 5          # para la prueba con bloques de 1 km (5 celdas de 200 m)
COLOR_PUNTOS, COLOR_PROMEDIO, COLOR_TEXTO, COLOR_TEXTO_2 = "#338ced", "#c8501e", "#191919", "#666666"

# --- Paso 2: datos -----------------------------------------------------------
# Delitos del semestre y ventas del semestre ANTERIOR. Las mismas filas que los modelos (sin 2022, que está guardado).
# Solo celdas que alguna vez tuvieron delitos y ventas: en las demás no hay nada que comparar.
panel = pd.read_parquet(PANEL, columns=["id_celda", "anio", "periodo_idx", "crimen_total", "ventas", "ventas_lag1",
                                        "volumen_ventas_lag1", "fila_modelo"], filters=[("anio", "<", ANIO_GUARDADO)])
totales = panel.groupby("id_celda")[["crimen_total", "ventas"]].sum()
con_ambos = totales[(totales["crimen_total"] > 0) & (totales["ventas"] > 0)].index
datos = panel[panel["fila_modelo"] & panel["id_celda"].isin(con_ambos)].copy()
datos["delitos"] = datos["crimen_total"].astype(float)
datos["ventas_previas"] = datos["ventas_lag1"].astype(float)
datos["volumen_previo"] = datos["volumen_ventas_lag1"].astype(float)     # millones de R$
celda, anio, periodo = datos["id_celda"], datos["anio"], datos["periodo_idx"]
print(f"{len(datos):,} observaciones: {celda.nunique():,} celdas × {periodo.nunique()} {NIVEL}s")


# --- Paso 3: sacar los efectos fijos -----------------------------------------
# (sacar_efecto_fijo y relacion están en comun.py: también las usa 10_scatter_por_tipo.py)
def residuo(valores, control):
    """Lo que queda de `valores` después de sacarle lo que explica linealmente `control`.
    (Las dos ya vienen sin efecto fijo, así que tienen promedio cero y no hace falta constante.)"""
    return valores - control * (valores * control).sum() / (control * control).sum()


# Gráfico 1: efecto fijo de celda y dummy de 2020
y = sacar_efecto_fijo(datos["delitos"], celda, anio)
x = sacar_efecto_fijo(datos["ventas_previas"], celda, anio)
# Gráfico 2: además, controlando por el volumen (millones de R$) del semestre anterior.
# Teorema FWL (Frisch-Waugh-Lovell): si a los delitos de hoy y a las ventas de ayer les sacamos lo que
# explican el efecto fijo y el volumen, la pendiente entre los dos residuos es IGUAL al coeficiente de
# las ventas en la regresión completa: delitos = ventas + volumen + efecto fijo de celda.
volumen = sacar_efecto_fijo(datos["volumen_previo"], celda, anio)
y_fwl, x_fwl = residuo(y, volumen), residuo(x, volumen)

# --- Paso 4: los gráficos ----------------------------------------------------
plt.rcParams.update({"font.size": 7, "text.color": COLOR_TEXTO, "axes.labelcolor": COLOR_TEXTO,
                     "xtick.color": COLOR_TEXTO_2, "ytick.color": COLOR_TEXTO_2})
FIGURAS.mkdir(parents=True, exist_ok=True)


def limites(valores):
    """Los ejes van del percentil 1 al 99 (hay pocos valores muy extremos: Carnaval, edificios nuevos)."""
    return np.percentile(valores, [1, 99])


def dibujar_scatter(y, x, nombre_archivo, titulo_x, titulo_y):
    """Muestra de puntos + promedios por grupo + recta. Los promedios y la recta usan TODOS los datos."""
    pendiente = relacion(y, x, celda)[0]
    grupo = pd.qcut(x.rank(method="first"), N_GRUPOS, labels=False)
    promedios = pd.DataFrame({"x": x, "y": y}).groupby(grupo).mean()
    lim_x, lim_y = limites(x), limites(y)
    muestra = x.sample(N_PUNTOS, random_state=SEMILLA).index
    fig, eje = plt.subplots(figsize=(4.2, 2.7), layout="constrained")
    eje.axhline(0, color="#d0d0d0", linewidth=0.6, zorder=0)
    eje.axvline(0, color="#d0d0d0", linewidth=0.6, zorder=0)
    eje.scatter(x[muestra], y[muestra], s=2, color=COLOR_PUNTOS, alpha=0.18, linewidths=0, rasterized=True,
                label=f"Celda-{NIVEL} (muestra)")
    eje.plot(lim_x, pendiente * lim_x, color=COLOR_TEXTO, linewidth=1, label="Recta de regresión")
    eje.scatter(promedios["x"], promedios["y"], s=20, color=COLOR_PROMEDIO, edgecolors="white", linewidths=0.6,
                zorder=3, label=f"Promedio por grupo ({N_GRUPOS} grupos)")
    eje.set_xlim(*lim_x)
    eje.set_ylim(*lim_y)
    eje.set_xlabel(titulo_x)
    eje.set_ylabel(titulo_y)
    eje.spines[["top", "right"]].set_visible(False)
    eje.spines[["left", "bottom"]].set_color("#b0b0b0")
    eje.tick_params(length=2, color="#b0b0b0")
    leyenda = fig.legend(loc="outside upper center", ncols=3, fontsize=5.5, frameon=False, columnspacing=1,
                         handletextpad=0.4)     # arriba del gráfico, para no tapar puntos
    leyenda.legend_handles[0].set_alpha(1)      # en la leyenda, el punto sin transparencia
    leyenda.legend_handles[0].set_sizes([8])
    for extension in ["pdf", "png"]:
        fig.savefig(FIGURAS / f"{nombre_archivo}.{extension}", dpi=400)
    plt.close(fig)


dibujar_scatter(y, x, "scatter_efectos_fijos", f"Ventas del {NIVEL} anterior (desvío del promedio de la celda)",
                f"Delitos del {NIVEL}\n(desvío del promedio de la celda)")
dibujar_scatter(y_fwl, x_fwl, "scatter_fwl_volumen", f"Ventas del {NIVEL} anterior (residuo)",
                f"Delitos del {NIVEL} (residuo)")

# --- Paso 5: números y pruebas -----------------------------------------------
print(f"\nSin sacar efectos fijos: correlación {datos['delitos'].corr(datos['ventas_previas']):.3f}")
print("Sacando el efecto fijo (pendiente, error estándar, correlación):")


def mostrar(nombre, y, x, celda):
    print(f"   {nombre:58s} {'%8.4f  (%.4f)  %7.4f' % relacion(y, x, celda)}")


mostrar("de celda y dummy 2020 (gráfico 1)", y, x, celda)
mostrar(f"de celda y de {NIVEL}", sacar_efecto_fijo(datos["delitos"], celda, anio, periodo),
        sacar_efecto_fijo(datos["ventas_previas"], celda, anio, periodo), celda)
centro = x.between(*limites(x)) & y.between(*limites(y))
mostrar("de celda, sin el 1% más extremo de cada lado", y[centro], x[centro], celda[centro])
# En logaritmos: log(1 + valor), porque hay muchos ceros
log_y, log_x = np.log1p(datos["delitos"]), np.log1p(datos["ventas_previas"])
mostrar("de celda, en logaritmos", sacar_efecto_fijo(log_y, celda, anio), sacar_efecto_fijo(log_x, celda, anio), celda)
mostrar(f"de celda y de {NIVEL}, en logaritmos", sacar_efecto_fijo(log_y, celda, anio, periodo),
        sacar_efecto_fijo(log_x, celda, anio, periodo), celda)
# Bloques de 1 km: si en celdas de 200 m hubiera demasiado ruido, acá debería aparecer la relación
partes = datos["id_celda"].str.extract(r"c(\d+)_f(\d+)").astype(int) // CELDAS_POR_LADO
bloques = (datos.assign(bloque=partes[0].astype(str) + "_" + partes[1].astype(str))
           .groupby(["bloque", "periodo_idx", "anio"])[["delitos", "ventas_previas"]].sum().reset_index())
for nombre, f in [("", lambda v: v), (", en logaritmos", np.log1p)]:
    for con_periodo in [None, bloques["periodo_idx"]]:
        mostrar(f"bloques de 1 km{f' y {NIVEL}' if con_periodo is not None else ''}{nombre}",
                sacar_efecto_fijo(f(bloques["delitos"]), bloques["bloque"], bloques["anio"], con_periodo),
                sacar_efecto_fijo(f(bloques["ventas_previas"]), bloques["bloque"], bloques["anio"], con_periodo),
                bloques["bloque"])

# Controlando por el volumen del semestre anterior (FWL)
print(f"\nControlando además por el volumen del {NIVEL} anterior:")
mostrar("de celda + volumen (gráfico 2)", y_fwl, x_fwl, celda)
completa = np.linalg.lstsq(np.column_stack([x, volumen]), y, rcond=None)[0]
print(f"   Control del teorema: en la regresión completa, ventas = {completa[0]:.4f} (tiene que dar igual) · "
      f"volumen = {completa[1]:.4f}")
print(f"   Correlación ventas-volumen (sin efecto fijo): {np.corrcoef(x, volumen)[0, 1]:.2f} · "
      f"de la variación de las ventas queda {(x_fwl ** 2).sum() / (x ** 2).sum():.0%}")
y_t, x_t, v_t = (sacar_efecto_fijo(datos[c], celda, anio, periodo) for c in ["delitos", "ventas_previas", "volumen_previo"])
mostrar(f"de celda y de {NIVEL} + volumen", residuo(y_t, v_t), residuo(x_t, v_t), celda)
mostrar("coeficiente del volumen (millones de R$), de celda", residuo(y, x), residuo(volumen, x), celda)
mostrar(f"coeficiente del volumen, de celda y de {NIVEL}", residuo(y_t, x_t), residuo(v_t, x_t), celda)
log_v = np.log1p(datos["volumen_previo"])
for nombre, con_periodo in [("de celda + volumen, en logaritmos", None), (f"de celda y de {NIVEL} + volumen, en logaritmos", periodo)]:
    y_l, x_l, v_l = (sacar_efecto_fijo(s, celda, anio, con_periodo) for s in [log_y, log_x, log_v])
    mostrar(nombre, residuo(y_l, v_l), residuo(x_l, v_l), celda)
print(f"\nGuardado en {FIGURAS}")
