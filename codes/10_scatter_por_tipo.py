# =============================================================================
# 10_scatter_por_tipo.py
# Delitos de hoy contra transacciones del semestre anterior, sacando el efecto fijo de cada celda y la dummy de 2020,
# separando las transacciones con colores:
#   1) por tipo de transacción: compraventa, remate, ejecución por deuda, dación o permuta, otras
#   2) por tipo de inmueble (solo compraventas): vivienda, obra nueva, cochera, terreno, comercial y otros
#   3) solo viviendas, con un color por transacción: compraventa, remate, otro
#   4) solo remates, con un color por inmueble: vivienda, comercio, terreno, otro
#
# Cómo correrlo (desde la raíz del repo):   python codes/10_scatter_por_tipo.py
# Antes hay que haber corrido: 04_itbi.py y 05_panel.py
#
# Resultado (en Presentacion/nueva/figuras/): scatter_tipo_transaccion, scatter_tipo_inmueble,
#   scatter_vivienda_por_transaccion y scatter_remate_por_inmueble (.pdf y .png).
# Además imprime la pendiente de cada tipo, varias pruebas y el cuadro de la diapositiva "Variables candidatas".
# =============================================================================

# --- Paso 0: librerías -------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # dibuja sin abrir ventanas
import matplotlib.pyplot as plt
import matplotlib.ticker
from comun import (DATA_PROCESSED, PANEL, FIGURAS, NIVEL, ANIO_INICIO, ANIO_FIN, ANIO_GUARDADO, indice_periodo,
                   clasificar_itbi, sacar_efecto_fijo, relacion)

# --- Paso 1: parámetros ------------------------------------------------------
N_PUNTOS = 3_000             # por panel: hasta 3.000 observaciones con transacciones de ese tipo y 3.000 sin
SEMILLA = 1234               # para que siempre salgan los mismos puntos
COLORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]    # uno por tipo, siempre en este orden
COLOR_TEXTO, COLOR_TEXTO_2 = "#191919", "#666666"
# Gráficos 3 y 4: cada cosa mantiene el color que tiene en los gráficos 1 y 2; "Otro" va en gris
COLORES_VIVIENDA = {"Compraventa": "#257de0", "Remate": "#f47230", "Otro": "#8a8a8a"}
COLORES_REMATE = {"Vivienda": "#257de0", "Comercio": "#ee7fac", "Terreno": "#f2a600", "Otro": "#8a8a8a"}
N_PUNTOS_COLOR = 1_500       # hasta cuántos puntos por color en los gráficos 3 y 4

# --- Paso 2: clasificar las transacciones ------------------------------------
itbi = pd.read_parquet(DATA_PROCESSED / "itbi_ventas.parquet",
                       columns=["id_celda", "en_grilla", "es_compraventa", "venta_en_lote_madre", "naturaleza",
                                "desc_uso_iptu", "anio_transaccion", "mes_transaccion"])
itbi = itbi[itbi["en_grilla"] & itbi["anio_transaccion"].between(ANIO_INICIO, ANIO_FIN)].copy()
itbi = clasificar_itbi(itbi)                # tipo de transacción y de inmueble: la regla está en comun.py
itbi["transaccion_3"] = itbi["tipo_transaccion"].where(itbi["tipo_transaccion"].isin(["Compraventa", "Remate"]), "Otro")
# Una transacción del semestre t-1 "se ve" desde el semestre t: por eso el + 1
itbi["periodo_idx"] = indice_periodo(itbi["anio_transaccion"], itbi["mes_transaccion"]) + 1

# --- Paso 3: las mismas celdas y semestres que 09_scatter_efectos_fijos.py (sin 2022) --------
panel = pd.read_parquet(PANEL, columns=["id_celda", "anio", "periodo_idx", "crimen_total", "ventas", "ventas_lag1",
                                        "fila_modelo"], filters=[("anio", "<", ANIO_GUARDADO)])
totales = panel.groupby("id_celda")[["crimen_total", "ventas"]].sum()
con_ambos = totales[(totales["crimen_total"] > 0) & (totales["ventas"] > 0)].index
base = panel[panel["fila_modelo"] & panel["id_celda"].isin(con_ambos)].reset_index(drop=True)
celda, anio, periodo = base["id_celda"], base["anio"], base["periodo_idx"]
delitos = base["crimen_total"].astype(float)
y = sacar_efecto_fijo(delitos, celda, anio)
print(f"{len(base):,} observaciones: {celda.nunique():,} celdas × {periodo.nunique()} {NIVEL}s")


def contar_por_tipo(transacciones, columna, tipos):
    """Cuántas transacciones de cada tipo hubo en la celda en el semestre anterior."""
    conteo = transacciones.groupby(["id_celda", "periodo_idx", columna]).size().unstack(fill_value=0)[tipos]
    return base[["id_celda", "periodo_idx"]].merge(conteo.reset_index(), how="left",
                                                   on=["id_celda", "periodo_idx"])[tipos].fillna(0).astype(float)


# --- Paso 4: gráfico y números -----------------------------------------------
plt.rcParams.update({"font.size": 6, "text.color": COLOR_TEXTO, "axes.labelcolor": COLOR_TEXTO,
                     "xtick.color": COLOR_TEXTO_2, "ytick.color": COLOR_TEXTO_2})
FIGURAS.mkdir(parents=True, exist_ok=True)


def limpiar(eje):
    eje.spines[["top", "right"]].set_visible(False)
    eje.spines[["left", "bottom"]].set_color("#b0b0b0")
    eje.tick_params(length=2, color="#b0b0b0")


def grafico_por_tipo(conteo, nombre_archivo):
    """Un panel por tipo (mismos ejes, así las rectas se comparan) y un panel final con las pendientes."""
    print(f"\n{nombre_archivo}\n   {'':20s} transacciones · {NIVEL}s con alguna · pendiente (error est.) · "
          f"con efecto de {NIVEL} · todos los tipos juntos · sin delitos extremos")
    desvios = conteo.apply(lambda s: sacar_efecto_fijo(s, celda, anio))
    juntos = np.linalg.lstsq(desvios.to_numpy(), y.to_numpy(), rcond=None)[0]   # todos en una sola regresión
    y_t = sacar_efecto_fijo(delitos, celda, anio, periodo)
    sin_extremos = y.between(*np.percentile(y, [1, 99]))
    azar = np.random.default_rng(SEMILLA)
    fig, ejes = plt.subplots(2, 3, figsize=(6.0, 2.4), layout="constrained")
    resumen = []
    for k, (tipo, color) in enumerate(zip(conteo.columns, COLORES)):
        x, eje = desvios[tipo], ejes.flat[k]
        pendiente, error, _ = relacion(y, x, celda)
        resumen.append((pendiente, error))
        # Muestra de puntos: mitad con transacciones de ese tipo, mitad sin (si no, casi todo sería "sin")
        puntos = np.concatenate([azar.choice(f, min(N_PUNTOS, len(f)), replace=False)
                                 for f in (np.flatnonzero(conteo[tipo] > 0), np.flatnonzero(conteo[tipo] == 0))])
        eje.axhline(0, color="#d0d0d0", linewidth=0.5, zorder=0)
        eje.scatter(x.iloc[puntos], y.iloc[puntos], s=1.5, color=color, alpha=0.35, linewidths=0, rasterized=True)
        eje.plot([-3, 5], [-3 * pendiente, 5 * pendiente], color=COLOR_TEXTO, linewidth=1)
        eje.set_xlim(-3, 5)
        eje.set_ylim(-9, 12)
        eje.set_xticks([-2, 0, 2, 4])
        eje.set_yticks([-5, 0, 5, 10], ["-5", "0", "5", "10"] if k in (0, 3) else [])      # números solo a la izquierda
        eje.set_title(tipo, fontsize=7, fontweight="bold", pad=3)
        limpiar(eje)
        x_t = sacar_efecto_fijo(conteo[tipo], celda, anio, periodo)
        print(f"   {tipo:20s} {conteo[tipo].sum():9,.0f} · {(conteo[tipo] > 0).mean():6.1%} · "
              f"{pendiente:7.4f} ({error:.4f}) · {'%7.4f (%.4f)' % relacion(y_t, x_t, celda)[:2]} · {juntos[k]:7.4f} · "
              f"{'%7.4f (%.4f)' % relacion(y[sin_extremos], x[sin_extremos], celda[sin_extremos])[:2]}")
    # Panel final: la pendiente de cada tipo con su intervalo de confianza del 95%
    eje = ejes.flat[5]
    eje.axvline(0, color="#b0b0b0", linewidth=0.6, zorder=0)
    for k, ((pendiente, error), color) in enumerate(zip(resumen, COLORES)):
        eje.plot([pendiente - 1.96 * error, pendiente + 1.96 * error], [k, k], color=color, linewidth=1.5)
        eje.scatter(pendiente, k, s=16, color=color, edgecolors="white", linewidths=0.5, zorder=3)
        eje.text(0, k, conteo.columns[k], fontsize=5.5, va="center", transform=eje.get_yaxis_transform())
    eje.set_yticks([])
    eje.set_ylim(len(resumen) - 0.5, -0.5)      # el primer tipo arriba
    # A la izquierda de los intervalos dejamos lugar para los nombres
    minimo, maximo = min(p - 1.96 * e for p, e in resumen), max(p + 1.96 * e for p, e in resumen)
    marcas = [m for m in matplotlib.ticker.MaxNLocator(3).tick_values(minimo, maximo) if minimo <= m <= maximo]
    eje.set_xticks(marcas, [f"{m:.2f}" for m in marcas])
    eje.set_xlim(minimo - 0.75 * (maximo - minimo), maximo + 0.03 * (maximo - minimo))
    eje.set_title("Pendiente (IC 95%)", fontsize=7, fontweight="bold", pad=3)
    eje.set_xlabel("Delitos por cada\ntransacción más")
    limpiar(eje)
    eje.spines["left"].set_visible(False)
    for columna in (0, 1):
        ejes[1, columna].set_xlabel(f"Transacciones, {NIVEL} anterior\n(desvío del promedio de la celda)")
    for fila in (0, 1):
        ejes[fila, 0].set_ylabel("Delitos (desvío)")
    for extension in ["pdf", "png"]:
        fig.savefig(FIGURAS / f"{nombre_archivo}.{extension}", dpi=400)
    plt.close(fig)


def grafico_superpuesto(conteo, colores, nombre_archivo, titulo_x):
    """Un solo plot con un color por tipo, y al lado la pendiente de cada uno.
    Puntos: celdas-semestre que tuvieron al menos una transacción de ese tipo (una muestra de cada color)."""
    print(f"\n{nombre_archivo}\n   {'':20s} transacciones · {NIVEL}s con alguna · pendiente (error est.) · "
          f"con efecto de {NIVEL} · sin delitos extremos")
    azar = np.random.default_rng(SEMILLA)
    y_t = sacar_efecto_fijo(delitos, celda, anio, periodo)
    sin_extremos = y.between(*np.percentile(y, [1, 99]))
    fig, (eje, eje_pendiente) = plt.subplots(1, 2, figsize=(6.0, 2.4), layout="constrained", width_ratios=[2.1, 1])
    eje.axhline(0, color="#d0d0d0", linewidth=0.5, zorder=0)
    eje_pendiente.axvline(0, color="#b0b0b0", linewidth=0.6, zorder=0)
    puntos, resumen = [], []
    for k, (tipo, color) in enumerate(colores.items()):
        x = sacar_efecto_fijo(conteo[tipo], celda, anio)
        pendiente, error, _ = relacion(y, x, celda)
        resumen.append((pendiente, error))
        filas = np.flatnonzero(conteo[tipo] > 0)
        filas = azar.choice(filas, min(N_PUNTOS_COLOR, len(filas)), replace=False)
        puntos.append(pd.DataFrame({"x": x.iloc[filas], "y": y.iloc[filas], "color": color}))
        eje.plot([-2, 5], [-2 * pendiente, 5 * pendiente], color=color, linewidth=1.6, zorder=3, label=tipo)
        eje_pendiente.plot([pendiente - 1.96 * error, pendiente + 1.96 * error], [k, k], color=color, linewidth=1.5)
        eje_pendiente.scatter(pendiente, k, s=16, color=color, edgecolors="white", linewidths=0.5, zorder=3)
        eje_pendiente.text(0, k, tipo, fontsize=6, va="center", transform=eje_pendiente.get_yaxis_transform())
        x_t = sacar_efecto_fijo(conteo[tipo], celda, anio, periodo)
        print(f"   {tipo:20s} {conteo[tipo].sum():9,.0f} · {(conteo[tipo] > 0).mean():6.2%} · {pendiente:7.4f} ({error:.4f}) · "
              f"{'%7.4f (%.4f)' % relacion(y_t, x_t, celda)[:2]} · "
              f"{'%7.4f (%.4f)' % relacion(y[sin_extremos], x[sin_extremos], celda[sin_extremos])[:2]}")
    puntos = pd.concat(puntos).sample(frac=1, random_state=SEMILLA)     # orden al azar: ningún color tapa a otro
    ruido = azar.uniform(-0.15, 0.15, len(puntos))      # ruido horizontal, solo para el dibujo: si no, se apilan en el 1
    eje.scatter(puntos["x"] + ruido, puntos["y"], s=4, c=puntos["color"], alpha=0.55, linewidths=0, rasterized=True)
    eje.set_xlim(-2, 5)
    eje.set_ylim(-9, 12)
    eje.set_xlabel(titulo_x)
    eje.set_ylabel("Delitos (desvío)")
    eje.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=len(colores), fontsize=6.5, frameon=False)
    limpiar(eje)
    eje_pendiente.set_yticks([])
    eje_pendiente.set_ylim(len(resumen) - 0.5, -0.5)
    minimo, maximo = min(p - 1.96 * e for p, e in resumen), max(p + 1.96 * e for p, e in resumen)
    marcas = [m for m in matplotlib.ticker.MaxNLocator(3).tick_values(minimo, maximo) if minimo <= m <= maximo]
    eje_pendiente.set_xticks(marcas, [f"{m:.1f}" for m in marcas])
    eje_pendiente.set_xlim(minimo - 0.55 * (maximo - minimo), maximo + 0.03 * (maximo - minimo))
    eje_pendiente.set_title("Pendiente (IC 95%)", fontsize=7, fontweight="bold", pad=3)
    eje_pendiente.set_xlabel("Delitos por cada transacción más")
    limpiar(eje_pendiente)
    eje_pendiente.spines["left"].set_visible(False)
    for extension in ["pdf", "png"]:
        fig.savefig(FIGURAS / f"{nombre_archivo}.{extension}", dpi=400)
    plt.close(fig)


por_transaccion = contar_por_tipo(itbi, "tipo_transaccion",
                                  ["Compraventa", "Remate", "Ejecución por deuda", "Dación o permuta", "Otras"])
por_inmueble = contar_por_tipo(itbi[itbi["es_compraventa"]], "tipo_inmueble",
                               ["Vivienda", "Obra nueva", "Cochera", "Terreno", "Comercial y otros"])
# Control: las compraventas tienen que coincidir con las del panel, contadas de las dos formas
assert (por_transaccion["Compraventa"] == base["ventas_lag1"]).all()
assert (por_inmueble.sum(axis=1) == base["ventas_lag1"]).all()
grafico_por_tipo(por_transaccion, "scatter_tipo_transaccion")
grafico_por_tipo(por_inmueble, "scatter_tipo_inmueble")
# Gráfico 3: solo viviendas, por transacción · Gráfico 4: solo remates, por inmueble
viviendas = contar_por_tipo(itbi[itbi["tipo_inmueble"] == "Vivienda"], "transaccion_3", list(COLORES_VIVIENDA))
remates = contar_por_tipo(itbi[itbi["tipo_transaccion"] == "Remate"], "inmueble_4", list(COLORES_REMATE))
assert (viviendas["Compraventa"] == por_inmueble["Vivienda"]).all()          # mismas viviendas que en el gráfico 2
assert (remates.sum(axis=1) == por_transaccion["Remate"]).all()              # mismos remates que en el gráfico 1
assert (viviendas["Remate"] == remates["Vivienda"]).all()                    # remates de vivienda: igual en los dos
grafico_superpuesto(viviendas, COLORES_VIVIENDA, "scatter_vivienda_por_transaccion",
                    f"Transacciones de viviendas, {NIVEL} anterior (desvío del promedio de la celda)")
grafico_superpuesto(remates, COLORES_REMATE, "scatter_remate_por_inmueble",
                    f"Remates, {NIVEL} anterior (desvío del promedio de la celda)")
print("\nCompraventas por tipo de inmueble:",
      itbi.loc[itbi["es_compraventa"], "tipo_inmueble"].value_counts(normalize=True).round(3).to_dict())
# --- Paso 5: cuadro de la diapositiva "Variables candidatas" (las categorías de los modelos) ---
print(f"\nTransacciones {ANIO_INICIO}–{ANIO_FIN} con las categorías de los modelos:")
print(pd.crosstab(itbi["transaccion_modelo"], itbi["inmueble_modelo"], margins=True, margins_name="Total",
                  rownames=[""], colnames=[""])[["Vivienda", "Comercio", "Otro", "Total"]])
print(f"Guardado en {FIGURAS}")
