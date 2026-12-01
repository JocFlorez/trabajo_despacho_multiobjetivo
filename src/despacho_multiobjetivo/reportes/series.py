"""Gráficas exploratorias de las series diarias (etapa 2.1 del análisis de series de tiempo).

Reciben las series de series/diarias.py (una fila por día, o por día y región) y guardan una imagen PNG.
Colores de la paleta de referencia del skill de visualización: los tres primeros tonos categóricos (azul, naranja,
aqua), los únicos validados para distinguirse entre sí con daltonismo; un solo eje por panel; texto en gris.
Días hábiles: lunes a sábado que no son festivos en Colombia (los sábados se despacha casi como entre semana).
"""
import holidays
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter

from despacho_multiobjetivo.series import autocorrelacion, tendencia

AZUL, NARANJA, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
COLOR_ANIO = {2024: AZUL, 2025: NARANJA, 2026: AQUA}
GRIS_DATO, GRIS_TEXTO, GRIS_SUAVE = "#b5b3ad", "#5f5e5a", "#8a8984"
MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
DIAS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
VARIABLES = {"pedidos": "Pedidos por día", "kilos": "Kilos por día", "flete_pagado": "Flete pagado por día"}
MILES = FuncFormatter(lambda valor, _: f"{valor:,.0f}".replace(",", "."))
FECHA = FuncFormatter(lambda valor, _: f"{MESES[mdates.num2date(valor).month - 1]} {mdates.num2date(valor).year}")
MILLONES = FuncFormatter(lambda valor, _: f"{valor / 1e6:,.1f}".replace(",", "X").replace(".", ",").replace("X", "."))


def _style(ax, titulo: str = "") -> None:
    # Ejes y rejilla discretos, texto en gris
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRIS_SUAVE)
    ax.tick_params(colors=GRIS_TEXTO, labelsize=9)
    ax.grid(axis="y", color="#e6e5e1", linewidth=0.8)
    ax.set_axisbelow(True)
    if titulo:
        ax.set_title(titulo, loc="left", fontsize=11, color="#2b2b29")


def _festivos(fechas: pd.Series) -> pd.Series:
    calendario = holidays.Colombia(years=sorted(fechas.dt.year.unique()))
    return fechas.dt.date.map(lambda dia: dia in calendario).astype(bool)


def _working_days(serie: pd.DataFrame) -> pd.Series:
    # Lunes a sábado que no son festivos
    return (serie["fecha"].dt.dayofweek < 6) & ~_festivos(serie["fecha"])


def monthly_daily_average(serie: pd.DataFrame, variable: str) -> pd.DataFrame:
    # Promedio por día de cada mes y año (meses en las filas 1–12, años en las columnas). Se divide por los días que
    # la serie trae de ese mes, para que los meses incompletos (el arranque y el corte) sean comparables.
    tabla = serie.groupby([serie["fecha"].dt.month, serie["fecha"].dt.year])[variable].mean().unstack()
    tabla.index.name, tabla.columns.name = "mes", "anio"
    return tabla.reindex(range(1, 13))


def zero_share(serie_region: pd.DataFrame) -> pd.Series:
    # Por región: parte de los días hábiles en los que no hubo ningún despacho (de mayor a menor)
    habiles = serie_region[_working_days(serie_region)]
    return (habiles["pedidos"] == 0).groupby(habiles["region"]).mean().sort_values(ascending=False)


def plot_daily_overview(serie: pd.DataFrame, ruta: str) -> None:
    # Cuatro paneles en el tiempo: pedidos, kilos, flete (pagado y actualizado) y peso por pedido. El dato diario en
    # gris y la media móvil de 28 días en color.
    fig, ejes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    # Media móvil: promedio de los días disponibles en la ventana (el flete actualizado puede tener días ocultos)
    indexada = serie.set_index("fecha")
    media = indexada.rolling("28D", min_periods=20).mean()
    sumas = indexada.rolling("28D", min_periods=20).sum()
    # El flete actualizado solo con la ventana completa: si no, el borde donde empieza (días ocultos antes) se
    # promedia con muy pocos días y no es comparable con el pagado
    media["flete_actualizado"] = indexada["flete_actualizado"].rolling("28D", min_periods=28).mean()
    for ax, variable, titulo, formato in ((ejes[0], "pedidos", "Pedidos por día", MILES),
                                          (ejes[1], "kilos", "Kilos por día", MILES)):
        ax.plot(serie["fecha"], serie[variable], color=GRIS_DATO, linewidth=0.6, label="Dato diario")
        ax.plot(media.index, media[variable], color=AZUL, linewidth=2, label="Media móvil de 28 días")
        ax.yaxis.set_major_formatter(formato)
        _style(ax, titulo)
    ejes[0].legend(frameon=False, fontsize=9, loc="upper right")
    for variable, color, nombre in (("flete_pagado", AZUL, "Pagado"), ("flete_actualizado", NARANJA, "Actualizado a tarifas de este año")):
        if serie[variable].notna().any():
            ejes[2].plot(media.index, media[variable], color=color, linewidth=2, label=nombre)
    ejes[2].yaxis.set_major_formatter(MILLONES)
    _style(ejes[2], "Flete por día (millones de pesos, media móvil de 28 días)")
    ejes[2].legend(frameon=False, fontsize=9, loc="upper right")
    ejes[3].plot(sumas.index, sumas["kilos"] / sumas["pedidos"], color=AZUL, linewidth=2)
    ejes[3].yaxis.set_major_formatter(MILES)
    _style(ejes[3], "Kilos por pedido (media móvil de 28 días)")
    ejes[3].xaxis.set_major_formatter(FECHA)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def plot_components(componentes: dict, ruta: str) -> None:
    # Clientes y traslados en el tiempo, media móvil de 28 días: pedidos, kilos, flete pagado y kilos por pedido.
    # componentes: {"Clientes": serie diaria, "Traslados": serie diaria} (series de series/diarias.py)
    colores = [AZUL, NARANJA, AQUA]
    paneles = (("pedidos", "Pedidos por día", MILES), ("kilos", "Kilos por día", MILES),
               ("flete_pagado", "Flete pagado por día (millones de pesos)", MILLONES),
               ("kilos_por_pedido", "Kilos por pedido", MILES))
    fig, ejes = plt.subplots(2, 2, figsize=(14, 7.5), sharex=True)
    for (nombre, serie), color in zip(componentes.items(), colores):
        sumas = serie.set_index("fecha")[["pedidos", "kilos", "flete_pagado"]].rolling("28D", min_periods=28).sum()
        media = sumas / 28
        media["kilos_por_pedido"] = sumas["kilos"] / sumas["pedidos"].replace(0, np.nan)
        for ax, (variable, _, _) in zip(ejes.flat, paneles):
            ax.plot(media.index, media[variable], color=color, linewidth=2, label=nombre)
    for ax, (_, titulo, formato) in zip(ejes.flat, paneles):
        ax.yaxis.set_major_formatter(formato)
        _style(ax, titulo + " · media móvil de 28 días")
        ax.xaxis.set_major_formatter(FECHA)
    manejadores, etiquetas = ejes[0, 0].get_legend_handles_labels()
    fig.legend(manejadores, etiquetas, frameon=False, fontsize=10, loc="upper center", ncol=len(etiquetas))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def plot_correlogram(serie: pd.DataFrame, variables: dict, ruta: str, titulo: str = "",
                     rezago_maximo: int = autocorrelacion.REZAGO_MAXIMO, periodo: int | None = 7,
                     unidad: str = "días") -> None:
    # Una fila por variable y dos columnas: ACF y PACF desde el rezago 1 (el 0 siempre vale 1). Los múltiplos de
    # periodo en naranja (7 = ciclo semanal en la serie diaria; None en la semanal, que no lo tiene); la franja gris
    # es ±1,96/√n.
    # variables: {"columna de la serie": "título del panel"}
    fig, ejes = plt.subplots(len(variables), 2, figsize=(13, 3 * len(variables)), squeeze=False)
    for fila, (variable, nombre) in enumerate(variables.items()):
        tabla = autocorrelacion.correlogram(serie[variable], rezago_maximo).iloc[1:]
        colores = np.where(tabla["rezago"] % periodo == 0, NARANJA, AZUL) if periodo else AZUL
        for ax, columna, sufijo in ((ejes[fila, 0], "acf", "ACF"), (ejes[fila, 1], "pacf", "PACF")):
            ax.axhspan(-tabla["banda"].iloc[0], tabla["banda"].iloc[0], color="#e6e5e1", zorder=0)
            ax.bar(tabla["rezago"], tabla[columna], color=colores, width=0.6)
            ax.axhline(0, color=GRIS_SUAVE, linewidth=0.8)
            ax.set_xlim(0.3, tabla["rezago"].max() + 0.7)
            ax.set_ylim(min(-0.2, tabla[columna].min() - 0.05), max(0.5, tabla[columna].max() + 0.05))
            ax.xaxis.set_major_locator(MultipleLocator(periodo or 4))
            _style(ax, f"{nombre} · {sufijo}")
    for ax in ejes[-1]:
        ax.set_xlabel(f"Rezago ({unidad})", color=GRIS_TEXTO, fontsize=9)
    if titulo:
        fig.suptitle(titulo, x=0.01, ha="left", fontsize=13, color="#2b2b29")
    fig.tight_layout(rect=(0, 0, 1, 0.97 if titulo else 1))
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def plot_weekly_trend(semanales: dict, variables: dict, resultados: pd.DataFrame, ruta: str) -> None:
    # Una fila por variable y una columna por nivel: la serie semanal en gris y la recta de Sen en azul; en el título,
    # el resultado de Mann–Kendall con la corrección de Hamed–Rao (cambio por año y valor p).
    # semanales: {"nivel": serie semanal}; variables: {"columna": "título"};
    # resultados: tabla con columnas nivel, variable, prueba, p_valor, cambio_anual_pct
    fig, ejes = plt.subplots(len(variables), len(semanales), figsize=(5 * len(semanales), 3 * len(variables)),
                             squeeze=False, sharex=True)
    for columna, (nivel, semanal) in enumerate(semanales.items()):
        for fila, (variable, nombre) in enumerate(variables.items()):
            ax = ejes[fila, columna]
            ax.plot(semanal["fecha"], semanal[variable], color=GRIS_DATO, linewidth=1)
            ax.plot(semanal["fecha"], tendencia.sen_line(semanal[variable]), color=AZUL, linewidth=2)
            fila_resultado = resultados[(resultados["nivel"] == nivel) & (resultados["variable"] == variable) &
                                        (resultados["prueba"] == "hamed_rao")].iloc[0]
            cambio = f"{fila_resultado['cambio_anual_pct']:+.1%}".replace(".", ",")
            p = f"{fila_resultado['p_valor']:.3f}".replace(".", ",")
            ax.yaxis.set_major_formatter(MILLONES if "flete" in variable else MILES)
            ax.xaxis.set_major_formatter(FECHA)
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
            _style(ax, f"{nivel.title()} · {nombre}\n{cambio} por año · p = {p}")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def plot_years_overlay(serie: pd.DataFrame, ruta: str) -> None:
    # Un panel por variable: promedio por día de cada mes, una línea por año, para comparar el mismo mes entre años
    fig, ejes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, (variable, titulo) in zip(ejes, VARIABLES.items()):
        tabla = monthly_daily_average(serie, variable)
        for anio in tabla.columns:
            ax.plot(range(1, 13), tabla[anio], color=COLOR_ANIO.get(anio, GRIS_TEXTO), linewidth=2, marker="o",
                    markersize=5, label=str(anio))
            ultimo = tabla[anio].last_valid_index()
            ax.annotate(str(anio), (ultimo, tabla.loc[ultimo, anio]), xytext=(6, 0), textcoords="offset points",
                        fontsize=9, color=GRIS_TEXTO, va="center")
        ax.set_xticks(range(1, 13), MESES)
        ax.yaxis.set_major_formatter(MILLONES if variable == "flete_pagado" else MILES)
        _style(ax, titulo + (" (millones)" if variable == "flete_pagado" else "") + ", promedio del mes")
    manejadores, etiquetas = ejes[0].get_legend_handles_labels()
    fig.legend(manejadores, etiquetas, frameon=False, fontsize=10, loc="upper center", ncol=len(etiquetas))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def plot_calendar_profiles(serie: pd.DataFrame, ruta: str) -> None:
    # Pedidos por día de la semana (los festivos aparte), por mes y por día del mes (solo días hábiles)
    fig, ejes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1, 1.4, 1.6]})
    festivo = _festivos(serie["fecha"])
    grupos = [serie.loc[(serie["fecha"].dt.dayofweek == d) & ~festivo, "pedidos"] for d in range(7)]
    grupos.append(serie.loc[festivo, "pedidos"])
    _boxes(ejes[0], grupos, DIAS + ["Fest."])
    _style(ejes[0], "Pedidos por día de la semana")
    habiles = serie[_working_days(serie)]
    _boxes(ejes[1], [habiles.loc[habiles["fecha"].dt.month == m, "pedidos"] for m in range(1, 13)], MESES)
    _style(ejes[1], "Pedidos por mes (días hábiles)")
    por_dia = habiles.groupby(habiles["fecha"].dt.day)["pedidos"].mean()
    ejes[2].plot(por_dia.index, por_dia.values, color=AZUL, linewidth=2, marker="o", markersize=5)
    ejes[2].axhline(habiles["pedidos"].mean(), color=GRIS_SUAVE, linewidth=1, linestyle="--")
    ejes[2].set_xticks([1, 5, 10, 15, 20, 25, 31])
    _style(ejes[2], "Pedidos promedio por día del mes (días hábiles)")
    ejes[2].annotate("promedio", (31, habiles["pedidos"].mean()), xytext=(0, 4), textcoords="offset points",
                     fontsize=8, color=GRIS_TEXTO, ha="right")
    for ax in ejes:
        ax.yaxis.set_major_formatter(MILES)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def _boxes(ax, grupos: list, etiquetas: list) -> None:
    caja = ax.boxplot([g.dropna().values for g in grupos], widths=0.55, patch_artist=True, showfliers=True,
                      medianprops={"color": AZUL, "linewidth": 2},
                      flierprops={"marker": "o", "markersize": 3, "markerfacecolor": GRIS_DATO, "markeredgecolor": "none"})
    for elemento in caja["boxes"]:
        elemento.set(facecolor="#e8f0fb", edgecolor=GRIS_SUAVE)
    for parte in ("whiskers", "caps"):
        for linea in caja[parte]:
            linea.set_color(GRIS_SUAVE)
    ax.set_xticks(range(1, len(etiquetas) + 1), etiquetas)


def weekly_orders(serie_region: pd.DataFrame) -> pd.DataFrame:
    # Pedidos por semana de cada región: semanas de lunes a domingo, fechadas en el domingo. Las semanas incompletas
    # de los extremos se quitan (la serie va del lunes 8 de enero de 2024 al domingo 25 de octubre de 2026, así que
    # con ella no sobra ninguna). Columnas: region, fecha (domingo de la semana), pedidos
    agrupado = serie_region.set_index("fecha").groupby("region")["pedidos"].resample("W-SUN")
    semanal = pd.DataFrame({"pedidos": agrupado.sum(), "dias": agrupado.size()}).reset_index()
    return semanal[semanal["dias"] == 7].drop(columns="dias").reset_index(drop=True)


def plot_regions(serie_region: pd.DataFrame, ruta: str) -> None:
    # Un panel por región (de mayor a menor volumen): pedidos por semana. Cada panel con su propia escala.
    semanal = weekly_orders(serie_region)
    orden = serie_region.groupby("region")["pedidos"].sum().sort_values(ascending=False).index
    columnas = 2
    filas = int(np.ceil(len(orden) / columnas))
    fig, ejes = plt.subplots(filas, columnas, figsize=(14, 2.6 * filas), sharex=True, squeeze=False)
    for ax, region in zip(ejes.flat, orden):
        datos = semanal[semanal["region"] == region]
        ax.plot(datos["fecha"], datos["pedidos"], color=AZUL, linewidth=1.5)
        ax.yaxis.set_major_formatter(MILES)
        _style(ax, f"{region.replace('_', ' ').title()}: pedidos por semana")
        ax.xaxis.set_major_formatter(FECHA)
    for ax in list(ejes.flat)[len(orden):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def plot_zero_share(serie_region: pd.DataFrame, ruta: str) -> None:
    # Barras horizontales: parte de los días hábiles sin ningún despacho, por región
    porcentaje = zero_share(serie_region).sort_values()
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(porcentaje) + 1.2))
    etiquetas = [region.replace("_", " ").title() for region in porcentaje.index]
    ax.barh(etiquetas, porcentaje.values, color=AZUL, height=0.6)
    for posicion, valor in enumerate(porcentaje.values):
        ax.annotate(f"{valor:.1%}".replace(".", ","), (valor, posicion), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=9, color=GRIS_TEXTO)
    ax.xaxis.set_major_locator(MultipleLocator(0.05))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    _style(ax, "Días hábiles sin ningún despacho, por región")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e6e5e1", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def plot_stl(fechas: pd.Series, descomposiciones: dict, ruta: str, titulo: str = "") -> None:
    # Descomposición STL: una columna por variable y cuatro filas (observado, tendencia, estacional semanal, residuo),
    # cada fila con su propia escala. descomposiciones: {"título de la variable": tabla de
    # estacionalidad.stl_decomposition}; si el título dice "flete", el eje va en millones.
    filas = (("observado", "Observado"), ("tendencia", "Tendencia"), ("estacional", "Estacional semanal"),
             ("residuo", "Residuo"))
    fig, ejes = plt.subplots(len(filas), len(descomposiciones), figsize=(5.5 * len(descomposiciones), 9),
                             sharex=True, squeeze=False)
    for columna, (nombre, tabla) in enumerate(descomposiciones.items()):
        for fila, (componente, etiqueta) in enumerate(filas):
            ax = ejes[fila, columna]
            color, ancho = (AZUL, 2) if componente == "tendencia" else (GRIS_DATO, 0.6)
            ax.plot(fechas, tabla[componente], color=color, linewidth=ancho)
            if componente in ("estacional", "residuo"):
                ax.axhline(0, color=GRIS_SUAVE, linewidth=0.8)
            ax.yaxis.set_major_formatter(MILLONES if "flete" in nombre.lower() else MILES)
            ax.xaxis.set_major_formatter(FECHA)
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
            _style(ax, f"{nombre} · {etiqueta}" if fila == 0 else etiqueta)
    if titulo:
        fig.suptitle(titulo, x=0.01, ha="left", fontsize=13, color="#2b2b29")
    fig.tight_layout(rect=(0, 0, 1, 0.97 if titulo else 1))
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def plot_calendar_effects(perfiles: dict, pruebas: dict, ruta: str, titulo: str = "") -> None:
    # Efectos de calendario: una fila por variable y una columna por efecto (día de la semana, tramo del día del mes,
    # después de festivo). Barras = índice del grupo (1,00 = día hábil típico, línea punteada); en el título, el valor p
    # de Kruskal–Wallis y el tamaño del efecto ε². perfiles y pruebas: {"título de la variable": tabla de
    # estacionalidad.calendar_effects}
    efectos = {"dia_semana": "Día de la semana", "tramo": "Tramo del día del mes",
               "despues_de_festivo": "Después de festivo"}
    fig, ejes = plt.subplots(len(perfiles), len(efectos), figsize=(15, 3.2 * len(perfiles)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.2, 1.2, 0.6]})
    for fila, (nombre, perfil) in enumerate(perfiles.items()):
        for columna, (efecto, etiqueta) in enumerate(efectos.items()):
            ax = ejes[fila, columna]
            datos = perfil[perfil["efecto"] == efecto]
            prueba = pruebas[nombre].set_index("efecto").loc[efecto]
            grupos = [g.replace("Después de festivo", "Después\nde festivo").replace("Otro día hábil", "Otro día\nhábil")
                      for g in datos["grupo"]]
            ax.bar(grupos, datos["indice"], color=AZUL, width=0.6)
            ax.axhline(1, color=GRIS_SUAVE, linewidth=1, linestyle="--")
            for posicion, valor in enumerate(datos["indice"]):
                ax.annotate(f"{valor:.2f}".replace(".", ","), (posicion, valor), xytext=(0, 3),
                            textcoords="offset points", ha="center", fontsize=8, color=GRIS_TEXTO)
            ax.set_ylim(0, max(1.5, datos["indice"].max() + 0.15))
            p = "< 0,001" if prueba["p_valor"] < 0.001 else f"= {prueba['p_valor']:.3f}".replace(".", ",")
            e2 = f"{prueba['epsilon2']:.3f}".replace(".", ",")
            _style(ax, f"{nombre if columna == 0 else ''}{' · ' if columna == 0 else ''}{etiqueta}\np {p} · ε² = {e2}")
    if titulo:
        fig.suptitle(titulo, x=0.01, ha="left", fontsize=13, color="#2b2b29")
    fig.tight_layout(rect=(0, 0, 1, 0.97 if titulo else 1))
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
