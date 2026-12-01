"""Estacionalidad y residuo de las series (etapa 2.4): descomposición STL, efectos de calendario con Kruskal–Wallis y
el residuo sobre el que se mide la autocorrelación que responde la pregunta de la profesora.

Decisiones de Johan (2026-12-01): STL semanal robusto y aditivo (en las unidades de la serie); efectos de calendario
día de la semana, tramo del día del mes y primer día hábil después de festivo; residuo semanal = serie semanal menos
la recta de Sen de la etapa 2.3.

STL (Cleveland et al., 1990) separa la serie diaria en tendencia + estacional (perfil de lunes a domingo, que puede
cambiar despacio) + residuo, con regresiones locales (loess). La versión robusta les quita peso a los días atípicos,
como los festivos en 0, para que no deformen la tendencia ni el perfil semanal.

Kruskal–Wallis compara varios grupos con los rangos de los datos (no supone normalidad: los kilos de traslados vienen a
saltos). H0: todos los grupos tienen la misma distribución. Se usan solo días hábiles (lunes a sábado sin festivos).
"""
import numpy as np
import pandas as pd
from scipy.stats import kruskal
from statsmodels.tsa.seasonal import STL

from despacho_multiobjetivo.reglas_negocio.calendario import FESTIVOS
from despacho_multiobjetivo.series import tendencia

PERIODO_SEMANAL = 7
# Ventana de la tendencia en días (impar). Con la ventana por defecto de statsmodels (15 días) la tendencia sigue los
# vaivenes de una semana a otra y se lleva la memoria; con 91 días (un trimestre) la tendencia solo recoge el nivel
# lento y el ciclo anual, y la memoria de menos de un trimestre queda en el residuo (decisión de Johan, 2026-12-01;
# la de 15 días se reporta como sensibilidad).
VENTANA_TENDENCIA = 91
VENTANA_TENDENCIA_STATSMODELS = 15
DIAS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb"]
TRAMOS = {"1–5": (1, 5), "6–10": (6, 10), "11–15": (11, 15), "16–20": (16, 20), "21–25": (21, 25), "26–fin": (26, 31)}


def stl_decomposition(x, ventana_tendencia: int | None = VENTANA_TENDENCIA) -> pd.DataFrame:
    # Descomposición aditiva de una serie diaria completa (sin vacíos). Columnas: observado, tendencia, estacional,
    # residuo (observado = tendencia + estacional + residuo) y peso (peso robusto de cada día: cerca de 0 = atípico)
    resultado = STL(np.asarray(x, dtype=float), period=PERIODO_SEMANAL, trend=ventana_tendencia, robust=True).fit()
    return pd.DataFrame({"observado": resultado.observed, "tendencia": resultado.trend,
                         "estacional": resultado.seasonal, "residuo": resultado.resid, "peso": resultado.weights})


def weekly_residual(semanal) -> np.ndarray:
    # Residuo de la serie semanal: cada semana menos la recta de Sen (la semana ya suma el ciclo de lunes a domingo,
    # así que solo falta quitar la tendencia)
    x = np.asarray(semanal, dtype=float)
    return x - tendencia.sen_line(x)


def calendar(fechas: pd.Series) -> pd.DataFrame:
    # Variables de calendario de cada día. Columnas: habil (lunes a sábado sin festivo), dia_semana (Lun..Sáb, vacío si
    # no es hábil), tramo (del día del mes: 1–5, ..., 26–fin) y despues_de_festivo (día hábil cuyo hueco desde el día
    # hábil anterior incluye al menos un festivo; un lunes normal, después de solo el domingo, no cuenta)
    fechas = pd.to_datetime(pd.Series(fechas)).reset_index(drop=True)
    festivo = fechas.dt.date.map(lambda dia: dia in FESTIVOS).astype(bool)
    habil = (fechas.dt.dayofweek < 6) & ~festivo
    dia = fechas.dt.day
    tramo = pd.Series(pd.NA, index=fechas.index, dtype="object")
    for nombre, (desde, hasta) in TRAMOS.items():
        tramo[(dia >= desde) & (dia <= hasta)] = nombre
    # Festivo desde el último día hábil: se acumula y se reinicia en cada día hábil
    despues = np.zeros(len(fechas), dtype=bool)
    hubo_festivo = False
    for i in range(len(fechas)):
        if habil[i]:
            despues[i], hubo_festivo = hubo_festivo, False
        elif festivo[i]:
            hubo_festivo = True
    return pd.DataFrame({"fecha": fechas, "habil": habil,
                         "dia_semana": np.where(habil, [DIAS[d] if d < 6 else None for d in fechas.dt.dayofweek], None),
                         "tramo": tramo, "despues_de_festivo": despues})


def _kruskal(grupos: dict) -> dict:
    # Kruskal–Wallis sobre {"grupo": valores}. epsilon2 = H / (n − 1): tamaño del efecto entre 0 y 1 (parte de la
    # variación de los rangos que explican los grupos; ~0,01 pequeño, ~0,08 mediano, ~0,26 grande)
    valores = [np.asarray(v, dtype=float) for v in grupos.values()]
    n = sum(len(v) for v in valores)
    h, p = kruskal(*valores)
    return {"grupos": len(valores), "n": n, "h": float(h), "p_valor": float(p), "epsilon2": float(h / (n - 1))}


def calendar_effects(fechas: pd.Series, x) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Prueba los tres efectos de calendario sobre los días hábiles de una variable diaria.
    #   dia_semana: valores tal cual, por día de la semana.
    #   tramo y despues_de_festivo: valor ajustado por día de la semana (valor / promedio de ese día de la semana),
    #     para que un sábado (medio día) o un martes de puente se comparen con su propio día y no con el promedio.
    # Devuelve (pruebas, perfil):
    #   pruebas: una fila por efecto; columnas efecto, grupos, n, h, p_valor, epsilon2
    #   perfil: una fila por efecto y grupo; columnas efecto, grupo, n, indice (promedio del grupo sobre el promedio
    #     de todos los días hábiles: 1,00 = un día típico; en tramo y festivo es el promedio del valor ajustado)
    dias = calendar(fechas)
    valores = pd.Series(np.asarray(x, dtype=float))
    habiles = dias[dias["habil"]].assign(valor=valores[dias["habil"]])
    promedio_dia = habiles.groupby("dia_semana")["valor"].transform("mean")
    habiles["ajustado"] = habiles["valor"] / promedio_dia.replace(0, np.nan)
    habiles["despues_de_festivo"] = np.where(habiles["despues_de_festivo"], "Después de festivo", "Otro día hábil")
    efectos = {"dia_semana": ("valor", DIAS), "tramo": ("ajustado", list(TRAMOS)),
               "despues_de_festivo": ("ajustado", ["Después de festivo", "Otro día hábil"])}
    pruebas, perfil = [], []
    for efecto, (columna, orden) in efectos.items():
        datos = habiles.dropna(subset=[columna])
        grupos = {g: datos.loc[datos[efecto] == g, columna] for g in orden}
        pruebas.append({"efecto": efecto, **_kruskal(grupos)})
        base = datos[columna].mean()
        for grupo, v in grupos.items():
            perfil.append({"efecto": efecto, "grupo": grupo, "n": len(v), "indice": v.mean() / base if base else np.nan})
    return pd.DataFrame(pruebas), pd.DataFrame(perfil)
