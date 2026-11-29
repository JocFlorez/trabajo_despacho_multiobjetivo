"""Tendencia de las series (etapa 2.3) con pymannkendall (Hussain y Mahmud, 2019).

  Principal (opción A): serie semanal (diarias.weekly_series), Mann–Kendall con la varianza de S corregida por la
    autocorrelación (Hamed y Rao, 1998) y pendiente de Sen. Al sumar la semana desaparece el ciclo de lunes a domingo;
    la corrección cubre la memoria de una semana a otra que mostró la etapa 2.2.
  Comparación: Mann–Kendall original sobre la misma serie semanal, sin corregir (para ver cuánto cambia).
  Verificación (opción B): serie mensual de meses completos (diarias.monthly_series), Mann–Kendall estacional de
    Hirsch, Slack y Smith (1982): compara cada mes solo con el mismo mes de otros años, así el ciclo anual no se
    confunde con tendencia. Con unos 32 meses tiene poca potencia.

La pendiente se reporta por año (pendiente_anual, en las unidades de la serie por periodo) y como porcentaje del
promedio del periodo (cambio_anual_pct): "la semana típica sube X % por año".
"""
import numpy as np
import pandas as pd
import pymannkendall as mk

SEMANAS_POR_ANIO = 365.25 / 7
MESES_POR_ANIO = 12
TENDENCIA = {"increasing": "creciente", "decreasing": "decreciente", "no trend": "sin tendencia"}


def _row(prueba: str, serie: str, x: np.ndarray, resultado, pendiente_anual: float) -> dict:
    promedio = float(np.nanmean(x))
    return {"prueba": prueba, "serie": serie, "n": int(np.sum(~np.isnan(x))), "tendencia": TENDENCIA[resultado.trend],
            "p_valor": float(resultado.p), "z": float(resultado.z), "tau": float(resultado.Tau),
            "pendiente_anual": pendiente_anual, "promedio": promedio,
            "cambio_anual_pct": pendiente_anual / promedio if promedio else np.nan}


def trend_tests(semanal: pd.Series, mensual: pd.Series) -> pd.DataFrame:
    # semanal: valores de una variable por semana completa; mensual: la misma variable por mes completo (en orden)
    # Una fila por prueba. Columnas: prueba, serie, n, tendencia, p_valor, z, tau, pendiente_anual, promedio,
    # cambio_anual_pct. La pendiente de Hamed–Rao y la original es por semana (se pasa a año); la estacional ya sale
    # por año (pendiente entre el mismo mes de años seguidos).
    x_semanal = np.asarray(semanal, dtype=float)
    x_mensual = np.asarray(mensual, dtype=float)
    hamed_rao = mk.hamed_rao_modification_test(x_semanal)
    original = mk.original_test(x_semanal)
    estacional = mk.seasonal_test(x_mensual, period=MESES_POR_ANIO)
    return pd.DataFrame([
        _row("hamed_rao", "semanal", x_semanal, hamed_rao, hamed_rao.slope * SEMANAS_POR_ANIO),
        _row("original", "semanal", x_semanal, original, original.slope * SEMANAS_POR_ANIO),
        _row("estacional", "mensual", x_mensual, estacional, estacional.slope),
    ])


def sen_line(semanal: pd.Series) -> np.ndarray:
    # Recta de Sen de la serie semanal en cada semana (para dibujarla sobre los datos)
    resultado = mk.sens_slope(np.asarray(semanal, dtype=float))
    return resultado.intercept + resultado.slope * np.arange(len(semanal))
