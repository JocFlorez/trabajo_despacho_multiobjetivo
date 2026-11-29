"""Autocorrelación de las series diarias con statsmodels (etapa 2.2: diagnóstico sobre la serie cruda; más
adelante se aplica igual sobre el residuo, sin tendencia ni calendario).

  ACF  r(k): correlación de cada día con el de k días antes (statsmodels acf; el denominador usa los n datos).
  PACF:      correlación directa con el día k atrás, descontando los días intermedios (statsmodels pacf,
             método por defecto: Yule–Walker ajustado).
  Banda:     ±1,96/√n; sin autocorrelación, r(k) cae dentro el 95 % de las veces.
  Ljung–Box: prueba conjunta de los rezagos 1..h; H0 = no hay autocorrelación hasta h.
"""
import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, pacf

REZAGO_MAXIMO = 35                # cinco semanas: cubre del 28 al 31, donde quedaría repartido un efecto de mes
                                  # (decisión de Johan, 2026-11-28)
REZAGOS_LJUNG_BOX = (7, 14, 28)   # 14 = 2 × periodo semanal (Hyndman y Athanasopoulos) es el principal;
                                  # 7 y 28 son sensibilidad (decisión de Johan, 2026-11-28)
# Serie semanal (suma de lunes a domingo, diarias.weekly_series): sin ciclo semanal; unas 146 semanas
REZAGO_MAXIMO_SEMANAL = 26               # medio año (regla práctica: no pasar de n/4)
REZAGOS_LJUNG_BOX_SEMANAL = (4, 10, 13)  # 10 = regla de Hyndman sin estacionalidad, el principal (Johan,
                                         # 2026-11-28); 4 (un mes) y 13 (un trimestre) son sensibilidad


def correlogram(x, rezago_maximo: int = REZAGO_MAXIMO) -> pd.DataFrame:
    # x: valores de la serie en orden de tiempo (un día por posición, sin huecos)
    # Columnas: rezago (0..rezago_maximo), acf, pacf, banda (mitad del ancho de la banda del 95 %)
    valores = np.asarray(x, dtype=float)
    return pd.DataFrame({
        "rezago": np.arange(rezago_maximo + 1),
        "acf": acf(valores, nlags=rezago_maximo, fft=False),
        "pacf": pacf(valores, nlags=rezago_maximo),
        "banda": 1.96 / np.sqrt(len(valores)),
    })


def ljung_box(x, rezagos=REZAGOS_LJUNG_BOX) -> pd.DataFrame:
    # Columnas: rezago (h), q (estadístico de Ljung–Box con los rezagos 1..h), p_valor
    tabla = acorr_ljungbox(np.asarray(x, dtype=float), lags=list(rezagos))
    return pd.DataFrame({"rezago": list(rezagos), "q": tabla["lb_stat"].to_numpy(),
                         "p_valor": tabla["lb_pvalue"].to_numpy()})
