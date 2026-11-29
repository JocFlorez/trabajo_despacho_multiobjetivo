"""Autocorrelación de las series diarias crudas (etapa 2.2, diagnóstico): lee data/processed/series_diarias_<sede>_*.csv
(de scripts/construir_series.py) y guarda en data/processed/graficas_series/ (con datos reales: no se publican):

  7_correlograma_total.png       ACF y PACF hasta el rezago 35 de pedidos, kilos y flete actualizado
  7_correlograma_clientes.png    lo mismo, solo despachos a clientes
  7_correlograma_traslados.png   lo mismo, traslados (con otros y traslados al gasto)
  7_ljung_box.csv                prueba de Ljung–Box con h = 7, 14 (principal) y 28
                                 columnas: nivel, variable, rezago, q, p_valor

El flete actualizado entra tal cual (los pocos pedidos sin cotizar quedan sin flete ese día): la ACF necesita la serie
completa, sin días ocultos. Sobre la serie cruda Ljung–Box rechaza por el ciclo semanal; la prueba que responde la
pregunta de autocorrelación es la del residuo, en una etapa posterior.
Uso: .venv/Scripts/python.exe scripts/autocorrelacion_series.py
"""
import pandas as pd

from despacho_multiobjetivo.config import PROCESSED
from despacho_multiobjetivo.reportes import series as graficas
from despacho_multiobjetivo.series import autocorrelacion

SEDE = "0111"
CARPETA = PROCESSED / "graficas_series"
NIVELES = ("total", "clientes", "traslados")
VARIABLES = {"pedidos": "Pedidos por día", "kilos": "Kilos por día", "flete_actualizado": "Flete actualizado por día"}

if __name__ == "__main__":
    CARPETA.mkdir(exist_ok=True)
    pruebas = []
    for nivel in NIVELES:
        serie = pd.read_csv(PROCESSED / f"series_diarias_{SEDE}_{nivel}.csv", parse_dates=["fecha"])
        graficas.plot_correlogram(serie, VARIABLES, str(CARPETA / f"7_correlograma_{nivel}.png"),
                                  f"Autocorrelación de la serie cruda · {nivel}")
        for variable in VARIABLES:
            pruebas.append(autocorrelacion.ljung_box(serie[variable]).assign(nivel=nivel, variable=variable))
    tabla = pd.concat(pruebas, ignore_index=True)[["nivel", "variable", "rezago", "q", "p_valor"]]
    tabla.to_csv(CARPETA / "7_ljung_box.csv", index=False)
    print(f"Correlogramas y Ljung–Box en {CARPETA}")
    print(tabla.pivot_table(index=["nivel", "variable"], columns="rezago", values="q", sort=False).round(1).to_string())
