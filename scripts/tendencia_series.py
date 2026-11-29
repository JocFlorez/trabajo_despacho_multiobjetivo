"""Tendencia de las series (etapa 2.3): lee data/processed/series_diarias_<sede>_*.csv (de scripts/construir_series.py)
y guarda en data/processed/graficas_series/ (con datos reales: no se publican):

  9_tendencia_semanal.png   serie semanal y recta de Sen por nivel (columnas) y variable (filas), con el resultado
                            de Mann–Kendall corregido por Hamed–Rao en el título
  9_tendencia.csv           una fila por nivel, variable y prueba; columnas: nivel, variable, prueba (hamed_rao =
                            principal, original = sin corregir, estacional = verificación mensual de Hirsch), serie,
                            n, tendencia, p_valor, z, tau, pendiente_anual, promedio, cambio_anual_pct

Ver series/tendencia.py. Semanal: semanas completas de lunes a domingo; mensual: solo meses completos.
Uso: .venv/Scripts/python.exe scripts/tendencia_series.py
"""
import pandas as pd

from despacho_multiobjetivo.config import PROCESSED
from despacho_multiobjetivo.reportes import series as graficas
from despacho_multiobjetivo.series import diarias, tendencia

SEDE = "0111"
CARPETA = PROCESSED / "graficas_series"
NIVELES = ("total", "clientes", "traslados")
VARIABLES = {"pedidos": "Pedidos por semana", "kilos": "Kilos por semana",
             "flete_actualizado": "Flete actualizado por semana (millones)"}

if __name__ == "__main__":
    CARPETA.mkdir(exist_ok=True)
    semanales, filas = {}, []
    for nivel in NIVELES:
        diaria = pd.read_csv(PROCESSED / f"series_diarias_{SEDE}_{nivel}.csv", parse_dates=["fecha"])
        semanales[nivel] = diarias.weekly_series(diaria)
        mensual = diarias.monthly_series(diaria)
        for variable in VARIABLES:
            filas.append(tendencia.trend_tests(semanales[nivel][variable], mensual[variable])
                         .assign(nivel=nivel, variable=variable))
    resultados = pd.concat(filas, ignore_index=True)
    resultados = resultados[["nivel", "variable"] + [c for c in resultados.columns if c not in ("nivel", "variable")]]
    resultados.to_csv(CARPETA / "9_tendencia.csv", index=False)
    graficas.plot_weekly_trend(semanales, VARIABLES, resultados, str(CARPETA / "9_tendencia_semanal.png"))
    resumen = resultados.pivot_table(index=["nivel", "variable"], columns="prueba", values=["cambio_anual_pct", "p_valor"],
                                     sort=False)
    print(resumen.round(3).to_string())
    print(f"\nTendencia en {CARPETA}")
