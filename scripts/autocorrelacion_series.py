"""Autocorrelación de las series crudas (etapa 2.2, diagnóstico): lee data/processed/series_diarias_<sede>_*.csv
(de scripts/construir_series.py) y guarda en data/processed/graficas_series/ (con datos reales: no se publican):

  Serie diaria (rezagos 1..35 días; los múltiplos de 7 en naranja):
    7_correlograma_<nivel>.png            ACF y PACF de pedidos, kilos y flete actualizado
    7_ljung_box.csv                       Ljung–Box con h = 7, 14 (principal) y 28
  Serie semanal (suma de lunes a domingo, solo semanas completas; rezagos 1..26 semanas):
    8_correlograma_semanal_<nivel>.png    ACF y PACF de pedidos, kilos y flete actualizado
    8_ljung_box_semanal.csv               Ljung–Box con h = 4, 10 (principal) y 13
  nivel: total, clientes y traslados. Columnas de los CSV: nivel, variable, rezago, q, p_valor

El flete actualizado entra tal cual (los pocos pedidos sin cotizar quedan sin flete ese día): la ACF necesita la serie
completa, sin días ocultos. Sobre la serie cruda la autocorrelación mezcla tendencia, calendario y memoria real; la
prueba que responde la pregunta de autocorrelación es la del residuo, en una etapa posterior.
Uso: .venv/Scripts/python.exe scripts/autocorrelacion_series.py
"""
import pandas as pd

from despacho_multiobjetivo.config import PROCESSED
from despacho_multiobjetivo.reportes import series as graficas
from despacho_multiobjetivo.series import autocorrelacion, diarias

SEDE = "0111"
CARPETA = PROCESSED / "graficas_series"
NIVELES = ("total", "clientes", "traslados")
VARIABLES = ("pedidos", "kilos", "flete_actualizado")
NOMBRES = {"pedidos": "Pedidos", "kilos": "Kilos", "flete_actualizado": "Flete actualizado"}
ESCALAS = {  # serie: (prefijo, unidad, rezago máximo, periodo resaltado, rezagos de Ljung–Box)
    "diaria": ("7", "días", autocorrelacion.REZAGO_MAXIMO, 7, autocorrelacion.REZAGOS_LJUNG_BOX),
    "semanal": ("8", "semanas", autocorrelacion.REZAGO_MAXIMO_SEMANAL, None, autocorrelacion.REZAGOS_LJUNG_BOX_SEMANAL),
}

if __name__ == "__main__":
    CARPETA.mkdir(exist_ok=True)
    for escala, (prefijo, unidad, rezago_maximo, periodo, rezagos) in ESCALAS.items():
        pruebas = []
        for nivel in NIVELES:
            serie = pd.read_csv(PROCESSED / f"series_diarias_{SEDE}_{nivel}.csv", parse_dates=["fecha"])
            if escala == "semanal":
                serie = diarias.weekly_series(serie)
            por = "día" if escala == "diaria" else "semana"
            nombre = f"{prefijo}_correlograma_{nivel}.png" if escala == "diaria" else f"{prefijo}_correlograma_semanal_{nivel}.png"
            graficas.plot_correlogram(serie, {v: f"{NOMBRES[v]} por {por}" for v in VARIABLES}, str(CARPETA / nombre),
                                      f"Autocorrelación de la serie {escala} cruda · {nivel} ({len(serie)} {unidad})",
                                      rezago_maximo, periodo, unidad)
            for variable in VARIABLES:
                pruebas.append(autocorrelacion.ljung_box(serie[variable], rezagos).assign(nivel=nivel, variable=variable))
        tabla = pd.concat(pruebas, ignore_index=True)[["nivel", "variable", "rezago", "q", "p_valor"]]
        sufijo = "" if escala == "diaria" else "_semanal"
        tabla.to_csv(CARPETA / f"{prefijo}_ljung_box{sufijo}.csv", index=False)
        print(f"\nLjung–Box, serie {escala} (valor p):")
        print(tabla.pivot_table(index=["nivel", "variable"], columns="rezago", values="p_valor", sort=False)
              .map("{:.4f}".format).to_string())
    print(f"\nCorrelogramas y tablas en {CARPETA}")
