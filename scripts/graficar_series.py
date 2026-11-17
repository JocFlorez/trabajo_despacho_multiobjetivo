"""Gráficas exploratorias de las series diarias (etapa 2.1): lee data/processed/series_diarias_<sede>_*.csv (de
scripts/construir_series.py) y guarda las imágenes en data/processed/graficas_series/ (con datos reales: no se publican).

  1_panorama_diario.png         pedidos, kilos, flete y kilos por pedido en el tiempo (media móvil de 28 días)
  2_anios_superpuestos.png      promedio por día de cada mes, una línea por año
  3_perfiles_calendario.png     pedidos por día de la semana, por mes y por día del mes
  4_regiones.png                pedidos por semana de cada región
  5_dias_sin_despachos.png      días hábiles sin ningún despacho, por región
  6_clientes_y_traslados.png    pedidos, kilos, flete y kilos por pedido de clientes y de traslados
El flete actualizado se oculta los días en que falta cotizar más del 5 % de los pedidos (no sería comparable).
Uso: .venv/Scripts/python.exe scripts/graficar_series.py
"""
import numpy as np
import pandas as pd

from despacho_multiobjetivo.config import PROCESSED
from despacho_multiobjetivo.reportes import series as graficas

SEDE = "0111"
CARPETA = PROCESSED / "graficas_series"
FALTANTE_MAXIMO = 0.05   # parte de los pedidos del día sin cotizar a partir de la cual se oculta el flete actualizado


def hide_incomplete_freight(serie: pd.DataFrame) -> pd.DataFrame:
    # Flete actualizado vacío los días en que falta cotizar más de FALTANTE_MAXIMO de los pedidos
    serie = serie.copy()
    faltante = serie["sin_flete_actualizado"] / serie["pedidos"].replace(0, np.nan)
    serie.loc[faltante > FALTANTE_MAXIMO, "flete_actualizado"] = np.nan
    return serie


if __name__ == "__main__":
    CARPETA.mkdir(exist_ok=True)
    total = hide_incomplete_freight(pd.read_csv(PROCESSED / f"series_diarias_{SEDE}_total.csv", parse_dates=["fecha"]))
    region = pd.read_csv(PROCESSED / f"series_diarias_{SEDE}_region.csv", parse_dates=["fecha"])
    graficas.plot_daily_overview(total, str(CARPETA / "1_panorama_diario.png"))
    graficas.plot_years_overlay(total, str(CARPETA / "2_anios_superpuestos.png"))
    graficas.plot_calendar_profiles(total, str(CARPETA / "3_perfiles_calendario.png"))
    graficas.plot_regions(region, str(CARPETA / "4_regiones.png"))
    graficas.plot_zero_share(region, str(CARPETA / "5_dias_sin_despachos.png"))
    componentes = {nombre.title(): pd.read_csv(PROCESSED / f"series_diarias_{SEDE}_{nombre}.csv", parse_dates=["fecha"])
                   for nombre in ("clientes", "traslados")}
    graficas.plot_components(componentes, str(CARPETA / "6_clientes_y_traslados.png"))
    print(f"Gráficas en {CARPETA}")
    print("Días hábiles sin despachos por región:")
    print(graficas.zero_share(region).map("{:.1%}".format).to_string())
