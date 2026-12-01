"""Estacionalidad y autocorrelación del residuo (etapa 2.4): lee data/processed/series_diarias_<sede>_*.csv (de
scripts/construir_series.py) y guarda en data/processed/graficas_series/ (con datos reales: no se publican):

  Estacionalidad (serie diaria, STL semanal robusto y aditivo):
    10_descomposicion_<nivel>.png         observado, tendencia, estacional semanal y residuo de cada variable
    10_efectos_calendario_<nivel>.png     índice por día de la semana, tramo del día del mes y después de festivo
    10_kruskal_wallis.csv                 columnas: nivel, variable, efecto, grupos, n, h, p_valor, epsilon2
    10_perfil_calendario.csv              columnas: nivel, variable, efecto, grupo, n, indice (1,00 = día hábil típico)
  Autocorrelación del residuo (la respuesta a la pregunta de la profesora):
    11_correlograma_residuo_<nivel>.png           ACF y PACF del residuo STL diario (rezagos 1..35 días)
    11_ljung_box_residuo.csv                      columnas: nivel, variable, ventana_tendencia, rezago, q, p_valor
                                                  (ventana 91 = principal; 15 = la de statsmodels, sensibilidad)
    11_correlograma_residuo_semanal_<nivel>.png   ACF y PACF de la serie semanal menos la recta de Sen (1..26 semanas)
    11_ljung_box_residuo_semanal.csv              columnas: nivel, variable, rezago, q, p_valor

nivel: total, clientes y traslados. Ver series/estacionalidad.py.
Uso: .venv/Scripts/python.exe scripts/estacionalidad_series.py
"""
import pandas as pd

from despacho_multiobjetivo.config import PROCESSED
from despacho_multiobjetivo.reportes import series as graficas
from despacho_multiobjetivo.series import autocorrelacion, diarias, estacionalidad

SEDE = "0111"
CARPETA = PROCESSED / "graficas_series"
NIVELES = ("total", "clientes", "traslados")
NOMBRES = {"pedidos": "Pedidos", "kilos": "Kilos", "flete_actualizado": "Flete actualizado"}
VENTANAS = (estacionalidad.VENTANA_TENDENCIA, estacionalidad.VENTANA_TENDENCIA_STATSMODELS)


def _table(filas: list, columnas: list) -> pd.DataFrame:
    tabla = pd.concat(filas, ignore_index=True)
    return tabla[columnas]


if __name__ == "__main__":
    CARPETA.mkdir(exist_ok=True)
    pruebas, perfiles, lb_diario, lb_semanal = [], [], [], []
    for nivel in NIVELES:
        serie = pd.read_csv(PROCESSED / f"series_diarias_{SEDE}_{nivel}.csv", parse_dates=["fecha"])
        semanal = diarias.weekly_series(serie)
        descomposiciones, perfiles_nivel, pruebas_nivel = {}, {}, {}
        residuos = pd.DataFrame({"fecha": serie["fecha"]})
        residuos_semanales = pd.DataFrame({"fecha": semanal["fecha"]})
        for variable, nombre in NOMBRES.items():
            # Descomposición y Ljung–Box del residuo diario con las dos ventanas de tendencia
            for ventana in VENTANAS:
                stl = estacionalidad.stl_decomposition(serie[variable], ventana)
                lb_diario.append(autocorrelacion.ljung_box(stl["residuo"])
                                 .assign(nivel=nivel, variable=variable, ventana_tendencia=ventana))
                if ventana == estacionalidad.VENTANA_TENDENCIA:
                    descomposiciones[nombre] = stl
                    residuos[variable] = stl["residuo"]
            # Efectos de calendario
            prueba, perfil = estacionalidad.calendar_effects(serie["fecha"], serie[variable])
            pruebas_nivel[nombre], perfiles_nivel[nombre] = prueba, perfil
            pruebas.append(prueba.assign(nivel=nivel, variable=variable))
            perfiles.append(perfil.assign(nivel=nivel, variable=variable))
            # Residuo semanal: semana menos la recta de Sen
            residuos_semanales[variable] = estacionalidad.weekly_residual(semanal[variable])
            lb_semanal.append(autocorrelacion.ljung_box(residuos_semanales[variable],
                                                        autocorrelacion.REZAGOS_LJUNG_BOX_SEMANAL)
                              .assign(nivel=nivel, variable=variable))
        ventana = estacionalidad.VENTANA_TENDENCIA
        graficas.plot_stl(serie["fecha"], descomposiciones, str(CARPETA / f"10_descomposicion_{nivel}.png"),
                          f"Descomposición STL robusta · {nivel} (tendencia de {ventana} días)")
        graficas.plot_calendar_effects(perfiles_nivel, pruebas_nivel,
                                       str(CARPETA / f"10_efectos_calendario_{nivel}.png"),
                                       f"Efectos de calendario (días hábiles) · {nivel}")
        graficas.plot_correlogram(residuos, {v: f"Residuo de {n.lower()}" for v, n in NOMBRES.items()},
                                  str(CARPETA / f"11_correlograma_residuo_{nivel}.png"),
                                  f"Autocorrelación del residuo STL diario · {nivel} ({len(residuos)} días)")
        graficas.plot_correlogram(residuos_semanales, {v: f"Residuo de {n.lower()} por semana" for v, n in NOMBRES.items()},
                                  str(CARPETA / f"11_correlograma_residuo_semanal_{nivel}.png"),
                                  f"Autocorrelación de la serie semanal sin tendencia · {nivel} ({len(semanal)} semanas)",
                                  autocorrelacion.REZAGO_MAXIMO_SEMANAL, None, "semanas")

    kruskal = _table(pruebas, ["nivel", "variable", "efecto", "grupos", "n", "h", "p_valor", "epsilon2"])
    kruskal.to_csv(CARPETA / "10_kruskal_wallis.csv", index=False)
    _table(perfiles, ["nivel", "variable", "efecto", "grupo", "n", "indice"]).to_csv(
        CARPETA / "10_perfil_calendario.csv", index=False)
    diario = _table(lb_diario, ["nivel", "variable", "ventana_tendencia", "rezago", "q", "p_valor"])
    diario.to_csv(CARPETA / "11_ljung_box_residuo.csv", index=False)
    semanal_lb = _table(lb_semanal, ["nivel", "variable", "rezago", "q", "p_valor"])
    semanal_lb.to_csv(CARPETA / "11_ljung_box_residuo_semanal.csv", index=False)

    print("Kruskal–Wallis (valor p y ε²):")
    print(kruskal.pivot_table(index=["nivel", "variable"], columns="efecto", values=["p_valor", "epsilon2"], sort=False)
          .round(4).to_string())
    print("\nLjung–Box del residuo diario (valor p):")
    print(diario.pivot_table(index=["nivel", "variable"], columns=["ventana_tendencia", "rezago"], values="p_valor",
                             sort=False).map("{:.4f}".format).to_string())
    print("\nLjung–Box del residuo semanal (valor p):")
    print(semanal_lb.pivot_table(index=["nivel", "variable"], columns="rezago", values="p_valor", sort=False)
          .map("{:.4f}".format).to_string())
    print(f"\nEstacionalidad y residuo en {CARPETA}")
