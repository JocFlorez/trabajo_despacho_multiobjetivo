"""Gráficas exploratorias de las series diarias (etapa 2.1)."""
import numpy as np
import pandas as pd
import pytest

from despacho_multiobjetivo.reportes import series as graficas


def _total():
    # 15 de enero a 15 de marzo de 2025 y 2026: 10 pedidos los días hábiles, 0 domingos y festivos
    fechas = pd.date_range("2025-01-15", "2025-03-15").append(pd.date_range("2026-01-15", "2026-03-15"))
    pedidos = np.where(fechas.dayofweek == 6, 0, 10)
    return pd.DataFrame({"fecha": fechas, "pedidos": pedidos, "unidades": pedidos * 2, "kilos": pedidos * 50.0,
                         "peso_promedio": np.where(pedidos > 0, 50.0, np.nan), "flete_pagado": pedidos * 1_000.0,
                         "flete_actualizado": pedidos * 1_100.0})


def _regiones():
    total = _total()
    norte = total.assign(region="NORTE")
    sur = total.assign(region="SUR", pedidos=np.where(total["fecha"].dt.dayofweek < 3, 0, total["pedidos"]))
    return pd.concat([norte, sur], ignore_index=True)


def test_promedio_diario_por_mes_y_anio_divide_por_los_dias_del_rango():
    tabla = graficas.monthly_daily_average(_total(), "pedidos")
    # Enero de 2025 trae solo del 15 al 31 (17 días, 2 domingos: 19 y 26): (15 × 10) / 17
    assert tabla.loc[1, 2025] == pytest.approx(150 / 17)
    assert list(tabla.columns) == [2025, 2026]
    assert np.isnan(tabla.loc[4, 2025])                        # abril no está en la serie


def test_porcentaje_de_dias_habiles_sin_despachos_por_region():
    porcentaje = graficas.zero_share(_regiones())
    assert porcentaje["NORTE"] == 0
    assert 0.4 < porcentaje["SUR"] < 0.6                       # lunes a miércoles en 0: la mitad de los hábiles


@pytest.mark.parametrize("funcion, datos", [
    ("plot_daily_overview", _total), ("plot_years_overlay", _total), ("plot_calendar_profiles", _total),
    ("plot_regions", _regiones), ("plot_zero_share", _regiones)])
def test_cada_grafica_se_guarda(tmp_path, funcion, datos):
    ruta = tmp_path / f"{funcion}.png"
    getattr(graficas, funcion)(datos(), str(ruta))
    assert ruta.exists() and ruta.stat().st_size > 0


def test_pedidos_por_semana_solo_semanas_completas_de_lunes_a_domingo():
    # _total arranca el miércoles 15 de enero de 2025: esa semana queda incompleta y no cuenta
    semanal = graficas.weekly_orders(_regiones())
    norte = semanal[semanal["region"] == "NORTE"]
    assert (norte["fecha"].dt.dayofweek == 6).all()                # fechadas en el domingo
    assert norte["fecha"].min() == pd.Timestamp("2025-01-26")      # primera semana completa: 20 al 26 de enero
    assert (norte["pedidos"] == 60).all()                          # 6 días hábiles × 10 (sin festivos en el medio)


def test_correlograma_se_guarda(tmp_path):
    ruta = tmp_path / "correlograma.png"
    graficas.plot_correlogram(_total(), {"pedidos": "Pedidos por día", "kilos": "Kilos por día"}, str(ruta), "Total")
    assert ruta.exists() and ruta.stat().st_size > 0


def test_correlograma_semanal_sin_periodo_se_guarda(tmp_path):
    ruta = tmp_path / "correlograma_semanal.png"
    semanal = _total().iloc[:56].assign(kilos=np.arange(56.0) % 5)
    graficas.plot_correlogram(semanal, {"kilos": "Kilos por semana"}, str(ruta), rezago_maximo=10, periodo=None,
                              unidad="semanas")
    assert ruta.exists() and ruta.stat().st_size > 0


def test_grafica_de_tendencia_semanal_se_guarda(tmp_path):
    ruta = tmp_path / "tendencia.png"
    semanal = pd.DataFrame({"fecha": pd.date_range("2025-01-05", periods=60, freq="W-SUN"),
                            "kilos": np.arange(60.0) * 10 + 500})
    resultados = pd.DataFrame({"nivel": ["total"], "variable": ["kilos"], "prueba": ["hamed_rao"],
                               "p_valor": [0.001], "cambio_anual_pct": [0.5]})
    graficas.plot_weekly_trend({"total": semanal}, {"kilos": "Kilos por semana"}, resultados, str(ruta))
    assert ruta.exists() and ruta.stat().st_size > 0


def test_descomposicion_stl_y_efectos_de_calendario_se_guardan(tmp_path):
    from despacho_multiobjetivo.series import estacionalidad
    total = _total()
    stl = estacionalidad.stl_decomposition(total["pedidos"].astype(float) + np.arange(len(total)) % 3)
    graficas.plot_stl(total["fecha"], {"Pedidos": stl}, str(tmp_path / "stl.png"), "Total")
    pruebas, perfil = estacionalidad.calendar_effects(total["fecha"], total["kilos"] + np.arange(len(total)) % 5)
    graficas.plot_calendar_effects({"Kilos": perfil}, {"Kilos": pruebas}, str(tmp_path / "calendario.png"), "Total")
    assert (tmp_path / "stl.png").stat().st_size > 0 and (tmp_path / "calendario.png").stat().st_size > 0


def test_grafica_de_clientes_y_traslados_se_guarda(tmp_path):
    ruta = tmp_path / "componentes.png"
    total = _total()
    graficas.plot_components({"Clientes": total, "Traslados": total.assign(pedidos=total["pedidos"] // 5)}, str(ruta))
    assert ruta.exists() and ruta.stat().st_size > 0
