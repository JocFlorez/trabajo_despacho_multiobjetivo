import numpy as np
import pandas as pd
import pytest

from despacho_multiobjetivo.series import estacionalidad

PERFIL = np.array([30.0, 10, 5, 0, -5, -10, -30])   # efecto de lunes a domingo (suma 0)


def _semanas(n_semanas: int = 60, semilla: int = 0) -> np.ndarray:
    # Nivel 100 + perfil semanal fijo + ruido normal (desviación 3), arrancando un lunes
    rng = np.random.default_rng(semilla)
    return 100 + np.tile(PERFIL, n_semanas) + rng.normal(0, 3, 7 * n_semanas)


def test_stl_reconstruye_la_serie_y_recupera_el_perfil_semanal():
    x = _semanas()
    tabla = estacionalidad.stl_decomposition(x)
    assert np.allclose(tabla["tendencia"] + tabla["estacional"] + tabla["residuo"], x)
    perfil = tabla["estacional"].to_numpy().reshape(-1, 7).mean(axis=0)
    assert perfil == pytest.approx(PERFIL, abs=1.5)
    assert tabla["tendencia"].mean() == pytest.approx(100, abs=1)


def test_residuo_semanal_de_una_recta_es_cero():
    assert estacionalidad.weekly_residual(np.arange(20.0) * 3 + 7) == pytest.approx(np.zeros(20))


def test_calendario_marca_el_dia_despues_de_festivo_y_los_tramos():
    # El lunes 6 de enero de 2025 es festivo (Reyes): el martes 7 es el primer día hábil después de festivo; el lunes
    # 13, después de solo un domingo, no cuenta
    dias = estacionalidad.calendar(pd.date_range("2025-01-01", "2025-01-31")).set_index("fecha")
    assert not dias.loc["2025-01-06", "habil"]
    assert dias.loc["2025-01-07", "despues_de_festivo"]
    assert not dias.loc["2025-01-13", "despues_de_festivo"]
    assert dias.loc["2025-01-11", "dia_semana"] == "Sáb"
    assert pd.isna(dias.loc["2025-01-05", "dia_semana"])       # domingo: no es hábil
    assert dias.loc["2025-01-31", "tramo"] == "26–fin"
    assert dias.loc["2025-01-05", "tramo"] == "1–5"


def test_kruskal_wallis_encuentra_el_cierre_de_mes_y_no_inventa_el_de_festivo():
    # Dos años: 100 por día hábil con ruido, el doble del 26 a fin de mes y medio día los sábados
    fechas = pd.Series(pd.date_range("2024-01-01", "2025-12-31"))
    rng = np.random.default_rng(1)
    x = 100 * np.where(fechas.dt.day >= 26, 2.0, 1.0) * np.where(fechas.dt.dayofweek == 5, 0.5, 1.0)
    x = x + rng.normal(0, 10, len(fechas))
    pruebas, perfil = estacionalidad.calendar_effects(fechas, x)
    pruebas, perfil = pruebas.set_index("efecto"), perfil.set_index(["efecto", "grupo"])
    assert pruebas.loc["tramo", "p_valor"] < 0.001
    assert perfil.loc[("tramo", "26–fin"), "indice"] > 1.5
    assert pruebas.loc["dia_semana", "p_valor"] < 0.001
    assert perfil.loc[("dia_semana", "Sáb"), "indice"] < perfil.loc[("dia_semana", "Mar"), "indice"]
    assert pruebas.loc["despues_de_festivo", "p_valor"] > 0.05
