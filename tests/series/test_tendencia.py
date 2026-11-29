import numpy as np
import pandas as pd
import pytest

from despacho_multiobjetivo.series import diarias, tendencia


def test_serie_mensual_solo_meses_completos():
    # Del 8 de enero al 25 de abril de 2025: completos solo febrero y marzo
    fechas = pd.date_range("2025-01-08", "2025-04-25")
    serie = pd.DataFrame({"fecha": fechas, "pedidos": 1, "unidades": 1.0, "kilos": 10.0, "peso_promedio": 10.0,
                          "flete_pagado": 5.0, "sin_flete_pagado": 0, "flete_actualizado": 6.0,
                          "sin_flete_actualizado": 0})
    mensual = diarias.monthly_series(serie)
    assert mensual["fecha"].tolist() == [pd.Timestamp("2025-02-01"), pd.Timestamp("2025-03-01")]
    assert mensual["kilos"].tolist() == [280, 310]


def test_las_tres_pruebas_ven_una_subida_del_10_por_ciento_anual():
    rng = np.random.default_rng(0)
    semanas = np.arange(150)
    semanal = 1000 * (1 + 0.10 * semanas / tendencia.SEMANAS_POR_ANIO) + rng.normal(0, 20, 150)
    meses = np.arange(36)
    ciclo = 300 * np.sin(2 * np.pi * meses / 12)
    mensual = 4000 * (1 + 0.10 * meses / 12) + ciclo + rng.normal(0, 50, 36)
    tabla = tendencia.trend_tests(semanal, mensual).set_index("prueba")
    assert (tabla["tendencia"] == "creciente").all()
    assert tabla.loc["hamed_rao", "pendiente_anual"] == pytest.approx(100, rel=0.15)   # 10 % de 1.000 por año
    assert tabla.loc["estacional", "pendiente_anual"] == pytest.approx(400, rel=0.25)  # 10 % de 4.000 por año


def test_sin_tendencia_no_rechaza():
    ruido = np.random.default_rng(3).normal(100, 10, 150)
    tabla = tendencia.trend_tests(ruido, np.random.default_rng(4).normal(400, 20, 36)).set_index("prueba")
    assert tabla.loc["hamed_rao", "tendencia"] == "sin tendencia"


def test_recta_de_sen_tiene_un_valor_por_semana():
    assert len(tendencia.sen_line(np.arange(10.0))) == 10
    assert tendencia.sen_line(np.arange(10.0)) == pytest.approx(np.arange(10.0))
