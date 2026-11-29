import numpy as np
import pytest

from despacho_multiobjetivo.series.autocorrelacion import correlogram, ljung_box


def simulate_ar1(phi: float, n: int, semilla: int = 0) -> np.ndarray:
    # x_t = phi * x_(t-1) + e_t, con e_t normal estándar independiente
    rng = np.random.default_rng(semilla)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal()
    return x


def test_acf_del_ejemplo_a_mano():
    # x = 1, 2, 3, 4, 5 → desvíos −2, −1, 0, 1, 2; r(1) = 4/10, r(2) = −1/10
    tabla = correlogram([1, 2, 3, 4, 5], rezago_maximo=2)
    assert tabla["acf"].tolist() == pytest.approx([1.0, 0.4, -0.1])
    assert tabla["banda"].iloc[0] == pytest.approx(1.96 / np.sqrt(5))


def test_firma_ar1_la_pacf_se_corta_despues_del_rezago_1():
    tabla = correlogram(simulate_ar1(0.7, 5000), rezago_maximo=5)
    assert tabla["acf"].iloc[2] == pytest.approx(0.49, abs=0.05)    # r(2) ≈ 0,7²
    assert tabla["pacf"].iloc[1] == pytest.approx(0.7, abs=0.05)
    assert abs(tabla["pacf"].iloc[2]) < 0.05


def test_ljung_box_distingue_ruido_de_ar1():
    ruido = np.random.default_rng(1).normal(size=1000)
    assert (ljung_box(ruido)["p_valor"] > 0.05).all()
    assert (ljung_box(simulate_ar1(0.3, 1000))["p_valor"] < 0.05).all()
