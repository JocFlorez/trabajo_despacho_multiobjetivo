import numpy as np
import pandas as pd

from scripts import graficar_series


def test_oculta_el_flete_actualizado_si_falta_cotizar_mas_del_cinco_por_ciento():
    serie = pd.DataFrame({"pedidos": [100, 100, 0], "sin_flete_actualizado": [5, 6, 0],
                          "flete_actualizado": [1_000.0, 1_000.0, 0.0]})
    resultado = graficar_series.hide_incomplete_freight(serie)
    assert resultado["flete_actualizado"].iloc[0] == 1_000     # justo el 5 %: se deja
    assert np.isnan(resultado["flete_actualizado"].iloc[1])    # 6 %: se oculta
    assert resultado["flete_actualizado"].iloc[2] == 0         # día sin pedidos: se deja
