"""Métricas de inversión y de los agentes.

Con aportaciones periódicas, el valor final mezcla lo ganado con lo aportado, así que:
  * TIR (rentabilidad que tiene en cuenta cuándo entró cada euro) para el inversor;
  * rentabilidad ponderada en el tiempo (sin flujos) para volatilidad, Sharpe y caídas.
El Sharpe se calcula sin tipo libre de riesgo (el dataset no trae el tipo a corto),
lo que es una simplificación igual para todas las estrategias.
"""
from __future__ import annotations

import numpy as np

from .entorno import Registro


def tir_anual(flujos_mes: list[float], valor_final: float) -> float:
    """TIR anualizada. Aportaciones al inicio de cada mes, valor final al final del último."""
    flujos = np.asarray(flujos_mes, dtype=float)
    n = len(flujos)

    def vpn(r: float) -> float:
        meses = np.arange(n, 0, -1)                 # meses que cada aportación ha estado invertida
        return float((flujos * (1 + r) ** meses).sum() - valor_final)

    lo, hi = -0.05, 0.05
    for _ in range(200):
        mid = (lo + hi) / 2
        if vpn(mid) > 0:
            hi = mid
        else:
            lo = mid
    return (1 + (lo + hi) / 2) ** 12 - 1


def caidas(rent: np.ndarray) -> tuple[float, int]:
    """Caída máxima (en tanto por uno) y meses más largos para recuperar el máximo anterior."""
    indice = np.cumprod(1 + rent)
    maximo = np.maximum.accumulate(indice)
    dd = indice / maximo - 1
    peor, duracion, actual = float(dd.min()), 0, 0
    for x in dd:
        actual = actual + 1 if x < -1e-12 else 0
        duracion = max(duracion, actual)
    return peor, duracion


def resumen(reg: Registro) -> dict:
    rent = np.asarray(reg.rent_mensual)
    anios = len(rent) / 12
    vol = float(rent.std(ddof=1) * np.sqrt(12))
    crec = float(np.prod(1 + rent) ** (1 / anios) - 1)
    mdd, recup = caidas(rent)
    rot = np.asarray(reg.rotacion)
    interv = [x for lista in reg.intervenciones for x in lista]
    return {
        "tir_%": 100 * tir_anual(reg.flujos, reg.valor[-1]),
        "valor_final": reg.valor[-1],
        "aportado": reg.aportado[-1],
        "multiplicador": reg.valor[-1] / reg.aportado[-1],
        "rent_anual_%": 100 * crec,
        "volatilidad_%": 100 * vol,
        "sharpe": crec / vol if vol > 0 else float("nan"),
        "caida_max_%": 100 * mdd,
        "meses_recuperacion": recup,
        "peso_medio_renta_variable_%": 100 * float(np.mean(reg.peso_clase("renta_variable"))),
        "activos_usados_medio": float(np.mean([(np.asarray(w) > 0.02).sum() for w in reg.pesos])),
        "rotacion_anual_%": 100 * float(rot.sum() / anios),
        "comisiones": float(np.sum(reg.comisiones)),
        "intervenciones_riesgo": len(interv),
        "meses_corregidos": sum(1 for lista in reg.intervenciones if lista),
    }


def resumen_periodo(reg: Registro, desde: str, hasta: str) -> dict:
    """Comportamiento en un subperiodo (por ejemplo, una crisis)."""
    idx = [k for k, f in enumerate(reg.fechas) if desde <= f <= hasta]
    rent = np.asarray(reg.rent_mensual)[idx]
    mdd, _ = caidas(rent)
    return {"rent_periodo_%": 100 * float(np.prod(1 + rent) - 1), "caida_max_%": 100 * mdd,
            "peso_medio_renta_variable_%": 100 * float(np.mean(reg.peso_clase("renta_variable")[idx]))}


CRISIS = {
    "puntocom_2000_2003": ("2000-09", "2003-03"),         # solo con la fuente de respaldo (shiller)
    "financiera_2007_2009": ("2007-10", "2009-03"),
    "covid_2020": ("2020-02", "2020-04"),
    "inflacion_2022": ("2022-01", "2022-10"),
}
