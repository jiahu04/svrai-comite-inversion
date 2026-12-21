"""Pruebas de humo: todo el sistema funciona con 6 activos sintéticos y el LLM simulado.

Ejecutar:  python -m tests.test_humo
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.agente_llm import AgenteLLM
from src.capa_riesgo import LIMITES, CapaRiesgo, aplicar_limites
from src.comite import Comite, verificar
from src.datos import UNIVERSO
from src.entorno import Backtester, Config, ventas_necesarias
from src.estrategias import lineas_base
from src.llm import LLMSimulado
from src.metricas import resumen, tir_anual


def mercado_sintetico(meses: int = 120, semilla: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    m = pd.DataFrame({"fecha": pd.period_range("2010-01", periods=meses, freq="M").astype(str)})
    for k, a in enumerate(UNIVERSO):
        m[a] = rng.normal(0.006 - 0.0008 * k, 0.04 - 0.005 * k, meses)
    m["cape"] = rng.uniform(15, 35, meses)
    m["tipo_bono"] = rng.uniform(1, 5, meses)
    m["cape_pct"] = rng.uniform(0, 100, meses)
    m["tipo_pct"] = rng.uniform(0, 100, meses)
    return m


def comprobar():
    m = mercado_sintetico()
    activos = list(UNIVERSO)
    bt = Backtester(m, Config(inicio="2011-01", fin="2019-12", frecuencia=3))

    # Líneas base: pesos válidos y valor final positivo
    for ag in lineas_base():
        reg = bt.ejecutar(ag)
        assert np.allclose(np.asarray(reg.pesos).sum(axis=1), 1)
        assert reg.valor[-1] > 0

    # Capa de riesgo: corrige pesos imposibles y respeta los límites por tipo de activo
    capa = CapaRiesgo()
    h, cash = np.full(6, 1000.0), 500.0
    w, inter = capa.revisar({"acc_eeuu": 1.3, "oro": 0.5}, h, cash, None, activos)
    assert {"R2_pesos_no_validos", "R3_limite_tipo_activo"} <= set(inter), inter
    assert abs(w.sum() - 1) < 1e-9 and (w >= -1e-12).all()
    w2, inter2 = capa.revisar(None, h, cash, w, activos)
    assert "R1_propuesta_invalida" in inter2
    limitado = aplicar_limites(np.array([0.95, 0, 0, 0, 0.05, 0]), activos, LIMITES)
    assert limitado[:3].sum() <= 0.9 + 1e-9
    # Rotación: tras la capa, las ventas no superan el límite
    capa10 = CapaRiesgo(max_rotacion=0.1)
    w3, _ = capa10.revisar({"oro": 0.15, "liquidez": 0.3, "bonos": 0.55}, h, cash, None, activos)
    assert ventas_necesarias(h, cash, w3) / (h.sum() + cash) <= 0.1 + 1e-6

    # Agente LLM (simulado) y comité, con y sin capa
    cli = LLMSimulado()
    for ag in (AgenteLLM(cli), Comite(cli, "votacion"), Comite(cli, "confianza"), Comite(cli, "contract_net")):
        reg = bt.ejecutar(ag, capa)
        r = resumen(reg)
        assert np.isfinite(r["tir_%"]), ag
        assert ag.traza.decisiones > 0
    com = Comite(cli, "confianza")
    bt.ejecutar(com, capa)
    assert com.stats.violaciones == 0 and com.stats.conformes > 0
    assert verificar(com.stats.mensajes) == (com.stats.conformes, com.stats.incompletas, 0)

    # TIR: 100 al mes durante 12 meses al 0 % → valor final 1200 da TIR 0
    assert abs(tir_anual([100] * 12, 1200)) < 1e-6
    print("Pruebas de humo superadas ✓")


if __name__ == "__main__":
    comprobar()