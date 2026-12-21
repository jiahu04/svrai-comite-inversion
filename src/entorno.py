"""Entorno de simulación: un backtester mensual con aportaciones periódicas.

Ciclo de cada mes t (percepción → decisión → acción, Tema 1):
  1. Llega la aportación mensual (dinero nuevo).
  2. Si toca decidir, el agente PERCIBE una observación con datos hasta el mes t-1
     (nunca el futuro) y PROPONE un reparto objetivo {activo: peso}.
  3. La capa de riesgo (si existe) revisa la propuesta y puede corregirla.
  4. El entorno invierte el dinero nuevo y, solo si la cartera se ha alejado del objetivo
     más que la banda de tolerancia, vende y compra para volver a él (cobrando comisión).
  5. Se aplica la rentabilidad del mes t a cada activo.

En términos PEAS:
  P: TIR, caída máxima, Sharpe...      E: mercado parcialmente observable, estocástico y secuencial
  A: pesos de la cartera               S: precios e indicadores pasados
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .datos import UNIVERSO, activos


@dataclass
class Config:
    inicio: str = "2006-01"          # primer mes simulado
    fin: str = "2026-11"             # último mes simulado (incluido)
    capital_inicial: float = 10_000.0
    aportacion: float = 500.0
    comision: float = 0.001          # 0,1 % por euro comprado o vendido
    ter_anual: float = 0.0           # los precios ajustados de los ETFs ya descuentan su comisión
    frecuencia: int = 1              # el agente decide cada `frecuencia` meses
    banda: float = 0.05              # solo se vende si algún activo se aleja más de 5 puntos del objetivo


@dataclass
class Observacion:
    """Lo que percibe el agente: SOLO el pasado (hasta el mes anterior)."""
    t: int                           # índice del mes dentro de la simulación
    n_meses: int
    fecha: str                       # fecha del mes que se decide (solo se muestra en el modo "real")
    historia: pd.DataFrame           # filas del mercado anteriores al mes t
    activos: list                    # activos disponibles


@dataclass
class Registro:
    activos: list
    fechas: list = field(default_factory=list)
    valor: list = field(default_factory=list)          # valor al final de cada mes
    aportado: list = field(default_factory=list)       # aportación acumulada
    rent_mensual: list = field(default_factory=list)   # rentabilidad del mes sin el efecto de las aportaciones
    pesos: list = field(default_factory=list)          # pesos reales tras operar (vector)
    rotacion: list = field(default_factory=list)       # ventas / valor de la cartera
    comisiones: list = field(default_factory=list)
    intervenciones: list = field(default_factory=list) # reglas de la capa de riesgo activadas ese mes
    flujos: list = field(default_factory=list)         # dinero aportado al inicio de cada mes

    def peso_clase(self, clase: str) -> np.ndarray:
        idx = [k for k, a in enumerate(self.activos) if UNIVERSO[a][0] == clase]
        return np.asarray(self.pesos)[:, idx].sum(axis=1)


def a_vector(propuesta, nombres: list) -> np.ndarray | None:
    """{activo: peso} → vector en el orden de `nombres`. None si no es interpretable."""
    if propuesta is None:
        return None
    try:
        if isinstance(propuesta, dict):
            v = np.array([float(propuesta.get(a, 0.0)) for a in nombres])
        else:
            v = np.asarray(propuesta, dtype=float)
    except (TypeError, ValueError):
        return None
    return v if v.shape == (len(nombres),) and np.all(np.isfinite(v)) else None


def normalizar(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0, None)
    return v / v.sum() if v.sum() > 0 else np.full(len(v), 1 / len(v))


def con_aportacion_sin_ventas(h: np.ndarray, cash: float, w: np.ndarray) -> np.ndarray:
    """Invierte el dinero nuevo en los activos que están por debajo del objetivo, sin vender nada."""
    objetivo = w * (h.sum() + cash)
    deficit = np.clip(objetivo - h, 0, None)
    if deficit.sum() <= 1e-12:
        return h + w * cash
    usado = min(cash, deficit.sum())
    return h + deficit / deficit.sum() * usado + w * (cash - usado)


def ventas_necesarias(h: np.ndarray, cash: float, w: np.ndarray) -> float:
    base = con_aportacion_sin_ventas(h, cash, w)
    return float(np.clip(base - w * base.sum(), 0, None).sum())


def desviacion(h: np.ndarray, w: np.ndarray) -> float:
    """Máxima distancia, en puntos de peso, entre la cartera real y el objetivo."""
    return float(np.abs(h / h.sum() - w).max())


def ejecutar_orden(h: np.ndarray, cash: float, w: np.ndarray, banda: float, comision: float):
    """Paso 4. Devuelve (cartera nueva, ventas, comisión pagada).

    1. El dinero nuevo se invierte en lo que está por debajo del objetivo (sin vender).
    2. Si aun así algún activo se aleja del objetivo más que `banda`, se rebalancea del todo.
       Si no, se deja como está: vender por una diferencia pequeña solo cuesta comisiones.
    """
    base = con_aportacion_sin_ventas(h, cash, w)
    if desviacion(base, w) <= banda:
        nueva, ventas = base, 0.0
    else:
        nueva, ventas = w * base.sum(), ventas_necesarias(h, cash, w)
    pagado = comision * np.abs(nueva - h).sum()
    return nueva * (1 - pagado / nueva.sum()), ventas, pagado


class Backtester:
    def __init__(self, mercado: pd.DataFrame, config: Config | None = None):
        self.cfg = config or Config()
        self.mercado = mercado.reset_index(drop=True)
        self.activos = activos(self.mercado)
        idx = self.mercado.index[(self.mercado.fecha >= self.cfg.inicio) & (self.mercado.fecha <= self.cfg.fin)]
        if len(idx) == 0:
            raise ValueError("No hay datos en el periodo pedido")
        self.i0, self.i1 = int(idx[0]), int(idx[-1])
        if self.i0 < 12:
            raise ValueError("Hacen falta al menos 12 meses de historia antes del inicio")

    def ejecutar(self, agente, capa_riesgo=None) -> Registro:
        cfg, m, nombres = self.cfg, self.mercado, self.activos
        n_act = len(nombres)
        h = np.zeros(n_act)                 # euros invertidos en cada activo
        reg = Registro(activos=list(nombres))
        aportado, vigente = 0.0, None     # vigente: objetivo que se persigue
        n = self.i1 - self.i0 + 1
        ter = (1 + cfg.ter_anual) ** (1 / 12) - 1
        if hasattr(agente, "reiniciar"):
            agente.reiniciar()
        if capa_riesgo is not None:
            capa_riesgo = copy.copy(capa_riesgo)   # copia propia: la capa recuerda el objetivo y las simulaciones corren en paralelo

        for t, i in enumerate(range(self.i0, self.i1 + 1)):
            cash = cfg.capital_inicial + cfg.aportacion if t == 0 else cfg.aportacion
            aportado += cash
            total = h.sum() + cash

            # 2. Percepción y decisión (solo cada `frecuencia` meses; si no, se mantiene el objetivo vigente)
            if vigente is None or t % cfg.frecuencia == 0:
                propuesta = agente.decidir(Observacion(t, n, m.fecha[i], m.iloc[:i], list(nombres)))
            else:
                propuesta = dict(zip(nombres, vigente))
            # 3. Capa de riesgo (arquitectura híbrida)
            if capa_riesgo is not None:
                w, intervenciones = capa_riesgo.revisar(propuesta, h, cash, vigente, nombres)
                vigente = capa_riesgo.objetivo      # si R4 recortó, el mes siguiente se sigue avanzando hacia él
            else:
                v = a_vector(propuesta, nombres)
                w = normalizar(v) if v is not None else (vigente if vigente is not None else np.full(n_act, 1 / n_act))
                intervenciones = []
                vigente = w

            # 4. Ejecución: dinero nuevo primero; solo se vende si la cartera sale de la banda
            h, ventas, comision = ejecutar_orden(h, cash, w, cfg.banda, cfg.comision)
            valor_ini = h.sum()

            # 5. Rentabilidad del mes
            r = m.loc[i, nombres].to_numpy(dtype=float)
            h = h * (1 + r) * (1 - ter)
            reg.fechas.append(m.fecha[i])
            reg.valor.append(h.sum())
            reg.aportado.append(aportado)
            reg.rent_mensual.append(h.sum() / valor_ini - 1)
            reg.pesos.append(h / h.sum())
            reg.rotacion.append(ventas / total)
            reg.comisiones.append(comision)
            reg.intervenciones.append(intervenciones)
            reg.flujos.append(cash)
        return reg