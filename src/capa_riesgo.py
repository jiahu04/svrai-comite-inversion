"""Capa de riesgo reactiva con prioridad (arquitectura híbrida, Tema 2).

Igual que la capa reactiva del robot de rescate (clase2.jl) subsume a la
deliberativa, esta capa revisa la propuesta del agente (LLM o comité) ANTES de
ejecutarla y la corrige si incumple alguna regla. No intenta acertar con el
mercado: garantiza restricciones duras aunque el LLM se equivoque o alucine.

Reglas, en orden:
  R1 validez:  la propuesta debe ser interpretable (números finitos); si no, se mantiene la cartera anterior.
  R2 pesos:    sin pesos negativos (ni cortos ni apalancamiento) y sumando el 100 %.
  R3 límites:  cada tipo de activo dentro de su rango (p. ej. renta variable entre el 30 % y el 90 %).
  R4 rotación: como mucho `max_rotacion` de la cartera cambia de activo en un mes
               (el dinero nuevo de la aportación no cuenta como rotación). Si el cambio pedido
               es mayor, se hace por tramos: cada mes se avanza otro tramo hacia el objetivo.
"""
from __future__ import annotations

import numpy as np

from .datos import UNIVERSO
from .entorno import a_vector, con_aportacion_sin_ventas

LIMITES = {"renta_variable": (0.30, 0.90), "renta_fija": (0.0, 0.70), "oro": (0.0, 0.15), "liquidez": (0.0, 0.30)}


def aplicar_limites(w: np.ndarray, nombres: list, limites: dict) -> np.ndarray:
    """Lleva cada clase a su rango moviendo el exceso/defecto hacia las demás clases, proporcionalmente."""
    clase = np.array([UNIVERSO[a][0] for a in nombres])
    presentes = [c for c in limites if c in clase]
    w = w.copy()
    for _ in range(20):
        cambio = False
        for c in presentes:
            lo, hi = limites[c]
            mask = clase == c
            s = w[mask].sum()
            objetivo = min(hi, max(lo, s))
            # si no hay otras clases con hueco, el límite es inalcanzable con este universo
            if abs(objetivo - s) < 1e-9:
                continue
            otros = ~mask
            if otros.sum() == 0:
                continue
            w[mask] = w[mask] / s * objetivo if s > 0 else objetivo / mask.sum()
            resto = 1 - objetivo
            so = w[otros].sum()
            w[otros] = w[otros] / so * resto if so > 0 else resto / otros.sum()
            cambio = True
        if not cambio:
            break
    return w


class CapaRiesgo:
    def __init__(self, limites: dict | None = None, max_rotacion: float | None = 0.2, nombre: str | None = None):
        self.limites = LIMITES if limites is None else limites
        self.max_rot = max_rotacion
        self.nombre = nombre or ("capa de riesgo, rotación " + ("sin límite" if max_rotacion is None
                                                                  else f"≤ {100 * max_rotacion:.0f} %"))

    def revisar(self, propuesta, h: np.ndarray, cash: float, anterior, nombres: list):
        n = len(nombres)
        total = h.sum() + cash
        intervenciones = []

        w = a_vector(propuesta, nombres)
        if w is None:
            intervenciones.append("R1_propuesta_invalida")
            w = anterior.copy() if anterior is not None else np.full(n, 1 / n)

        if (w < -1e-9).any() or abs(w.sum() - 1) > 0.01:
            intervenciones.append("R2_pesos_no_validos")
        w = np.clip(w, 0, None)
        w = w / w.sum() if w.sum() > 0 else np.full(n, 1 / n)

        limitado = aplicar_limites(w, nombres, self.limites)
        if np.abs(limitado - w).sum() > 1e-6:
            intervenciones.append("R3_limite_tipo_activo")
            w = limitado

        self.objetivo = w.copy()   # objetivo válido antes de limitar la rotación (se persigue mes a mes)
        if self.max_rot is not None and total > 0:
            base = con_aportacion_sin_ventas(h, cash, w)
            w0 = base / base.sum()                         # adonde se llega sin vender nada
            ventas = np.clip(w0 - w, 0, None).sum()
            if ventas > self.max_rot + 1e-9:
                intervenciones.append("R4_rotacion_maxima")
                w = w0 + (w - w0) * (self.max_rot / ventas)
        return w, intervenciones