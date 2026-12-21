"""Líneas base: agentes reactivos sin LLM (Temas 1 y 2).

Cada una es una regla condición-acción sobre la percepción del mes: no tiene
memoria ni modelo del mundo ni planifica. Sirven de referencia: si el agente LLM
no las supera, su razonamiento no aporta valor.
"""
from __future__ import annotations

import numpy as np

from . import herramientas as H
from .entorno import Observacion


class Aleatoria:
    """El mínimo a superar: reparte al azar en cada decisión."""
    nombre = "Aleatoria"

    def __init__(self, semilla: int = 0):
        self.semilla = semilla

    def reiniciar(self):
        self.rng = np.random.default_rng(self.semilla)

    def decidir(self, obs: Observacion) -> dict:
        return dict(zip(obs.activos, self.rng.dirichlet(np.ones(len(obs.activos)))))


class Fija:
    """Reparto constante; el entorno lo reajusta al salir de la banda de tolerancia."""

    def __init__(self, pesos: dict, nombre: str):
        self.pesos, self.nombre = pesos, nombre

    def decidir(self, obs: Observacion) -> dict:
        return self.pesos


class Equiponderada:
    """Diversificación ingenua (1/N): el mismo peso en todos los activos."""
    nombre = "Equiponderada (1/N)"

    def decidir(self, obs: Observacion) -> dict:
        return {a: 1 / len(obs.activos) for a in obs.activos}


class CompraEnCaidas:
    """60/40 que sube la renta variable si cae >10 % desde máximos (75 %) o >20 % (90 %)."""
    nombre = "Compra en caídas"

    def decidir(self, obs: Observacion) -> dict:
        dd = H.caida_desde_maximo(obs, "acc_eeuu")
        rv = 0.9 if dd <= -0.20 else 0.75 if dd <= -0.10 else 0.6
        return {"acc_eeuu": rv, "bonos": 1 - rv}


class Momentum:
    """Sigue la tendencia: reparte a partes iguales entre los 3 activos que más han subido en 12 meses."""
    nombre = "Momentum (3 mejores)"

    def decidir(self, obs: Observacion) -> dict:
        rent = {a: H.rentabilidad(obs, a, 12) for a in obs.activos}
        mejores = sorted(rent, key=rent.get, reverse=True)[:3]
        return {a: 1 / len(mejores) for a in mejores}


def lineas_base(semilla: int = 0) -> list:
    return [
        Aleatoria(semilla),
        Fija({"acc_eeuu": 1.0}, "100 % acciones EE. UU."),
        Fija({"acc_eeuu": 0.6, "bonos": 0.4}, "60/40 rebalanceada"),
        Equiponderada(),
        CompraEnCaidas(),
        Momentum(),
    ]