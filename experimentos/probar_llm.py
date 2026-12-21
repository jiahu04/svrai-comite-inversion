"""Comprueba la conexión con el LLM y muestra una decisión completa del agente, paso a paso.

Uso:  python -m experimentos.probar_llm [--fuente etfs|shiller] [--modelo simulado]
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agente_llm import AgenteLLM  # noqa: E402
from src.datos import activos, cargar_mercado  # noqa: E402
from src.entorno import Observacion  # noqa: E402
from src.llm import crear_cliente  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fuente", choices=["etfs", "shiller"], default="etfs")
ap.add_argument("--modelo", default=None)
a = ap.parse_args()

m = cargar_mercado(a.fuente)
i = len(m) - 1
cliente = crear_cliente(a.modelo)
cliente.repeticion = 999                     # no mezclar esta prueba con la caché de los experimentos
agente = AgenteLLM(cliente)
obs = Observacion(0, 1, m.fecha[i], m.iloc[:i], activos(m))
p = agente.proponer(obs)
t = agente.traza
print(f"Modelo: {cliente.modelo}")
print(f"Herramientas usadas: {p.herramientas}")
print(f"Propuesta: { {k: round(100 * v, 1) for k, v in (p.pesos or {}).items()} }  confianza {p.confianza}")
print(f"Justificación: {p.justificacion}")
print(f"Llamadas al LLM: {t.llamadas_llm} · tokens: {t.tokens} · errores de formato: {t.errores_formato} · "
      f"{t.segundos:.1f} s")
print("OK ✓" if p.pesos else "El modelo no llegó a una propuesta válida: prueba otro modelo o revisa el .env")
