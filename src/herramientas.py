"""Herramientas: indicadores calculados en código sobre lo que el agente puede ver.

El LLM nunca calcula de cabeza (Tema 6): pide una herramienta, nuestro código la
ejecuta sobre la historia observada y le devuelve el resultado como observación.
Cada herramienta = schema (lo que lee el LLM) + función (lo que ejecutamos), como
el registro de c6-LLM.jl.

Para que el LLM no reconozca el periodo histórico (contaminación por memoria), por
defecto los activos se llaman A, B, C... con una descripción genérica, no se
muestran fechas y la valoración y los tipos se dan como percentiles frente a la
propia historia. En el modo "real" (experimento 4) se muestran nombres y fechas.
"""
from __future__ import annotations

import json
import string
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .datos import UNIVERSO
from .entorno import Observacion


# ----------------------------------------------------------------------------
# Indicadores (funciones puras; también los usan las líneas base)
# ----------------------------------------------------------------------------
def rentabilidad(obs: Observacion, activo: str, meses: int) -> float:
    return float(np.prod(1 + obs.historia[activo].to_numpy()[-meses:]) - 1)


def volatilidad(obs: Observacion, activo: str, meses: int) -> float:
    return float(obs.historia[activo].to_numpy()[-meses:].std(ddof=1) * np.sqrt(12))


def caida_desde_maximo(obs: Observacion, activo: str) -> float:
    indice = np.cumprod(1 + obs.historia[activo].to_numpy())
    return float(indice[-1] / indice.max() - 1)


def tendencia(obs: Observacion, activo: str, meses: int = 10) -> float:
    """Distancia del índice a su media móvil de `meses` (positivo = por encima)."""
    indice = np.cumprod(1 + obs.historia[activo].to_numpy())
    return float(indice[-1] / indice[-meses:].mean() - 1)


# ----------------------------------------------------------------------------
# Nombres que ve el LLM
# ----------------------------------------------------------------------------
def letras(activos: list) -> dict:
    """{letra: activo} en el orden del universo: A, B, C..."""
    return dict(zip(string.ascii_uppercase, activos))


def descripcion(activo: str, real: bool) -> str:
    _, anonimo, nombre_real, ticker = UNIVERSO[activo]
    return f"{nombre_real} ({ticker})" if real else anonimo


def catalogo(activos: list, real: bool) -> str:
    """Texto con la lista de activos para el prompt."""
    return "\n".join(f"  {l}: {descripcion(a, real)}" for l, a in letras(activos).items())


# ----------------------------------------------------------------------------
# Registro de herramientas
# ----------------------------------------------------------------------------
@dataclass
class Herramienta:
    nombre: str
    descripcion: str
    usa_activo: bool                  # acepta 'activo' (si se omite, se devuelven todos)
    usa_meses: bool
    funcion: Callable                 # (obs, activo, meses) -> float  |  (obs, real) -> str

    def schema(self, activos: list) -> dict:
        props = {}
        if self.usa_activo:
            props["activo"] = {"type": "string", "enum": list(letras(activos)),
                               "description": "Letra del activo. Si se omite, se devuelven todos."}
        if self.usa_meses:
            props["meses"] = {"type": "integer", "description": "Ventana en meses (1 a 120). Por defecto 12."}
        return {"type": "function", "function": {"name": self.nombre, "description": self.descripcion,
                                                 "parameters": {"type": "object", "properties": props, "required": []}}}


def _fmt_pct(x):
    return f"{100 * x:+.1f} %"


def _valoracion(obs, real):
    h = obs.historia
    texto = (f"La renta variable del activo A (la de referencia) está en el percentil {h['cape_pct'].iloc[-1]:.0f} "
             f"de su valoración histórica (PER ajustado al ciclo, más de un siglo de datos)")
    return texto + (f", CAPE = {h['cape'].iloc[-1]:.1f}" if real else "") + ". Percentil alto = caro respecto a su historia."


def _tipos(obs, real):
    y = obs.historia["tipo_bono"].to_numpy()
    cambio = y[-1] - y[-13]
    texto = (f"El rendimiento de los bonos de gobierno está en el percentil {obs.historia['tipo_pct'].iloc[-1]:.0f} "
             f"de su historia y ha {'subido' if cambio > 0 else 'bajado'} {abs(cambio):.2f} puntos en 12 meses")
    return texto + (f" (rendimiento actual {y[-1]:.2f} %)" if real else "") + "."


HERRAMIENTAS: dict[str, Herramienta] = {h.nombre: h for h in [
    Herramienta("rentabilidad", "Rentabilidad acumulada de un activo (o de todos) en los últimos meses.",
                True, True, lambda o, a, m: _fmt_pct(rentabilidad(o, a, m))),
    Herramienta("volatilidad", "Volatilidad anualizada (cuánto oscila el precio) de un activo o de todos.",
                True, True, lambda o, a, m: f"{100 * volatilidad(o, a, max(3, m)):.1f} %"),
    Herramienta("caida_desde_maximo", "Cuánto ha caído un activo (o todos) desde su máximo.",
                True, False, lambda o, a, m: _fmt_pct(caida_desde_maximo(o, a))),
    Herramienta("tendencia", "Posición de un activo (o de todos) respecto a su media de 10 meses (positivo = alcista).",
                True, False, lambda o, a, m: _fmt_pct(tendencia(o, a))),
    Herramienta("valoracion", "Si la renta variable de referencia está cara o barata respecto a su historia.",
                False, False, _valoracion),
    Herramienta("tipos_interes", "Nivel y evolución del rendimiento de los bonos de gobierno.",
                False, False, _tipos),
]}


def schema_proponer(activos: list) -> dict:
    """Acción final del agente: el reparto propuesto (su "respuesta final" estructurada)."""
    pesos = {l: {"type": "number"} for l in letras(activos)}
    return {"type": "function", "function": {
        "name": "proponer_cartera",
        "description": "Acción final: propone el reparto de la cartera en porcentaje (debe sumar 100). Llámala UNA vez.",
        "parameters": {"type": "object", "required": ["pesos", "confianza", "justificacion"], "properties": {
            "pesos": {"type": "object", "properties": pesos, "description": "Porcentaje por letra de activo, p. ej. {\"A\": 50, \"D\": 50}"},
            "confianza": {"type": "number", "description": "Confianza en la propuesta, entre 0 y 1"},
            "justificacion": {"type": "string", "description": "Una o dos frases con el motivo"}}}}}


def ejecutar_herramienta(nombre: str, args_json, obs: Observacion, real: bool = False,
                         permitidas: list | None = None) -> str:
    """Valida y ejecuta. Los errores vuelven al LLM como texto para que se corrija."""
    if (permitidas is not None and nombre not in permitidas) or nombre not in HERRAMIENTAS:
        return f"Error: la herramienta '{nombre}' no está disponible. Disponibles: {', '.join(permitidas or HERRAMIENTAS)}"
    h = HERRAMIENTAS[nombre]
    try:
        args = json.loads(args_json) if isinstance(args_json, str) and args_json.strip() else (args_json or {})
        if not isinstance(args, dict):
            raise ValueError("los argumentos deben ser un objeto JSON")
        if not h.usa_activo:
            return h.funcion(obs, real)
        mapa = letras(obs.activos)
        meses = int(args.get("meses", 12)) if h.usa_meses else 0
        if h.usa_meses and not 1 <= meses <= 120:
            raise ValueError("'meses' debe estar entre 1 y 120")
        letra = args.get("activo")
        if letra in (None, "", "todos"):
            elegidas = list(mapa)
        elif str(letra).upper() in mapa:
            elegidas = [str(letra).upper()]
        else:
            raise ValueError(f"'activo' debe ser una de {', '.join(mapa)}")
        ventana = f" ({meses} meses)" if h.usa_meses else ""
        return f"{nombre}{ventana}: " + "; ".join(f"{l} {h.funcion(obs, mapa[l], meses)}" for l in elegidas)
    except Exception as e:  # noqa: BLE001 — el error se devuelve como observación
        return f"Error en {nombre}: {e}"