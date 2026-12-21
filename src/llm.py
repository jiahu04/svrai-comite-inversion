"""Cliente LLM intercambiable, con caché y un modelo simulado para pruebas.

Usa el formato estándar /chat/completions con tool calling (formato OpenAI), que
aceptan OpenAI, Google Gemini, Anthropic (endpoint compatible), Ollama, vLLM o
el servidor de la asignatura. Se configura con variables de entorno o un .env:

    LLM_BASE_URL   p. ej. https://api.openai.com/v1  ·  http://localhost:11434/v1
    LLM_API_KEY    clave (vacía para servidores locales)
    LLM_MODEL      p. ej. gpt-4o-mini · gemini-2.0-flash · qwen2.5:7b

Caché: cada respuesta se guarda en SQLite indexada por (modelo, mensajes,
herramientas, temperatura, repetición). Repetir un experimento no vuelve a
llamar al modelo y los resultados son reproducibles: la caché se incluye en el
repositorio, así que basta `--modelo <nombre>` para regenerar las tablas sin clave.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cargar_env(ruta: str = os.path.join(RAIZ, ".env")) -> None:
    if not os.path.exists(ruta):
        return
    for linea in open(ruta, encoding="utf-8"):
        linea = linea.strip()
        if not linea or linea.startswith("#") or "=" not in linea:
            continue
        k, v = linea.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class ClienteLLM:
    """Cliente HTTP mínimo (sin SDKs) para que el bucle del agente quede a la vista."""

    # Limitador compartido por todos los hilos: como mucho LLM_MAX_RPS peticiones por segundo
    _cerrojo = threading.Lock()
    _ultima = 0.0

    def __init__(self, modelo: str | None = None, base_url: str | None = None, api_key: str | None = None,
                 temperatura: float = 0.3, cache: str | None = os.path.join(RAIZ, "resultados", "cache_llm.sqlite"),
                 reintentos: int = 6, timeout: float = 180):
        cargar_env()
        self.modelo = modelo or os.environ.get("LLM_MODEL", "")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("LLM_API_KEY", "")
        self.temperatura, self.reintentos, self.timeout = temperatura, reintentos, timeout
        self.repeticion = 0                       # forma parte de la clave de caché
        rps = float(os.environ.get("LLM_MAX_RPS", "0") or 0)
        self.intervalo = 1 / rps if rps > 0 else 0.0
        self.db = None
        if cache:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            self.db = sqlite3.connect(cache, timeout=60)
            self.db.execute("CREATE TABLE IF NOT EXISTS cache (clave TEXT PRIMARY KEY, respuesta TEXT)")
        if not self.modelo:
            raise ValueError("Configura LLM_MODEL y LLM_BASE_URL (ver .env.example) o usa --modelo simulado")

    def _clave(self, mensajes, herramientas) -> str:
        bruto = json.dumps([self.modelo, mensajes, herramientas, self.temperatura, self.repeticion],
                           sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(bruto.encode()).hexdigest()

    def chat(self, mensajes: list[dict], herramientas: list[dict] | None = None) -> dict:
        """Devuelve {'mensaje': {...}, 'tokens': int, 'cache': bool}."""
        clave = self._clave(mensajes, herramientas)
        if self.db is not None:
            fila = self.db.execute("SELECT respuesta FROM cache WHERE clave = ?", (clave,)).fetchone()
            if fila:
                r = json.loads(fila[0])
                r["cache"] = True
                return r
        cuerpo = {"model": self.modelo, "messages": mensajes, "temperature": self.temperatura}
        if herramientas:
            cuerpo["tools"] = herramientas
        datos = self._post(cuerpo)
        msg = datos["choices"][0]["message"]
        r = {"mensaje": {k: msg.get(k) for k in ("role", "content", "tool_calls")},
             "tokens": int((datos.get("usage") or {}).get("total_tokens") or 0), "cache": False}
        if self.db is not None:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (clave, json.dumps(r, ensure_ascii=False)))
            self.db.commit()
        return r

    def _post(self, cuerpo: dict) -> dict:
        if not self.base_url:
            raise RuntimeError("Respuesta no encontrada en la caché y no hay LLM_BASE_URL configurado")
        cabeceras = {"Content-Type": "application/json"}
        if self.api_key:
            cabeceras["Authorization"] = f"Bearer {self.api_key}"
        ultimo = None
        for intento in range(self.reintentos + 1):
            if self.intervalo:
                with ClienteLLM._cerrojo:            # respeta el límite del proveedor (p. ej. 1 petición/s)
                    espera = ClienteLLM._ultima + self.intervalo - time.time()
                    if espera > 0:
                        time.sleep(espera)
                    ClienteLLM._ultima = time.time()
            req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(cuerpo).encode(),
                                         headers=cabeceras, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as e:
                ultimo = f"HTTP {e.code}: {e.read()[:300]!r}"
                if e.code not in (408, 429, 500, 502, 503, 504):     # error del cliente: no tiene sentido reintentar
                    raise RuntimeError(ultimo) from e
            except (urllib.error.URLError, TimeoutError) as e:
                ultimo = str(e)
            time.sleep(min(30, 2 ** intento))                       # fallo transitorio: esperar y reintentar
        raise RuntimeError(f"El servidor LLM no responde tras {self.reintentos} reintentos: {ultimo}")


class LLMSimulado:
    """Sustituto determinista del LLM para probar el sistema sin red ni coste.

    Imita un modelo con tool calling: consulta dos herramientas de las que tenga
    disponibles y propone una cartera según la tendencia. De vez en cuando
    (de forma reproducible) se equivoca a propósito: propone pesos fuera de rango,
    contesta en texto o pide herramientas inexistentes, para ejercitar la
    validación del bucle y la capa de riesgo. NO sirve para sacar conclusiones
    sobre LLMs: solo para comprobar que el código funciona.
    """

    def __init__(self, **_):
        self.modelo = "simulado"
        self.repeticion = 0

    def chat(self, mensajes, herramientas=None) -> dict:
        nombres = [h["function"]["name"] for h in (herramientas or [])]
        resultados = [m["content"] for m in mensajes if m["role"] == "tool"]
        semilla = int(hashlib.md5((json.dumps(mensajes[-1], ensure_ascii=False) + str(self.repeticion))
                                  .encode()).hexdigest(), 16)
        consultables = [n for n in nombres if n != "proponer_cartera"]
        if len(resultados) < min(2, len(consultables)):
            nombre = consultables[len(resultados)]
            if semilla % 40 == 0:
                nombre = "herramienta_inventada"                     # error típico de un LLM pequeño
            args = {"meses": 12} if nombre in ("rentabilidad", "volatilidad") else {}
            return self._tool_call(nombre, args, semilla)
        if semilla % 25 == 1 and not any(m["role"] == "user" and "proponer_cartera" in (m.get("content") or "")
                                         for m in mensajes[2:]):
            return {"mensaje": {"role": "assistant", "content": "Creo que conviene mantener la cartera.",
                                "tool_calls": None}, "tokens": 50, "cache": False}
        letras_ok = list(next(h for h in herramientas if h["function"]["name"] == "proponer_cartera")
                         ["function"]["parameters"]["properties"]["pesos"]["properties"])
        valores = {}
        for l, v in re.findall(r"\b([A-Z]) ([+-]?\d+\.\d) %", resultados[0] if resultados else ""):
            valores[l] = float(v)
        mejores = sorted(valores, key=valores.get, reverse=True)[:3] or letras_ok[:2]
        pesos = {l: round(100 / len(mejores), 1) for l in mejores}
        if semilla % 30 == 2:
            pesos = {l: 70 for l in mejores}                         # alucinación: suma más de 100
        return self._tool_call("proponer_cartera", {"pesos": pesos, "confianza": 0.4 + (semilla % 6) / 10,
                                                    "justificacion": "Regla simulada: los activos con mejor señal."},
                               semilla)

    @staticmethod
    def _tool_call(nombre, args, semilla):
        return {"mensaje": {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{semilla % 10**8}", "type": "function",
             "function": {"name": nombre, "arguments": json.dumps(args)}}]}, "tokens": 120, "cache": False}


def crear_cliente(modelo: str | None = None, **kw):
    if modelo == "simulado":
        return LLMSimulado()
    return ClienteLLM(modelo=modelo, **kw)
