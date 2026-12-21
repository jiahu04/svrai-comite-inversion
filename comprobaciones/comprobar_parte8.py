"""Muestra la conversación completa de una decisión del agente (marzo de 2009).

Uso: python comprobar_parte8.py            → modelo del .env (Gemini)
     python comprobar_parte8.py simulado   → LLM simulado, sin coste
"""
import sys
from src.agente_llm import AgenteLLM
from src.datos import cargar_mercado, activos
from src.entorno import Observacion
from src.llm import crear_cliente

modelo = sys.argv[1] if len(sys.argv) > 1 else None     # None = el modelo del .env
m = cargar_mercado("etfs")
i = m.index[m.fecha == "2009-03"][0]
obs = Observacion(0, 1, "2009-03", m.iloc[:i], activos(m))

for real in (False, True):
    cliente = crear_cliente(modelo)
    cliente.repeticion = 999                      # no se mezcla con la caché de los experimentos
    ag = AgenteLLM(cliente, real=real)
    p = ag.proponer(obs)
    print("=" * 30, "REAL" if real else "ANÓNIMO", "=" * 30)
    for msg in ag.conversacion:
        if msg["role"] == "system":
            print("[SISTEMA]\n" + msg["content"])
        elif msg["role"] == "user":
            print("[USUARIO] " + msg["content"])
        elif msg["role"] == "assistant":
            for tc in msg.get("tool_calls") or []:
                print(f"[LLM pide] {tc['function']['name']}({tc['function'].get('arguments')})")
            if msg.get("content"):
                print("[LLM dice] " + msg["content"])
        else:
            print("[RESULTADO] " + msg["content"])
    t = ag.traza
    print(f"→ Propuesta: { {k: round(100 * v) for k, v in (p.pesos or {}).items()} }, confianza {p.confianza}")
    print(f"→ {t.llamadas_llm} llamadas al LLM ({t.llamadas_cache} de caché), {t.tokens} tokens, "
          f"{t.errores_formato} errores de formato, {t.segundos:.1f} s\n")