"""Comprueba el comité: monitor de protocolo y una decisión real con los tres arbitrajes.

Uso: python comprobar_parte9.py            → modelo del .env (Gemini)
     python comprobar_parte9.py simulado   → LLM simulado, sin coste
"""
import sys
from src.comite import Comite, Mensaje, verificar
from src.datos import cargar_mercado, activos
from src.entorno import Observacion
from src.llm import crear_cliente

# 1) Monitor de conformidad con conversaciones inventadas
buena = [Mensaje("cfp", "gestor", "riesgo", {}, 1), Mensaje("propose", "riesgo", "gestor", {}, 1),
         Mensaje("accept_proposal", "gestor", "riesgo", {}, 1)]
fallo = [Mensaje("cfp", "gestor", "riesgo", {}, 2), Mensaje("failure", "riesgo", "gestor", {}, 2)]
incompleta = [Mensaje("cfp", "gestor", "riesgo", {}, 3), Mensaje("propose", "riesgo", "gestor", {}, 3)]
rol_falso = [Mensaje("cfp", "gestor", "riesgo", {}, 4), Mensaje("accept_proposal", "riesgo", "gestor", {}, 4)]
desorden = [Mensaje("propose", "riesgo", "gestor", {}, 5)]
for nombre, conv in [("buena", buena), ("failure", fallo), ("incompleta", incompleta),
                     ("rol falso", rol_falso), ("sin cfp", desorden)]:
    print(f"{nombre:11s} → (conformes, incompletas, violaciones) = {verificar(conv)}")

# 2) Una decisión del comité en dos fechas, con los tres arbitrajes
modelo = sys.argv[1] if len(sys.argv) > 1 else None
m = cargar_mercado("etfs")
ver = lambda d: {a: round(100 * x) for a, x in d.items() if x > 0.005}
for fecha in ("2009-03", "2026-11"):
    i = m.index[m.fecha == fecha][0]
    obs = Observacion(0, 1, fecha, m.iloc[:i], activos(m))
    print(f"\n========== {fecha} ==========")
    for arb in ("votacion", "confianza", "contract_net"):
        cliente = crear_cliente(modelo)
        cliente.repeticion = 999
        comite = Comite(cliente, arb)
        decision = comite.decidir(obs)
        if arb == "votacion":                      # las propuestas son las mismas en los tres (caché)
            for n, a in comite.analistas.items():
                p = a.ultima
                print(f"  {n:10s} conf {p.confianza:.2f}  {ver(p.pesos) if p.pesos else 'FAILURE'}")
                print(f"             «{p.justificacion[:150]}»")
            print(f"  desacuerdo entre analistas: {100 * comite.stats.desacuerdo[-1]:.0f} puntos")
        perf = [f"{x.performativa}:{x.para if x.de == 'gestor' else x.de}" for x in comite.stats.mensajes]
        t = comite.traza
        print(f"  [{arb:12s}] decisión {ver(decision) if decision else None}")
        print(f"                 mensajes {perf}")
        print(f"                 conformes {comite.stats.conformes}, violaciones {comite.stats.violaciones}, "
              f"llamadas LLM {t.llamadas_llm} ({t.llamadas_cache} de caché), tokens {t.tokens}")