"""Ejecuta los experimentos del trabajo y guarda tablas, gráficas y trazas en resultados/.

Uso:
    python -m experimentos.ejecutar --modelo simulado            # prueba rápida, sin LLM real
    python -m experimentos.ejecutar --exp 1 2 --reps 3           # LLM configurado en .env
    python -m experimentos.ejecutar --exp 3 4 --frecuencia 3

Experimentos:
  1. Agente LLM (con capa de riesgo) frente a las líneas base.
  2. Agente LLM sin capa de riesgo y con distintos límites de rotación.
  3. Agente único frente a comité, con los tres mecanismos de arbitraje.
  4. Datos anonimizados frente a fechas y nombres reales (memorización).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agente_llm import AgenteLLM  # noqa: E402
from src.capa_riesgo import CapaRiesgo  # noqa: E402
from src.comite import Comite  # noqa: E402
from src.datos import PERIODO, UNIVERSO, cargar_mercado  # noqa: E402
from src.entorno import Backtester, Config  # noqa: E402
from src.estrategias import Aleatoria, lineas_base  # noqa: E402
from src.llm import crear_cliente  # noqa: E402
from src.metricas import CRISIS, resumen, resumen_periodo  # noqa: E402

RAIZ_RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resultados")
RES = RAIZ_RES                     # se cambia en main() a resultados/<modelo>/
COLUMNAS_TABLA = ["tir_%", "valor_final", "rent_anual_%", "volatilidad_%", "sharpe", "caida_max_%",
                  "meses_recuperacion", "peso_medio_renta_variable_%", "activos_usados_medio", "rotacion_anual_%",
                  "comisiones", "meses_corregidos"]


def fila(nombre, rep, reg, agente=None, extra=None):
    r = {"config": nombre, "rep": rep, **resumen(reg)}
    for c, (a, b) in CRISIS.items():
        if reg.fechas[0] <= a:
            r[f"crisis_{c}_%"] = resumen_periodo(reg, a, b)["rent_periodo_%"]
    tr = getattr(agente, "traza", None)
    if tr is not None and tr.decisiones:
        r.update({"decisiones": tr.decisiones, "llamadas_llm": tr.llamadas_llm,
                  "llamadas_llm_por_decision": tr.llamadas_llm / tr.decisiones,
                  "tokens_por_decision": tr.tokens / tr.decisiones, "errores_formato": tr.errores_formato,
                  "sin_decision": tr.sin_decision, "segundos": tr.segundos})
    if extra:
        r.update(extra)
    return r


def guardar_traza(nombre, rep, reg, agente):
    os.makedirs(os.path.join(RES, "trazas"), exist_ok=True)
    datos = {"config": nombre, "rep": rep, "activos": reg.activos, "fechas": reg.fechas,
             "pesos": [list(map(float, w)) for w in reg.pesos], "intervenciones": reg.intervenciones,
             "valor": reg.valor}
    if hasattr(agente, "analistas"):
        datos["analistas"] = {n: a.traza.registro for n, a in agente.analistas.items()}
    elif hasattr(agente, "traza"):
        datos["decisiones"] = agente.traza.registro
    nombre_fichero = "".join(ch if ch.isalnum() else "_" for ch in nombre) + f"_rep{rep}.json"
    with open(os.path.join(RES, "trazas", nombre_fichero), "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, default=float)


def correr(bt, nombre, agente, capa, rep, extra=None):
    """Una simulación completa. Devuelve (nombre, rep, registro, fila de métricas)."""
    t0 = time.time()
    reg = bt.ejecutar(agente, capa)
    f = fila(nombre, rep, reg, agente, extra(agente) if extra else None)
    if hasattr(agente, "traza"):
        guardar_traza(nombre, rep, reg, agente)
    print(f"  {nombre:<38} rep {rep}  TIR {f['tir_%']:5.2f} %  caída {f['caida_max_%']:6.1f} %  "
          f"({time.time() - t0:.0f} s)", flush=True)
    return nombre, rep, reg, f


def lanzar(trabajos, paralelo):
    """Ejecuta trabajos (funciones sin argumentos que devuelven listas de resultados de `correr`).
    En paralelo con hilos: las llamadas al LLM esperan red, así que se solapan bien."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, paralelo)) as ex:
        bloques = list(ex.map(lambda tr: tr(), trabajos))
    filas, regs = [], {}
    for bloque in bloques:
        for nombre, rep, reg, f in bloque:
            filas.append(f)
            regs[(nombre, rep)] = reg
    return filas, regs


def resumir(filas, nombre_exp):
    df = pd.DataFrame(filas)
    df.to_csv(os.path.join(RES, f"{nombre_exp}.csv"), index=False)
    numericas = df.select_dtypes("number").columns.drop("rep")
    media = df.groupby("config", sort=False)[numericas].mean()
    desv = df.groupby("config", sort=False)[numericas].std()
    media.to_csv(os.path.join(RES, f"{nombre_exp}_media.csv"))
    desv.to_csv(os.path.join(RES, f"{nombre_exp}_desviacion.csv"))
    return media, desv


def tabla_md(media, desv, columnas):
    cols = [c for c in columnas if c in media.columns]
    lineas = ["| Configuración | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for cfg in media.index:
        celdas = []
        for c in cols:
            m, s = media.loc[cfg, c], desv.loc[cfg, c]
            if pd.isna(m):
                celdas.append("—")
            else:
                celdas.append(f"{m:,.2f}" + (f" ± {s:.2f}" if pd.notna(s) and s > 1e-9 else ""))
        lineas.append(f"| {cfg} | " + " | ".join(celdas) + " |")
    return "\n".join(lineas)


def graficas(registros, nombres, fichero, titulo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, height_ratios=[2, 1])
    for n in nombres:
        reg = registros.get((n, 0))
        if reg is None:
            continue
        x = pd.to_datetime(reg.fechas)
        a1.plot(x, np.array(reg.valor) / 1000, label=n, lw=1.4)
        a2.plot(x, 100 * reg.peso_clase("renta_variable"), lw=1.1)
    reg0 = registros[(nombres[0], 0)]
    a1.plot(pd.to_datetime(reg0.fechas), np.array(reg0.aportado) / 1000, "k--", lw=1, label="Total aportado")
    a1.set_ylabel("Valor de la cartera (miles €)")
    a1.set_title(titulo)
    a1.legend(fontsize=8, frameon=False)
    a2.set_ylabel("% renta variable")
    a2.set_ylim(-5, 105)
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, fichero), dpi=130)
    plt.close(fig)


def grafica_reparto(reg, fichero, titulo):
    """Reparto de la cartera a lo largo del tiempo (áreas apiladas)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 3.6))
    w = 100 * np.asarray(reg.pesos)
    ax.stackplot(pd.to_datetime(reg.fechas), w.T, labels=[UNIVERSO[a][2] for a in reg.activos], alpha=0.85)
    ax.set_ylabel("% de la cartera")
    ax.set_ylim(0, 100)
    ax.set_title(titulo)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, fichero), dpi=130)
    plt.close(fig)


def main():
    global RES
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--modelo", default=None, help="'simulado' o el nombre del modelo (por defecto, LLM_MODEL)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--frecuencia", type=int, default=3, help="todos los agentes deciden cada N meses")
    ap.add_argument("--paralelo", type=int, default=4, help="simulaciones simultáneas (llamadas al LLM en paralelo)")
    ap.add_argument("--fuente", choices=["etfs", "shiller"], default="etfs",
                    help="etfs: 6 ETFs 2006-2026 · shiller: respaldo con 3 activos 2000-2026")
    ap.add_argument("--inicio", default=None)
    ap.add_argument("--fin", default=None)
    a = ap.parse_args()
    a.inicio = a.inicio or PERIODO[a.fuente][0]
    a.fin = a.fin or PERIODO[a.fuente][1]

    mercado = cargar_mercado(a.fuente)
    # Todos los agentes (líneas base y LLM) deciden cada `frecuencia` meses: así solo cambia cómo deciden
    bt = Backtester(mercado, Config(inicio=a.inicio, fin=a.fin, frecuencia=a.frecuencia))
    nombre_modelo = crear_cliente(a.modelo).modelo
    RES = os.path.join(RAIZ_RES, a.fuente + "_" + "".join(ch if ch.isalnum() or ch in "-." else "_"
                                                          for ch in nombre_modelo))
    os.makedirs(RES, exist_ok=True)
    print(f"Modelo: {nombre_modelo} · periodo {a.inicio} – {a.fin} · decisiones cada {a.frecuencia} meses")
    tablas = []

    def cliente(rep):
        c = crear_cliente(a.modelo)          # un cliente por hilo (conexión propia a la caché)
        c.repeticion = rep
        return c

    def agente_unico(rep, real=False):
        return AgenteLLM(cliente(rep), nombre="Agente LLM", real=real)

    def trabajo(bt, nombre, fabrica, capa, rep, extra=None):
        return lambda: [correr(bt, nombre, fabrica(), capa, rep, extra)]

    capa = CapaRiesgo()                                  # 30-90 % renta variable, rotación ≤ 20 % al mes

    if 1 in a.exp:
        print("\n== Experimento 1: agente LLM frente a líneas base ==")
        trabajos = []
        for ag in lineas_base():
            if isinstance(ag, Aleatoria):
                trabajos += [trabajo(bt, "Aleatoria", lambda r=rep: Aleatoria(r), None, rep) for rep in range(a.reps)]
            else:
                trabajos.append(trabajo(bt, ag.nombre, lambda g=ag: g, None, 0))
        trabajos += [trabajo(bt, "Agente LLM + capa de riesgo", lambda r=rep: agente_unico(r), capa, rep)
                     for rep in range(a.reps)]
        filas, regs = lanzar(trabajos, a.paralelo)
        media, desv = resumir(filas, "exp1")
        graficas(regs, ["100 % acciones EE. UU.", "60/40 rebalanceada", "Equiponderada (1/N)",
                        "Momentum (3 mejores)", "Agente LLM + capa de riesgo"],
                 "exp1_evolucion.png", "Experimento 1: evolución de la cartera (10.000 € + 500 €/mes)")
        grafica_reparto(regs[("Agente LLM + capa de riesgo", 0)], "exp1_reparto_agente.png",
                        "Reparto decidido por el agente LLM (repetición 0)")
        tablas.append(("Experimento 1. Agente LLM frente a líneas base", media, desv, COLUMNAS_TABLA))

    if 2 in a.exp:
        # Las entradas del LLM no dependen de la capa de riesgo, así que las cuatro configuraciones
        # comparten las mismas decisiones del LLM (la caché las reutiliza): se aísla el efecto de la capa.
        print("\n== Experimento 2: efecto de la capa de riesgo ==")
        capas = [("Sin capa de riesgo", None),
                 ("Capa sin límite de rotación", CapaRiesgo(max_rotacion=None)),
                 ("Capa, rotación ≤ 20 %", CapaRiesgo(max_rotacion=0.2)),
                 ("Capa, rotación ≤ 10 %", CapaRiesgo(max_rotacion=0.1))]
        trabajos = [(lambda r=rep: [correr(bt, n, agente_unico(r), c, r) for n, c in capas])
                    for rep in range(a.reps)]
        filas, regs = lanzar(trabajos, a.paralelo)
        media, desv = resumir(filas, "exp2")
        graficas(regs, [n for n, _ in capas], "exp2_capa_riesgo.png", "Experimento 2: con y sin capa de riesgo")
        tablas.append(("Experimento 2. Capa de riesgo y límites de rotación", media, desv,
                       ["tir_%", "valor_final", "sharpe", "caida_max_%", "rotacion_anual_%", "comisiones",
                        "meses_corregidos"]))

    if 3 in a.exp:
        # Los analistas no ven la decisión del gestor: sus propuestas son las mismas con los tres
        # arbitrajes, así que solo el primero llama al LLM y los otros dos salen de la caché.
        print("\n== Experimento 3: agente único frente a comité ==")
        extra = lambda c: {"mensajes_por_decision": len(c.stats.mensajes) / max(1, c.conv),  # noqa: E731
                           "conv_conformes": c.stats.conformes, "conv_incompletas": c.stats.incompletas,
                           "conv_violaciones": c.stats.violaciones,
                           "desacuerdo_medio_pp": 100 * float(np.mean(c.stats.desacuerdo or [0]))}

        def comite_rep(rep):
            out = [correr(bt, "Agente LLM único", agente_unico(rep), capa, rep)]
            for arb in ("votacion", "confianza", "contract_net"):
                out.append(correr(bt, f"Comité ({arb})", Comite(cliente(rep), arb), capa, rep, extra))
            return out

        filas, regs = lanzar([lambda r=rep: comite_rep(r) for rep in range(a.reps)], a.paralelo)
        media, desv = resumir(filas, "exp3")
        graficas(regs, ["Agente LLM único", "Comité (votacion)", "Comité (confianza)", "Comité (contract_net)"],
                 "exp3_comite.png", "Experimento 3: agente único frente a comité")
        grafica_reparto(regs[("Comité (confianza)", 0)], "exp3_reparto_comite.png",
                        "Reparto decidido por el comité con arbitraje por confianza (repetición 0)")
        tablas.append(("Experimento 3. Agente único frente a comité", media, desv,
                       ["tir_%", "sharpe", "caida_max_%", "rotacion_anual_%", "llamadas_llm_por_decision",
                        "tokens_por_decision", "errores_formato", "mensajes_por_decision", "desacuerdo_medio_pp",
                        "conv_conformes", "conv_violaciones"]))

    if 4 in a.exp:
        print("\n== Experimento 4: memorización (anónimo frente a real) ==")
        trabajos = [trabajo(bt, "Datos reales (fechas y nombres)" if real else "Datos anonimizados",
                            lambda r=rep, re=real: agente_unico(r, re), capa, rep)
                    for real in (False, True) for rep in range(a.reps)]
        filas, regs = lanzar(trabajos, a.paralelo)
        media, desv = resumir(filas, "exp4")
        graficas(regs, ["Datos anonimizados", "Datos reales (fechas y nombres)"], "exp4_memorizacion.png",
                 "Experimento 4: ¿recuerda el LLM el mercado?")
        tablas.append(("Experimento 4. Memorización", media, desv,
                       ["tir_%", "sharpe", "caida_max_%", "peso_medio_renta_variable_%"] +
                       [f"crisis_{c}_%" for c in CRISIS]))

    with open(os.path.join(RES, "tablas.md"), "w", encoding="utf-8") as f:
        f.write(f"Modelo: `{nombre_modelo}` · periodo {a.inicio} – {a.fin} · repeticiones: {a.reps} · "
                f"decisiones cada {a.frecuencia} meses\n\n")
        for titulo, media, desv, cols in tablas:
            f.write(f"## {titulo}\n\n{tabla_md(media, desv, cols)}\n\n")
    print(f"\nResultados en {RES}")


if __name__ == "__main__":
    main()