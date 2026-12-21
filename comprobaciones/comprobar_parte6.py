import numpy as np
from src.capa_riesgo import CapaRiesgo
from src.datos import UNIVERSO, cargar_mercado
from src.entorno import Backtester, Config
from src.metricas import resumen

n = list(UNIVERSO)                     # acc_eeuu, acc_desarr, acc_emerg, bonos, oro, liquidez
ver = lambda w: dict((a, round(100 * x, 1)) for a, x in zip(n, w) if x > 0.0005)
h = np.array([6000, 0, 0, 4000, 0, 0.0]); prev = np.array([0.6, 0, 0, 0.4, 0, 0])
sin_rot = CapaRiesgo(max_rotacion=None)

print("R1:", *sin_rot.revisar("compra todo", h, 500, prev, n)[::-1], "→", ver(sin_rot.revisar("compra todo", h, 500, prev, n)[0]))
w, i = sin_rot.revisar({"acc_eeuu": 0.7, "bonos": 0.5}, h, 500, prev, n); print("R2:", i, ver(w))
w, i = sin_rot.revisar({"acc_eeuu": 1.0}, h, 500, prev, n);               print("R3:", i, ver(w))
w, i = sin_rot.revisar({"oro": 0.5, "acc_eeuu": 0.5}, h, 500, prev, n);   print("R3:", i, ver(w))
todo_bonos = np.array([0, 0, 0, 10000, 0, 0.0])
for r in (0.2, 0.1):
    w, i = CapaRiesgo(max_rotacion=r).revisar({"acc_eeuu": 0.6, "bonos": 0.4}, todo_bonos, 500, None, n)
    print(f"R4 ({r:.0%}):", i, ver(w))

# Un "LLM loco" que da bandazos y a veces devuelve basura, con y sin capa
class Loco:
    nombre = "Loco"
    def decidir(self, obs):
        k = obs.t // 3
        return [{"acc_emerg": 1.0}, {"oro": 1.0}, "no sé", {"acc_eeuu": 2.0, "bonos": -1.0}][k % 4]
m = cargar_mercado("etfs")
bt = Backtester(m, Config(frecuencia=3))
for nombre, capa in [("sin capa", None), ("con capa", CapaRiesgo())]:
    reg = bt.ejecutar(Loco(), capa)
    s = resumen(reg)
    print(f"\n{nombre}: TIR {s['tir_%']:.2f} %, caída {s['caida_max_%']:.1f} %, rotación {s['rotacion_anual_%']:.0f} %, "
          f"comisiones {s['comisiones']:.0f} €, meses corregidos {s['meses_corregidos']}")
    print("  peso máximo en oro:", round(100 * max(p[4] for p in reg.pesos), 1), "%")