import numpy as np
from src.datos import cargar_mercado
from src.entorno import Backtester, Config
from src.estrategias import Fija
from src.metricas import tir_anual, caidas, resumen, resumen_periodo, CRISIS

# 1) TIR a mano: 1.000 € durante 12 meses que acaban en 1.100 € → 10 % anual
print("TIR caso simple:", round(100 * tir_anual([1000] + [0] * 11, 1100), 2), "% (esperado 10)")

# 2) Dos aportaciones: 1.000 € al inicio y 1.000 € a mitad de año, al 10 % anual
r = 1.10 ** (1 / 12) - 1
final = 1000 * (1 + r) ** 12 + 1000 * (1 + r) ** 6
print("TIR dos aportaciones:", round(100 * tir_anual([1000] + [0] * 5 + [1000] + [0] * 5, final), 2), "% (esperado 10)")

# 3) Caída: +10 %, −50 %, +100 % → índice 1,10 → 0,55 → 1,10
print("Caída y recuperación:", caidas(np.array([0.10, -0.50, 1.00])), "(esperado −0,5 y 1 mes)")

# 4) Con datos reales
m = cargar_mercado("etfs")
for nombre, pesos in [("100 % EE. UU.", {"acc_eeuu": 1.0}), ("60/40", {"acc_eeuu": 0.6, "bonos": 0.4})]:
    reg = Backtester(m, Config()).ejecutar(Fija(pesos, nombre))
    s = resumen(reg)
    print(f"\n{nombre}:")
    for k in ["tir_%", "valor_final", "aportado", "rent_anual_%", "volatilidad_%", "sharpe",
              "caida_max_%", "meses_recuperacion", "rotacion_anual_%", "comisiones"]:
        print(f"  {k:22s} {s[k]:>12,.2f}")
    c = resumen_periodo(reg, *CRISIS["financiera_2007_2009"])
    print(f"  crisis 2008: rentabilidad {c['rent_periodo_%']:.1f} %, caída {c['caida_max_%']:.1f} %")