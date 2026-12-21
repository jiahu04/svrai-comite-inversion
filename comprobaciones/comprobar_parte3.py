import numpy as np
from src.datos import cargar_mercado
from src.entorno import Backtester, Config, ejecutar_orden

w = np.array([0.6, 0.4])

# 1) 5.000/5.000 + 500: tras invertir los 500 € queda 52/48, a casi 8 puntos → SÍ rebalancea
h, ventas, com = ejecutar_orden(np.array([5000.0, 5000.0]), 500, w, banda=0.05, comision=0.001)
print("Caso 1:", h.round(2), "ventas", ventas, "comisión", round(com, 2))

# 2) 6.600/3.400 + 500: tras invertir queda 63/37, a 3 puntos → NO vende
h, ventas, com = ejecutar_orden(np.array([6600.0, 3400.0]), 500, w, banda=0.05, comision=0.001)
print("Caso 2 con banda:", h.round(2), "ventas", ventas, "comisión", round(com, 2))

# 3) El mismo caso sin banda (comportamiento antiguo) → vende 300 €
h, ventas, com = ejecutar_orden(np.array([6600.0, 3400.0]), 500, w, banda=0.0, comision=0.001)
print("Caso 2 sin banda:", h.round(2), "ventas", ventas, "comisión", round(com, 2))

# 4) Frecuencia 3 y comparación de comisiones en 20 años
m = cargar_mercado("etfs")
decisiones = []
class Fija6040:
    def decidir(self, obs):
        decisiones.append(obs.fecha)
        return {"acc_eeuu": 0.6, "bonos": 0.4}
Backtester(m, Config(inicio="2006-01", fin="2006-12", frecuencia=3)).ejecutar(Fija6040())
print("\nMeses en que decide:", decisiones)

for banda in (0.0, 0.05):
    r = Backtester(m, Config(banda=banda)).ejecutar(Fija6040())
    meses_venta = sum(x > 0 for x in r.rotacion)
    print(f"60/40 2006-2026, banda {banda:.0%}: vende en {meses_venta} de {len(r.rotacion)} meses, "
          f"comisiones {sum(r.comisiones):.0f} €, valor final {r.valor[-1]:,.0f} €")

from src.entorno import con_aportacion_sin_ventas

w6 = np.array([0.30, 0.15, 0.10, 0.25, 0.10, 0.10])          # objetivo con 6 activos
h6 = np.array([3200, 1400, 1000, 2350, 1000, 1050], float)   # unos por encima, otros por debajo
nueva = con_aportacion_sin_ventas(h6, 500, w6)
print("Reparto de los 500 €:", (nueva - h6).round(1))
print("Por debajo del objetivo antes:", (w6 * (h6.sum() + 500) - h6 > 0))