from src.datos import cargar_mercado
from src.entorno import Backtester, Config, Observacion
from src.estrategias import Fija

m = cargar_mercado("etfs")
bt = Backtester(m, Config(inicio="2006-01", fin="2006-03"))

# 1) El agente nunca ve el mes que decide
class Espia:
    def decidir(self, obs):
        print(f"Decidiendo {obs.fecha}: el último dato que ve es {obs.historia.fecha.iloc[-1]}")
        return {"acc_eeuu": 0.6, "bonos": 0.4}

reg = bt.ejecutar(Espia())

# 2) El primer mes, calculado a mano
r = m.set_index("fecha").loc["2006-01"]
a_mano = 10_500 * (1 - 0.001) * (0.6 * (1 + r.acc_eeuu) + 0.4 * (1 + r.bonos))
print(f"\nEnero 2006: rentabilidad acciones {100*r.acc_eeuu:+.2f} %, bonos {100*r.bonos:+.2f} %")
print(f"Valor según el programa: {reg.valor[0]:,.2f} €")
print(f"Valor calculado a mano:  {a_mano:,.2f} €")
print(f"Aportado tras 3 meses:   {reg.aportado[-1]:,.0f} €  (esperado 11.500)")