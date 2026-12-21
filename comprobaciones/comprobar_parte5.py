import pandas as pd
from src.datos import cargar_mercado
from src.entorno import Backtester, Config, Observacion
from src.estrategias import lineas_base, CompraEnCaidas, Momentum
from src.metricas import resumen

m = cargar_mercado("etfs")
def obs_en(fecha):
    i = m.index[m.fecha == fecha][0]
    return Observacion(0, 1, fecha, m.iloc[:i], [c for c in m.columns if c not in ("fecha", "cape", "tipo_bono")])

# 1) Reglas en fechas concretas
print("Compra en caídas 2007-06:", CompraEnCaidas().decidir(obs_en("2007-06")), "(esperado 60 %)")
print("Compra en caídas 2009-03:", CompraEnCaidas().decidir(obs_en("2009-03")), "(esperado 90 %)")
print("Momentum 2009-01:", sorted(Momentum().decidir(obs_en("2009-01"))), "(esperado bonos, liquidez, oro)")

# 2) Todas las líneas base, decidiendo cada mes y cada 3 meses
filas = []
for frec in (1, 3):
    for ag in lineas_base():
        s = resumen(Backtester(m, Config(frecuencia=frec)).ejecutar(ag))
        filas.append({"frec": frec, "estrategia": ag.nombre, "TIR %": s["tir_%"], "vol %": s["volatilidad_%"],
                      "Sharpe": s["sharpe"], "caída %": s["caida_max_%"],
                      "rotación %": s["rotacion_anual_%"], "comisiones €": s["comisiones"]})
pd.set_option("display.width", 200)
print(pd.DataFrame(filas).round(2).to_string(index=False))