import pandas as pd
from src.datos import cargar_mercado, activos

m = cargar_mercado("etfs")
m["anio"] = m.fecha.str[:4]

# 1) Rentabilidad de cada año = producto de (1 + rentabilidad mensual) - 1
anual = m.groupby("anio")[activos(m)].apply(lambda g: (1 + g).prod() - 1) * 100
print("Rentabilidad anual (%) en años clave:")
print(anual.loc[["2008", "2013", "2020", "2022"]].round(1))

# 2) No falta ningún dato en el periodo simulado
sim = m[(m.fecha >= "2006-01") & (m.fecha <= "2026-11")]
print(f"\nMeses simulados: {len(sim)} (esperado 251)")
print(f"Valores vacíos en el periodo: {int(sim.isna().sum().sum())} (esperado 0)")

# 3) Las señales tienen sentido
print(f"\nCAPE en 2009-03 (mínimo de la crisis): {m.set_index('fecha').cape['2009-03']:.1f}")
print(f"CAPE en 2026-11: {m.set_index('fecha').cape['2026-11']:.1f}")
print(f"Tipo a 10 años en 2020-08: {m.set_index('fecha').tipo_bono['2020-08']:.2f} %")