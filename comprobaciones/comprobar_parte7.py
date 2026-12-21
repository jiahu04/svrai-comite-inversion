from src.datos import cargar_mercado, activos
from src.entorno import Observacion
from src.herramientas import ejecutar_herramienta, catalogo, schema_proponer
import json

m = cargar_mercado("etfs")
def obs_en(fecha):
    i = m.index[m.fecha == fecha][0]
    return Observacion(0, 1, fecha, m.iloc[:i], activos(m))

o = obs_en("2009-03")                         # ve datos hasta febrero de 2009
print("Catálogo anónimo:\n" + catalogo(o.activos, real=False))
print("Catálogo real:\n" + catalogo(o.activos, real=True))

print("\n--- Marzo de 2009 ---")
for nombre, args in [("rentabilidad", '{"meses": 12}'), ("caida_desde_maximo", "{}"),
                     ("tendencia", '{"activo": "A"}'), ("volatilidad", '{"activo": "D", "meses": 24}')]:
    print(ejecutar_herramienta(nombre, args, o))
print("Anónimo:", ejecutar_herramienta("valoracion", "{}", o, real=False))
print("Real:   ", ejecutar_herramienta("valoracion", "{}", o, real=True))
print("Real:   ", ejecutar_herramienta("tipos_interes", "{}", o, real=True))
print("Hoy:    ", ejecutar_herramienta("valoracion", "{}", obs_en("2026-11"), real=True))

print("\n--- Errores (deben volver como texto, sin romper nada) ---")
print(ejecutar_herramienta("rentabilidad", '{"activo": "Z"}', o))
print(ejecutar_herramienta("rentabilidad", '{"meses": 500}', o))
print(ejecutar_herramienta("adivinar_futuro", "{}", o))
print(ejecutar_herramienta("rentabilidad", "esto no es json", o))
print(ejecutar_herramienta("valoracion", "{}", o, permitidas=["volatilidad", "caida_desde_maximo"]))

print("\nSchema de la acción final:", json.dumps(schema_proponer(o.activos)["function"]["parameters"]["properties"]["pesos"]))