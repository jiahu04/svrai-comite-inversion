"""Datos de mercado: rentabilidades mensuales de varios activos y dos señales de valoración.

Dos fuentes, con el mismo formato de salida (una columna de rentabilidad por activo):

* "etfs" (la principal): seis ETFs descargados de Yahoo Finance con `yfinance`
  (precio ajustado por dividendos = rentabilidad total, ya neta de la comisión
  del fondo). Se descargan UNA vez con `python -m src.datos --fuente etfs` y el
  CSV queda versionado en el repositorio. Periodo útil: 2006–2026.

* "shiller" (respaldo, sin Yahoo): S&P 500 con dividendos, bono del Tesoro a 10
  años y oro, desde los datasets públicos de Shiller y de precios del oro en
  github.com/datasets. Periodo útil: 2000–2026. Sirve para probar el código y
  para un experimento de robustez con un periodo más largo.

Señales comunes (del dataset de Shiller): CAPE (PER ajustado al ciclo del S&P 500)
y rendimiento del bono a 10 años, para el analista de valoración.
"""
from __future__ import annotations

import argparse
import os
import urllib.request

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_DATOS = os.path.join(RAIZ, "datos")
URLS = {"shiller_raw.csv": "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv",
        "oro_raw.csv": "https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv"}

# nombre interno: (clase, etiqueta anónima que ve el LLM, nombre real, ticker del ETF)
UNIVERSO = {
    "acc_eeuu":     ("renta_variable", "renta variable de un gran mercado desarrollado", "acciones de EE. UU. (S&P 500)", "SPY"),
    "acc_desarr":   ("renta_variable", "renta variable de otros mercados desarrollados", "acciones de Europa, Japón y Pacífico (MSCI EAFE)", "EFA"),
    "acc_emerg":    ("renta_variable", "renta variable de mercados emergentes", "acciones emergentes (MSCI Emerging Markets)", "EEM"),
    "bonos":        ("renta_fija", "bonos de gobierno a medio plazo", "bonos del Tesoro de EE. UU. a 7-10 años", "IEF"),
    "oro":          ("oro", "oro", "oro", "GLD"),
    "liquidez":     ("liquidez", "liquidez (deuda pública a muy corto plazo)", "letras del Tesoro de EE. UU. a 1-3 años", "SHY"),
}
CLASES = ["renta_variable", "renta_fija", "oro", "liquidez"]
PERIODO = {"etfs": ("2006-01", "2026-11"), "shiller": ("2000-01", "2026-11")}


def _descargar_publicos():
    for nombre, url in URLS.items():
        ruta = os.path.join(DIR_DATOS, nombre)
        if not os.path.exists(ruta):
            urllib.request.urlretrieve(url, ruta)


def _precio_bono(cupon: float, tipo: float, anios: int = 10) -> float:
    if tipo <= 1e-9:
        return 1 + cupon * anios
    d = (1 + tipo) ** -anios
    return cupon * (1 - d) / tipo + d


def senales_shiller() -> pd.DataFrame:
    """CAPE y tipo a 10 años por mes (y lo necesario para la fuente de respaldo)."""
    _descargar_publicos()
    d = pd.read_csv(os.path.join(DIR_DATOS, "shiller_raw.csv"), parse_dates=["Date"]).sort_values("Date")
    d["Dividend"] = d["Dividend"].ffill()            # los últimos meses aún no tienen dividendo publicado
    d["PE10"] = d["PE10"].ffill()
    s = pd.DataFrame({"fecha": d["Date"].dt.strftime("%Y-%m").values, "precio": d["SP500"].values,
                      "dividendo": d["Dividend"].values, "cape": d["PE10"].values,
                      "tipo_bono": d["Long Interest Rate"].values})
    # Percentil de cada mes frente a TODA su historia anterior (desde 1871/1881), sin mirar el futuro
    s["cape_pct"] = percentil_historico(s["cape"])
    s["tipo_pct"] = percentil_historico(s["tipo_bono"])
    return s


def percentil_historico(serie: pd.Series) -> np.ndarray:
    """% de los meses ANTERIORES con un valor menor que el actual (solo pasado)."""
    v = serie.to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    for t in range(len(v)):
        previos = v[:t][np.isfinite(v[:t])]
        if np.isfinite(v[t]) and len(previos) >= 120:          # al menos 10 años de historia
            out[t] = 100 * (previos < v[t]).mean()
    return out


def mercado_shiller() -> pd.DataFrame:
    """Respaldo: S&P 500 con dividendos, bono a 10 años (bono a la par revalorizado con el tipo) y oro."""
    s = senales_shiller()
    r_acc = (s.precio + s.dividendo / 12) / s.precio.shift(1) - 1
    y = s.tipo_bono / 100
    r_bon = [np.nan] + [y.iloc[t - 1] / 12 + _precio_bono(y.iloc[t - 1], y.iloc[t]) - 1 for t in range(1, len(s))]
    oro = pd.read_csv(os.path.join(DIR_DATOS, "oro_raw.csv")).rename(columns={"Date": "fecha", "Price": "p_oro"})
    m = pd.DataFrame({"fecha": s.fecha, "acc_eeuu": r_acc, "bonos": r_bon, "cape": s.cape, "tipo_bono": s.tipo_bono,
                      "cape_pct": s.cape_pct, "tipo_pct": s.tipo_pct})
    m = m.merge(oro, on="fecha", how="inner")
    m["oro"] = m.p_oro / m.p_oro.shift(1) - 1
    return m.drop(columns="p_oro").dropna(subset=["acc_eeuu", "bonos", "oro"]).reset_index(drop=True)


def descargar_etfs(ruta: str):
    """Precios mensuales ajustados de los seis ETFs. Ejecutar una vez en un ordenador con internet."""
    import yfinance as yf

    tickers = [v[3] for v in UNIVERSO.values()]
    p = yf.download(tickers, start="1993-01-01", interval="1mo", auto_adjust=True, progress=False)["Close"]
    p.index = p.index.strftime("%Y-%m")
    p.index.name = "fecha"
    p.to_csv(ruta)


def mercado_etfs() -> pd.DataFrame:
    ruta = os.path.join(DIR_DATOS, "etfs_precios.csv")
    if not os.path.exists(ruta):
        raise FileNotFoundError("Falta datos/etfs_precios.csv. Ejecuta: python -m src.datos --fuente etfs")
    p = pd.read_csv(ruta).set_index("fecha")
    r = p.pct_change()
    m = pd.DataFrame({"fecha": p.index})
    for nombre, (_, _, _, ticker) in UNIVERSO.items():
        m[nombre] = r[ticker].values
    senales = ["cape", "tipo_bono", "cape_pct", "tipo_pct"]
    m = m.merge(senales_shiller()[["fecha"] + senales], on="fecha", how="left")
    m[senales] = m[senales].ffill()
    return m.dropna(subset=list(UNIVERSO)).reset_index(drop=True)


def cargar_mercado(fuente: str = "etfs") -> pd.DataFrame:
    ruta = os.path.join(DIR_DATOS, f"mercado_{fuente}.csv")
    if not os.path.exists(ruta) or "cape_pct" not in pd.read_csv(ruta, nrows=1).columns:
        (mercado_etfs() if fuente == "etfs" else mercado_shiller()).to_csv(ruta, index=False)
    return pd.read_csv(ruta)


def activos(mercado: pd.DataFrame) -> list[str]:
    """Activos presentes en el mercado cargado, en el orden del universo."""
    return [a for a in UNIVERSO if a in mercado.columns]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuente", choices=["etfs", "shiller"], default="etfs")
    a = ap.parse_args()
    if a.fuente == "etfs":
        descargar_etfs(os.path.join(DIR_DATOS, "etfs_precios.csv"))
    ruta = os.path.join(DIR_DATOS, f"mercado_{a.fuente}.csv")
    if os.path.exists(ruta):
        os.remove(ruta)
    m = cargar_mercado(a.fuente)
    print(f"{a.fuente}: {m.fecha.iloc[0]} – {m.fecha.iloc[-1]} ({len(m)} meses)")
    for x in activos(m):
        anios = len(m) / 12
        print(f"  {x:<11} rentabilidad anual {100 * ((1 + m[x]).prod() ** (1 / anios) - 1):5.2f} %"
              f" · volatilidad {100 * m[x].std() * 12 ** 0.5:4.1f} %")