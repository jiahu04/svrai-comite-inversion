Modelo: `gemini-3.1-flash-lite` · periodo 2006-01 – 2026-11 · repeticiones: 3 · decisiones cada 3 meses

## Experimento 1. Agente LLM frente a líneas base

| Configuración | tir_% | valor_final | rent_anual_% | volatilidad_% | sharpe | caida_max_% | meses_recuperacion | peso_medio_renta_variable_% | activos_usados_medio | rotacion_anual_% | comisiones | meses_corregidos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Aleatoria | 6.49 ± 0.46 | 298,224.34 ± 17381.22 | 6.66 ± 0.43 | 10.63 ± 0.78 | 0.63 ± 0.07 | -33.37 ± 6.55 | 37.00 ± 4.58 | 49.24 ± 1.55 | 5.37 ± 0.05 | 181.90 ± 6.36 | 8,892.13 ± 365.12 | 0.00 |
| 100 % acciones EE. UU. | 12.52 | 669,495.75 | 10.83 | 15.01 | 0.72 | -50.78 | 52.00 | 100.00 | 1.00 | 0.00 | 135.50 | 0.00 |
| 60/40 rebalanceada | 8.76 | 401,380.72 | 8.14 | 9.20 | 0.88 | -28.70 | 35.00 | 60.90 | 2.00 | 1.56 | 284.56 | 0.00 |
| Equiponderada (1/N) | 6.75 | 308,043.85 | 6.73 | 9.46 | 0.71 | -25.35 | 30.00 | 50.78 | 6.00 | 0.61 | 190.11 | 0.00 |
| Compra en caídas | 9.61 | 450,001.40 | 8.88 | 10.93 | 0.81 | -40.15 | 37.00 | 66.36 | 2.00 | 14.43 | 935.59 | 0.00 |
| Momentum (3 mejores) | 6.69 | 305,719.08 | 7.37 | 11.74 | 0.63 | -27.05 | 77.00 | 59.34 | 3.00 | 89.16 | 4,673.39 | 0.00 |
| Agente LLM + capa de riesgo | 6.93 ± 0.38 | 315,721.08 ± 15152.52 | 7.16 ± 0.44 | 9.46 ± 0.02 | 0.76 ± 0.05 | -21.45 ± 0.91 | 29.33 ± 0.58 | 55.91 ± 1.06 | 5.22 ± 0.10 | 59.87 ± 2.90 | 3,156.54 ± 149.10 | 59.33 ± 3.21 |

## Experimento 2. Capa de riesgo y límites de rotación

| Configuración | tir_% | valor_final | sharpe | caida_max_% | rotacion_anual_% | comisiones | meses_corregidos |
|---|---|---|---|---|---|---|---|
| Sin capa de riesgo | 6.76 ± 0.31 | 308,896.76 ± 12301.14 | 0.77 ± 0.05 | -15.99 ± 1.86 | 70.41 ± 3.15 | 3,541.72 ± 134.45 | 0.00 |
| Capa sin límite de rotación | 6.86 ± 0.38 | 312,837.36 ± 15028.77 | 0.75 ± 0.05 | -21.72 ± 1.10 | 61.52 ± 3.34 | 3,177.70 ± 130.27 | 49.33 ± 1.15 |
| Capa, rotación ≤ 20 % | 6.93 ± 0.38 | 315,721.08 ± 15152.52 | 0.76 ± 0.05 | -21.45 ± 0.91 | 59.87 ± 2.90 | 3,156.54 ± 149.10 | 59.33 ± 3.21 |
| Capa, rotación ≤ 10 % | 6.88 ± 0.40 | 313,729.72 ± 15852.09 | 0.75 ± 0.06 | -21.28 ± 1.69 | 53.85 ± 1.77 | 2,845.52 ± 130.66 | 114.67 ± 4.93 |

## Experimento 3. Agente único frente a comité

| Configuración | tir_% | sharpe | caida_max_% | rotacion_anual_% | llamadas_llm_por_decision | tokens_por_decision | errores_formato | mensajes_por_decision | desacuerdo_medio_pp | conv_conformes | conv_violaciones |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Agente LLM único | 6.93 ± 0.38 | 0.76 ± 0.05 | -21.45 ± 0.91 | 59.87 ± 2.90 | 2.40 ± 0.03 | 3,068.52 ± 41.71 | 0.00 | — | — | — | — |
| Comité (votacion) | 7.22 ± 0.74 | 0.92 ± 0.05 | -18.63 ± 0.92 | 55.63 ± 4.61 | 6.00 ± 0.01 | 5,079.82 ± 0.14 | 0.33 ± 0.58 | 9.00 | 34.29 ± 1.10 | 252.00 | 0.00 |
| Comité (confianza) | 6.75 ± 0.54 | 0.86 ± 0.04 | -18.07 ± 0.52 | 37.86 ± 3.79 | 6.00 ± 0.01 | 5,079.82 ± 0.14 | 0.33 ± 0.58 | 9.00 | 34.29 ± 1.10 | 252.00 | 0.00 |
| Comité (contract_net) | 7.67 ± 0.24 | 0.65 ± 0.04 | -28.20 ± 2.88 | 102.28 ± 4.37 | 6.00 ± 0.01 | 5,079.82 ± 0.14 | 0.33 ± 0.58 | 9.00 | 34.29 ± 1.10 | 252.00 | 0.00 |

## Experimento 4. Memorización

| Configuración | tir_% | sharpe | caida_max_% | peso_medio_renta_variable_% | crisis_financiera_2007_2009_% | crisis_covid_2020_% | crisis_inflacion_2022_% |
|---|---|---|---|---|---|---|---|
| Datos anonimizados | 6.93 ± 0.38 | 0.76 ± 0.05 | -21.45 ± 0.91 | 55.91 ± 1.06 | -12.55 ± 1.50 | -2.83 ± 0.55 | -14.81 ± 1.07 |
| Datos reales (fechas y nombres) | 8.06 ± 0.15 | 0.92 ± 0.01 | -17.87 ± 2.02 | 57.32 ± 0.40 | -9.73 ± 1.76 | 0.57 ± 1.58 | -14.06 ± 1.15 |

