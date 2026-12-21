   # Comité de inversión multiagente con LLMs

Trabajo de **SVRAI** (Síntesis, Verificación y Razonamiento sobre Agentes Inteligentes), MULCIA, Universidad de Sevilla, curso 2026-27.
Autor: **Jianwu Hu**

Agentes que gestionan la cartera de un inversor que aporta 500 € al mes durante 20 años (2006-2026) y la reparten entre seis fondos indexados: acciones de EE. UU., de otros países desarrollados y emergentes, bonos, oro y liquidez. Se compara una arquitectura de agentes LLM con estrategias clásicas sin LLM. La aportación está en la **arquitectura** (agente ReAct con herramientas + capa de riesgo con prioridad), el **protocolo** del comité y la **evaluación experimental**, no en la llamada al LLM.

El informe está en `informe/informe.md`.

## Arquitectura

```
     datos hasta el mes anterior (anonimizados)          todos los agentes deciden cada 3 meses
                        │
   ┌───────────────────────────────────────────┐
   │  Agente (uno de):                         │
   │  · línea base reactiva (regla fija)  ─────┼──────────────┐  sin capa
   │  · agente LLM ReAct con herramientas      │  Tema 6      │
   │  · comité: 3 analistas LLM + gestor       │  Temas 4, 7  │
   │    (cfp → propose → accept/reject)        │              │
   └────────────────────┬──────────────────────┘              │
                        │ propuesta de reparto                │
   ┌───────────────────────────────────────────┐              │
   │  Capa de riesgo reactiva (prioridad alta) │  Tema 2      │
   │  R1 validez · R2 pesos · R3 límites ·     │              │
   │  R4 rotación máxima por tramos            │              │
   └────────────────────┬──────────────────────┘              │
                        │ reparto objetivo                    │
   ┌───────────────────────────────────────────┐              │
   │  Entorno: simulador mensual               │──────────────┘
   │  aportación → banda de rebalanceo ±5 pp → │  Tema 1
   │  comisión 0,1 % → rentabilidad del mes    │
   └───────────────────────────────────────────┘
```

| Fichero | Qué hace | Temas |
|---|---|---|
| `src/datos.py` | Descarga y prepara los datos: rentabilidad mensual de los 6 ETFs y señales de Shiller (CAPE y tipos, como percentil histórico) | — |
| `src/entorno.py` | Simulador mensual: percepción → decisión → acción, aportaciones, rebalanceo por bandas y comisiones | 1 |
| `src/estrategias.py` | Líneas base reactivas: aleatoria, 100 % acciones, 60/40, 1/N, compra en caídas y momentum | 1, 2 |
| `src/capa_riesgo.py` | Capa reactiva con prioridad que corrige la propuesta del agente (R1-R4) | 2 |
| `src/herramientas.py` | Indicadores calculados en código, con su *schema* para el LLM y la anonimización (activos A-F) | 6 |
| `src/agente_llm.py` | Bucle ReAct programado a mano: validación, llamadas repetidas, límite de pasos y traza | 6 |
| `src/comite.py` | Analistas especializados, performativas, monitor del protocolo y 3 arbitrajes | 4, 5, 7 |
| `src/llm.py` | Cliente LLM intercambiable (API compatible con OpenAI) con caché, y un LLM simulado para pruebas | 6 |
| `src/metricas.py` | TIR, volatilidad, Sharpe, caída máxima, recuperación, rotación y crisis | — |
| `experimentos/ejecutar.py` | Monta y ejecuta los 4 experimentos; guarda tablas, gráficas y trazas | — |
| `experimentos/probar_llm.py` | Prueba de conexión: una decisión completa del agente | — |

## Estructura del repositorio

```
src/              código del sistema (tabla anterior)
experimentos/     ejecución de los experimentos y prueba de conexión
datos/            datos ya descargados (ETFs de Yahoo Finance y Shiller), listos para usar
resultados/
  cache_llm.sqlite                 todas las respuestas del LLM (permite reproducir sin clave)
  etfs_gemini-3.1-flash-lite/      tablas.md, CSV, gráficas y trazas/ (cada decisión con su justificación)
informe/          informe (PDF y Markdown) y dos conversaciones reales de ejemplo
comprobaciones/   scripts de verificación de cada parte (ver abajo)
tests/            prueba de humo con un mercado inventado
```

## Cómo reproducir

Requiere Python 3.10 o superior.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (en Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

### a) Reproducir los resultados del informe (sin clave de API y sin coste)

Los datos y todas las respuestas del LLM ya están en el repositorio, así que basta con:

```bash
python -m experimentos.ejecutar --exp 1 2 3 4 --modelo gemini-3.1-flash-lite --paralelo 6
```

Todas las respuestas salen de la caché (`resultados/cache_llm.sqlite`): tarda unos minutos y regenera exactamente las tablas y gráficas de `resultados/etfs_gemini-3.1-flash-lite/`.

### b) Pruebas rápidas sin LLM ni red

```bash
python -m tests.test_humo                                        # mercado inventado
python -m experimentos.ejecutar --exp 1 2 3 4 --modelo simulado --reps 1
```

El LLM simulado imita un modelo con *tool calling* (y comete errores a propósito) solo para comprobar que todo el sistema funciona; sus resultados no significan nada. Se guardan en `resultados/etfs_simulado/`.

### c) Repetir los experimentos con otro modelo

Sirve cualquier modelo con *tool calling* y una API compatible con OpenAI (`/chat/completions`): OpenAI, Gemini, Mistral, Groq, Ollama en local…

1. Copia `.env.example` como `.env` y rellena la URL, la clave y el modelo. **No subas nunca el `.env` a GitHub** (ya está en `.gitignore`).
2. Comprueba la conexión con una decisión completa:
   ```bash
   python -m experimentos.probar_llm
   ```
3. Lanza los experimentos (empieza por el 1; el 2 reutiliza sus decisiones sin coste):
   ```bash
   python -m experimentos.ejecutar --exp 1 2 3 4 --paralelo 6
   ```

Los resultados van a una carpeta propia, `resultados/etfs_<modelo>/`, así que no se mezclan con los del informe; la caché distingue las respuestas por modelo. Como referencia, el estudio completo son unas 1.260 decisiones (2,8 millones de tokens), que con Gemini 3.1 Flash-Lite costaron 0,88 € y unos 40 minutos. Para una prueba más barata, usa `--exp 1 --reps 1` (84 decisiones). Si tu proveedor limita las peticiones por segundo (capas gratuitas), ajusta `LLM_MAX_RPS` en el `.env`. Un modelo local con Ollama funciona, pero sin GPU dedicada tarda alrededor de un minuto por decisión.

Otras opciones: `--reps` (repeticiones, 3 por defecto), `--frecuencia` (meses entre decisiones, 3 por defecto) y `--fuente shiller`: fuente alternativa de datos sin Yahoo Finance, con 3 activos (S&P 500 con dividendos, bono teórico a 10 años y oro) desde 2000. Se usó solo para probar el código; los resultados del informe son todos con los 6 ETFs. Para volver a descargar los datos: `python -m src.datos --fuente etfs`.

## Experimentos

| # | Pregunta | Comparación |
|---|---|---|
| 1 | ¿Aporta valor razonar con un LLM? | Agente LLM + capa de riesgo frente a las 6 líneas base |
| 2 | ¿Frenar al LLM mejora o empeora el resultado? | Sin capa, capa sin límite de rotación, rotación ≤ 20 % y ≤ 10 % |
| 3 | ¿Compensa dividir el trabajo entre especialistas? | Agente único frente a comité con votación, confianza y Contract Net |
| 4 | ¿El LLM razona o recuerda el mercado? | Datos anonimizados frente a nombres y fechas reales |

## Resultados principales

Gemini 3.1 Flash-Lite, 2006-2026, decisiones cada 3 meses, media de 3 repeticiones. Todas las filas usan datos anonimizados, salvo la última.

| Configuración | TIR % | Sharpe | Caída máx. % |
|---|---|---|---|
| 100 % acciones EE. UU. | 12,52 | 0,72 | −50,8 |
| 60/40 | 8,76 | 0,88 | −28,7 |
| Agente LLM + capa de riesgo | 6,93 | 0,76 | −21,5 |
| Comité de 3 analistas, votación | 7,22 | 0,92 | −18,6 |
| Comité de 3 analistas, Contract Net | 7,67 | 0,65 | −28,2 |
| Agente LLM con fechas y nombres reales | 8,06 | 0,92 | −17,9 |

1. El agente LLM no supera a las reglas simples en rentabilidad: controla mejor las caídas, pero es pro-cíclico y rota mucho.
2. El LLM nunca falla el formato, pero incumple la política del inversor en el 58 % de sus decisiones; la capa de riesgo lo corrige sin coste en rentabilidad.
3. El comité con votación da el mejor Sharpe; con Contract Net, la confianza no verificada del analista de tendencia lo empeora.
4. Con fechas reales el agente gana 1,1 puntos al año: señal de memorización. Hay que anonimizar.

Tablas completas en [`resultados/etfs_gemini-3.1-flash-lite/tablas.md`](resultados/etfs_gemini-3.1-flash-lite/tablas.md).

## Comprobaciones

La carpeta `comprobaciones/` contiene los scripts rápidos que se usaron durante el desarrollo para verificar cada parte (por ejemplo, que la TIR o las comisiones coinciden con un cálculo hecho a mano). Se escribieron con ayuda de un asistente de IA; se ejecutaron y se contrastaron sus resultados, pero su código no forma parte del sistema ni se revisó en detalle. Se ejecutan desde la carpeta principal, p. ej. `python -m comprobaciones.comprobar_parte3`. Las partes 8 y 9 leen sus respuestas de la caché si se indica el modelo: `python -m comprobaciones.comprobar_parte8 gemini-3.1-flash-lite`. También se puede ejecutar cada archivo con la interfaz de VSC.

## Simplificaciones

Sin impuestos ni impacto de las órdenes en el precio; precios en dólares (sin efecto divisa); el Sharpe se calcula sin tipo libre de riesgo; las señales de valoración (CAPE y tipo a 10 años) son de EE. UU. Detalles y justificación en el informe.