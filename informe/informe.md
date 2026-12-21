# Comité de inversión multiagente con LLMs: arquitectura híbrida para la gestión de carteras indexadas

**SVRAI · MULCIA · Universidad de Sevilla · 2026-27**
Autor: Jianwu Hu · Código: [github.com/jiahu04/svrai-comite-inversion](https://github.com/jiahu04/svrai-comite-inversion)

## 1. Objetivo

Diseñar y evaluar agentes que gestionan mes a mes la cartera de un inversor que aporta dinero periódicamente, y medir si una arquitectura de agentes basados en LLM aporta valor frente a estrategias clásicas sin LLM. Siguiendo las directrices del trabajo, la aportación no está en la llamada al modelo sino en tres decisiones de diseño, cada una ligada a un tema del curso:

1. Un **agente ReAct con herramientas** (Tema 6) cuyas observaciones se calculan en código.
2. Una **arquitectura híbrida** (Tema 2): una capa reactiva con prioridad que corrige las propuestas del LLM.
3. Un **comité multiagente** (Temas 4, 5 y 7) que se coordina por mensajes con performativas y arbitra con tres mecanismos distintos.

Cada decisión se somete a un experimento con una línea base o una configuración alternativa.

## 2. Entorno de simulación

**Problema.** Cada mes llega una aportación de 500 € (10.000 € iniciales) y el agente decide qué porcentaje de la cartera va a cada uno de seis activos. El entorno invierte primero el dinero nuevo en los activos que están por debajo del objetivo. Solo vende si, aun así, algún activo queda a más de 5 puntos de su peso objetivo (rebalanceo por bandas, como haría un inversor real: no compensa operar por un 61/39 frente a un 60/40). En la cartera 60/40 de 2006 a 2026, la banda reduce los meses con ventas de 191 a 6 y las comisiones de 623 € a 285 €, y sube el valor final de 395.169 € a 401.381 €: además de ahorrar comisiones, deja correr al activo que sube mientras la desviación sea pequeña. El dinero nuevo se dirige a los activos por debajo de su objetivo, en proporción a lo que les falta. Cada euro comprado o vendido paga una comisión del 0,1 %.

**Activos.** Seis ETFs con precios ajustados por dividendos (rentabilidad total, neta de la comisión del fondo), descargados de Yahoo Finance: acciones de EE. UU. (SPY), de otros países desarrollados (EFA), emergentes (EEM), bonos del Tesoro a 7-10 años (IEF), oro (GLD) y liquidez (letras a 1-3 años, SHY). Se añaden dos señales del dataset de Robert Shiller: el PER ajustado al ciclo (CAPE) y el tipo del bono a 10 años, expresadas como percentil de cada mes frente a toda su historia anterior desde el siglo XIX (sin mirar el futuro). El periodo simulado es **2006-2026**, porque GLD empieza a finales de 2004 y los indicadores necesitan un año de historia. Incluye la crisis financiera de 2008, el COVID en 2020 y la caída conjunta de acciones y bonos de 2022, pero no la de 2000.

**Descripción PEAS (Tema 1).**

| | |
|---|---|
| **Rendimiento** | TIR del inversor, caída máxima, ratio de Sharpe, rotación y comisiones |
| **Entorno** | Parcialmente observable (solo el pasado), estocástico, secuencial y dinámico; un solo agente que no influye en los precios |
| **Actuadores** | Pesos objetivo de la cartera |
| **Sensores** | Rentabilidades e indicadores calculados sobre los meses anteriores |

El entorno es **secuencial**: lo que se compra hoy condiciona la rentabilidad y la rotación futuras. Es **estocástico y no tiene un modelo conocido**: no se puede escribir *P(s′ | s, a)* como en el MDP del Tema 3, que es justo lo que motiva comparar reglas, un LLM y un comité en lugar de "resolver" el problema.

**Contaminación por memoria.** Un LLM se ha entrenado con información de internet y puede "recordar" qué pasó en el mercado. Por defecto el agente no ve fechas ni nombres: los activos se llaman A-F con una descripción genérica ("renta variable de mercados emergentes") y la valoración y los tipos se dan como percentiles frente a su propia historia. El experimento 4 mide el efecto de quitar esa anonimización.

**Simplificaciones.** Sin impuestos, sin efecto divisa (todo en dólares) y sin impacto de las órdenes en el precio. El Sharpe se calcula sin tipo libre de riesgo, igual para todas las estrategias. Las señales de valoración son de EE. UU.

## 3. Arquitectura de agentes

### 3.1 Líneas base reactivas (Temas 1 y 2)

Son agentes reactivos simples: una regla condición-acción sobre la percepción del mes, sin memoria ni planificación.

| Línea base | Regla | Qué representa |
|---|---|---|
| Aleatoria | Reparto al azar en cada decisión (3 semillas) | El mínimo que debe superarse |
| 100 % acciones EE. UU. | Todo en SPY, sin tocarlo | El inversor pasivo; históricamente el rival más difícil |
| 60/40 rebalanceada | 60 % SPY y 40 % IEF, reajustado al salir de la banda de ±5 puntos | El inversor prudente; compra en las caídas de forma mecánica |
| Equiponderada (1/N) | El mismo peso en los seis activos | Diversificación ingenua |
| Compra en caídas | 60/40 que sube la renta variable al 75 % o al 90 % si cae más de un 10 % o un 20 % | Aprovechar las caídas |
| Momentum | Partes iguales en los 3 activos que más han subido en 12 meses | Seguir la tendencia |

### 3.2 Agente LLM ReAct con herramientas (Tema 6)

El bucle Thought → Action → Observation está programado a mano (`src/agente_llm.py`), sin frameworks que lo oculten. Se usa *tool calling* en formato estándar, de modo que el modelo es intercambiable por configuración.

- **Herramientas** (`src/herramientas.py`): rentabilidad, volatilidad, caída desde máximos, tendencia, valoración y tipos de interés. Cada una tiene un *schema* que lee el LLM y una función que ejecuta nuestro código sobre la historia observada. Sin argumento de activo devuelven los seis, para ahorrar llamadas. **El LLM nunca calcula**: pide y nuestro código ejecuta, como en c6-LLM.jl.
- **Acción final estructurada**: `proponer_cartera(pesos, confianza, justificación)`. Una respuesta en texto libre no se acepta como decisión; se le recuerda el protocolo.
- **Punto de control** entre lo que pide el LLM y lo que se ejecuta: validación de argumentos, errores devueltos como observación para que se corrija, detección de llamadas repetidas, máximo de 6 pasos y traza con llamadas, tokens, errores y tiempo.
- **Memoria**: la propuesta anterior se recuerda en el mensaje de cada decisión.

La correspondencia con BDI (Tema 6, sección 2.2) es directa: las observaciones de las herramientas son las creencias, el razonamiento del LLM es la deliberación y la propuesta es la intención. La diferencia es qué implementa la deliberación: lógica programada frente a texto generado, sin garantías.

**Validación de formato frente a validación de contenido.** El bucle solo comprueba que la propuesta *tiene la forma* correcta (números y letras de activo válidas), igual que `airetry!` en clase6.jl. Que los pesos sumen el 100 % o respeten límites no lo garantiza el LLM: lo garantiza la capa de riesgo. Es la distinción entre formato y veracidad del Tema 6.

### 3.3 Capa de riesgo reactiva con prioridad (Tema 2)

Como la capa reactiva del robot de rescate (clase2.jl), revisa la propuesta antes de ejecutarla y **la subsume** si incumple alguna regla:

- **R1 validez**: si la propuesta no es interpretable, se mantiene la cartera anterior.
- **R2 pesos**: sin pesos negativos (ni posiciones cortas ni apalancamiento) y sumando el 100 %.
- **R3 límites por tipo de activo**: renta variable entre el 30 % y el 90 %, renta fija ≤ 70 %, oro ≤ 15 %, liquidez ≤ 30 %.
- **R4 rotación máxima**: como mucho un 20 % de la cartera cambia de activo en un mes; el dinero de la aportación no cuenta. Un cambio mayor se hace por tramos: la capa recuerda el objetivo y cada mes avanza otro tramo hacia él, como una transición gradual de un gestor real.

Los límites se aplican al objetivo; por la banda de rebalanceo, la cartera real puede desviarse hasta 5 puntos de él. Con un agente de prueba que da bandazos y a veces devuelve propuestas inválidas, la capa reduce la rotación anual del 294 % al 59 % y las comisiones de 16.358 € a 3.438 €, y mantiene el oro por debajo del 20 % (sin capa llega al 100 %).

Justificación: el Tema 6 (sección 3.3) propone que el LLM decida *qué* hacer a alto nivel y que un componente clásico garantice las restricciones duras. La capa no intenta acertar con el mercado; garantiza que una alucinación no se traduzca en una cartera imposible o en bandazos que solo generan comisiones.

Una decisión de diseño importante: **las entradas del LLM no dependen de la capa**. El agente no ve la cartera corregida, solo los datos y su propia propuesta anterior. Así, en el experimento 2 las cuatro configuraciones reciben exactamente las mismas decisiones del LLM y la comparación aísla el efecto de la capa.

### 3.4 Comité multiagente (Temas 4, 5 y 7)

Tres analistas LLM especializados, cada uno con su prompt y **solo sus herramientas** (como los especialistas de c6-LLM.jl): **tendencia** (rentabilidad y tendencia), **riesgo** (volatilidad y caídas) y **valoración** (CAPE y tipos). Cada uno propone un reparto completo y declara su confianza.

**Protocolo con performativas** (Tema 4). El gestor envía `cfp` a cada analista; cada uno responde `propose` (reparto, confianza y argumento) o `failure` si no llegó a una propuesta válida; el gestor contesta `accept_proposal` o `reject_proposal`. El protocolo está escrito como dato (una máquina de estados) y un **monitor de conformidad** clasifica cada conversación en conforme, incompleta o violación, como en c4-comunicacion.jl.

**Arbitraje**, la pregunta de "quién decide" del Tema 7:

| Mecanismo | Regla | Analogía |
|---|---|---|
| Votación | Mediana por activo de las tres propuestas | Un analista, un voto |
| Confianza | Media ponderada por la confianza declarada | Pesar cada opinión por su seguridad |
| Contract Net | Se adjudica la decisión entera a la propuesta con más confianza | La confianza hace de puja (Tema 4) |

Igual que en Contract Net, **el protocolo no verifica que la confianza declarada sea honesta**: un analista sistemáticamente sobreconfiado ganaría todas las adjudicaciones. Detectarlo exigiría una capa de reputación (Tema 4), que queda como trabajo futuro.

Los analistas no ven la decisión del gestor, así que sus propuestas son idénticas con los tres arbitrajes: el experimento 3 compara solo el mecanismo de arbitraje, y el comportamiento colectivo (Tema 5) surge de combinar opiniones independientes.

## 4. Plan experimental

Todos los agentes, líneas base y LLM, deciden **cada 3 meses**: así contenemos el coste y la comparación sigue siendo justa. Cada configuración con LLM se repite **3 veces** con temperatura 0,3, porque el modelo no responde siempre igual; se informa de la media ± desviación. Todas las respuestas del LLM se guardan en caché.

**Modelo.** Gemini 3.1 Flash-Lite (Google AI Studio, API compatible con OpenAI), temperatura 0,3. Todo el estudio (unas 1.260 decisiones y 2,8 millones de tokens) costó **0,88 €** y unos 40 minutos. Se probó antes un modelo local (Qwen 2.5 7B con Ollama en un portátil sin GPU dedicada): tardaba unos 60 s por decisión, unas 21 horas para el estudio completo, y se descartó. Las respuestas se guardan en caché (`resultados/cache_llm.sqlite`), que se incluye en el repositorio: repetir los experimentos reproduce exactamente las cifras sin clave ni coste.

**Cambios respecto a la propuesta.** Se mantienen la arquitectura y los cuatro experimentos. Hay cuatro cambios:

- El modelo de la universidad (Llamus) no estuvo disponible, así que se usó **Gemini 3.1 Flash-Lite**.
- Las performativas del comité siguen el patrón FIPA de Contract Net: `cfp`, `propose`, `failure`, `accept_proposal` y `reject_proposal`, en lugar de `propose`, `inform` y `reject`. Ese patrón añade la convocatoria y el caso de fallo.
- **Todos los agentes deciden cada trimestre**, para contener el coste.
- Se añadieron dos elementos de realismo: el rebalanceo por bandas y la transición gradual de la regla R4.

**Métricas.** TIR (rentabilidad del inversor teniendo en cuenta cuándo entró cada aportación), valor final, rentabilidad anual ponderada en el tiempo, volatilidad, Sharpe (ganancia en relación al riesgo), caída máxima y meses de recuperación, peso medio en renta variable, número de activos usados, rotación anual y comisiones. De los agentes: meses corregidos por la capa, llamadas al LLM y tokens por decisión, errores de formato, mensajes por decisión, conversaciones conformes y desacuerdo entre analistas. También la rentabilidad en cada crisis: 2008, 2020 y 2022.

## 5. Resultados

Tablas completas en `resultados/etfs_gemini-3.1-flash-lite/tablas.md`; las configuraciones con LLM muestran media ± desviación de 3 repeticiones y las figuras, la primera repetición. Ejemplos de conversaciones reales en `informe/ejemplo_conversacion_2009-03.txt` y `informe/ejemplo_comite.txt`.

### 5.1 Experimento 1: ¿aporta valor razonar con un LLM?

| Estrategia | TIR % | Valor final € | Sharpe | Caída máx. % | Recup. (meses) | % renta var. | Rotación %/año | Comisiones € |
|---|---|---|---|---|---|---|---|---|
| Aleatoria | 6,49 ± 0,46 | 298.224 | 0,63 | −33,4 | 37 | 49 | 182 | 8.892 |
| 100 % acciones EE. UU. | **12,52** | **669.496** | 0,72 | −50,8 | 52 | 100 | 0 | 136 |
| 60/40 | 8,76 | 401.381 | **0,88** | −28,7 | 35 | 61 | 2 | 285 |
| Equiponderada (1/N) | 6,75 | 308.044 | 0,71 | −25,4 | 30 | 51 | 1 | 190 |
| Compra en caídas | 9,61 | 450.001 | 0,81 | −40,2 | 37 | 66 | 14 | 936 |
| Momentum | 6,69 | 305.719 | 0,63 | −27,1 | 77 | 59 | 89 | 4.673 |
| **Agente LLM + capa** | 6,93 ± 0,38 | 315.721 | 0,76 ± 0,05 | **−21,5** | **29** | 56 | 60 | 3.157 |

![Experimento 1](../resultados/etfs_gemini-3.1-flash-lite/exp1_evolucion.png)

- **No supera a las reglas simples en rentabilidad.** El agente queda por encima de la aleatoria, 1/N y momentum (diferencias dentro del ruido entre repeticiones), pero claramente por debajo de la 60/40: 86.000 € menos con las mismas aportaciones.
- **Su aportación es el control del riesgo:** la menor caída máxima (−21,5 %) y la recuperación más rápida (29 meses) de todas las estrategias. Su Sharpe (0,76) supera al de 100 % acciones y 1/N, pero no al de la 60/40.
- **Es pro-cíclico.** La figura muestra que baja la renta variable al mínimo permitido (30 %) *después* de cada caída (2008-09, 2011, 2015-16, 2020, 2022) y la sube tras las subidas: vende barato y compra caro, lo contrario de *compra en caídas*, la mejor regla con riesgo moderado.
- **Rota mucho:** 60 % anual y 11 veces más comisiones que la 60/40. 

### 5.2 Experimento 2: ¿frenar al LLM mejora o empeora?

| Configuración (mismas decisiones del LLM) | TIR % | Sharpe | Caída máx. % | Rotación %/año | Comisiones € | Meses corregidos |
|---|---|---|---|---|---|---|
| Sin capa de riesgo | 6,76 ± 0,31 | 0,77 | **−16,0** | 70 | 3.542 | — |
| Capa sin límite de rotación | 6,86 ± 0,38 | 0,75 | −21,7 | 62 | 3.178 | 49 |
| Capa, rotación ≤ 20 % | 6,93 ± 0,38 | 0,76 | −21,5 | 60 | 3.157 | 59 |
| Capa, rotación ≤ 10 % | 6,88 ± 0,40 | 0,75 | −21,3 | **54** | **2.846** | 115 |

- **El LLM incumple la política del inversor en más de la mitad de sus decisiones.** Sin rotación limitada, la capa solo actúa cuando el agente decide (entre decisiones se mantiene un objetivo ya corregido) y corrige 49 de las 84 decisiones (58 %). Como no hubo errores de formato, son correcciones de contenido: sobre todo el mínimo del 30 % en renta variable. Con límite de rotación, los meses corregidos suben porque se suman los tramos de R4. Sin capa, el agente llega al **0 % de acciones** en 2008-09 (ver `exp2_capa_riesgo.png`).
- **La capa no busca rentabilidad y no la cambia:** la TIR se mueve dentro del ruido. Sin capa la caída es menor porque el LLM sale del todo de la bolsa en 2008; con capa mantiene el 30 % que exige la política, y por eso cae algo más y recupera algo más.
- **Limitar la rotación reduce costes sin perder rentabilidad:** con un límite del 10 %, las comisiones bajan un 20 % respecto a no tener capa y la TIR no cambia. A cambio, los meses corregidos se duplican (115), porque los cambios grandes se ejecutan por tramos.
- R1 y R2 (propuestas ilegibles o pesos que no suman 100) no llegaron a hacer falta con este modelo, son un seguro.

### 5.3 Experimento 3: ¿compensa el comité?

| Configuración | TIR % | Sharpe | Caída máx. % | Rotación %/año | Llamadas LLM / decisión | Tokens / decisión |
|---|---|---|---|---|---|---|
| Agente LLM único | 6,93 ± 0,38 | 0,76 ± 0,05 | −21,5 | 60 | 2,4 | 3.069 |
| Comité (votación) | 7,22 ± 0,74 | **0,92 ± 0,05** | −18,6 | 56 | 6,0 | 5.080 |
| Comité (confianza) | 6,75 ± 0,54 | 0,86 ± 0,04 | **−18,1** | **38** | 6,0 | 5.080 |
| Comité (Contract Net) | **7,67 ± 0,24** | 0,65 ± 0,04 | −28,2 | 102 | 6,0 | 5.080 |

![Experimento 3](../resultados/etfs_gemini-3.1-flash-lite/exp3_comite.png)

- **El comité con votación obtiene el mejor Sharpe de todo el estudio (0,92)**, por encima del agente único (0,76) y de la 60/40 (0,88, dentro del margen de error), con menos caída que el agente único. Su rentabilidad, en cambio, sigue lejos de la 60/40.
- **Los especialistas discrepan de verdad:** un desacuerdo medio de 34 puntos de cartera. En marzo de 2009 el de tendencia proponía un 0 % de acciones, el de riesgo un 45 % y el de valoración un 75 % (`ejemplo_comite.txt`).
- **El mecanismo de arbitraje importa más que el propio comité.** Con las *mismas* propuestas, el Sharpe va de 0,65 a 0,92. Por otra parte, ponderar por confianza da la cartera más estable (38 % de rotación).
- **Contract Net muestra el problema de la confianza no verificada.** El analista de tendencia declara confianzas altas con regularidad y gana muchas adjudicaciones: la cartera pasa largos periodos al 85-90 % en acciones y luego cae al 40 %, con la mayor caída (−28,2 %) y un 102 % de rotación. En el ejemplo de noviembre de 2026 adjudica el 100 % a acciones con la bolsa en el percentil 99 de valoración, descartando al analista que lo advertía. Es la sobreconfianza que una capa de reputación debería corregir (Tema 4).

### 5.4 Experimento 4: ¿razona o recuerda?

| Configuración | TIR % | Sharpe | Caída máx. % | % renta var. | Crisis 2008 % | COVID 2020 % | 2022 % |
|---|---|---|---|---|---|---|---|
| Datos anonimizados | 6,93 ± 0,38 | 0,76 ± 0,05 | −21,5 | 55,9 | −12,6 | −2,8 | −14,8 |
| Datos reales (fechas y nombres) | **8,06 ± 0,15** | **0,92 ± 0,01** | **−17,9** | 57,3 | **−9,7** | **+0,6** | −14,1 |

![Experimento 4](../resultados/etfs_gemini-3.1-flash-lite/exp4_memorizacion.png)

- **Con fechas y nombres reales, el mismo agente gana 1,1 puntos de TIR al año** y mejora todas las métricas de riesgo, con prácticamente el mismo peso medio en renta variable. No asume más riesgo: **acierta mejor el momento**.
- Los aciertos coinciden con lo que "se sabe" a posteriori. Sube la renta variable en el rebote de 2009-10, se mantiene al 90 % en 2017-18 y vuelve rápido a la bolsa tras el COVID, cuando gana un +0,6 % frente al −2,8 % del anónimo. En 2022 apenas hay diferencia.
- **La variabilidad entre repeticiones cae a menos de la mitad** (±0,15 frente a ±0,38). Esto es coherente con un modelo que "recuerda" una respuesta en lugar de razonarla.
- En 2024-2026, cerca del final de sus datos de entrenamiento, el agente con fechas es *más* prudente que el anónimo y su ventaja deja de crecer: la memoria solo ayuda donde la hay.
- **Matiz:** en el modo real, las herramientas también dan el valor exacto del CAPE y del tipo de interés, no solo su percentil. Es poca información adicional, porque el percentil ya resume lo mismo, pero no se puede separar del todo del efecto de las fechas y los nombres.
- **Conclusión:** no se puede demostrar qué recuerda el modelo, pero todas las señales apuntan a contaminación por memorización. Un *backtest* de un LLM con fechas reales habría sobrestimado su rentabilidad en algo más de un punto anual. La anonimización es imprescindible.

## 6. Conclusiones

1. **El LLM no bate a las reglas simples en rentabilidad; su valor está en el riesgo.** Con datos anónimos, el agente obtiene la menor caída máxima del estudio, pero rinde 1,8 puntos anuales menos que la 60/40. La comparación con varias líneas base evita confundir "el agente gana dinero" (multiplica por 2,3 lo aportado) con "el agente aporta valor".
2. **Las garantías vienen de la arquitectura, no del LLM.** El modelo nunca falló en el formato, pero incumplió la política del inversor en el 58 % de sus decisiones. Ningún reintento lo habría detectado: lo corrige una capa reactiva con prioridad (Tema 2), sin coste en rentabilidad, y limitar la rotación recorta un 20 % las comisiones.
3. **El comité compensa en riesgo, y el arbitraje es la decisión clave.** Votar entre especialistas que discrepan da el mejor Sharpe del estudio a cambio de 2,5 veces más llamadas. Contract Net, sin verificar la confianza declarada, empeora al agente único: cumplir el protocolo (0 violaciones) no garantiza decisiones honestas, y para eso hace falta una capa de reputación.
4. **Evaluar un LLM con datos históricos reales es engañoso.** Dar fechas y nombres mejora la TIR en 1,1 puntos y reduce la variabilidad, señal de memorización. Cualquier evaluación de agentes LLM sobre el pasado debe anonimizar los datos.

**Limitaciones.** Un único camino histórico (2006-2026), dominado por la bolsa de EE. UU.; solo 3 repeticiones; un solo modelo de lenguaje, pequeño y barato; señales de valoración solo de EE. UU.; la anonimización no impide del todo reconocer episodios extremos como 2008 por la forma de los datos; y el CAPE de Shiller usa beneficios que se publican con algunos meses de retraso, un pequeño sesgo de anticipación común a todas las estrategias que lo usan.

**Trabajo futuro.** Una capa de reputación que ajuste la confianza de cada analista según sus aciertos pasados; un gestor LLM que arbitre leyendo los argumentos; comparar varios modelos; validar los resultados en otros periodos, como la crisis de 2000-2003 (el código ya incluye una fuente de datos de Shiller con tres activos desde 2000, usada solo para pruebas); y simular más caminos de mercado (*bootstrap* de rentabilidades) para tener más de un escenario.

## Referencias

- Russell, S. y Norvig, P. (2021). *Artificial Intelligence: A Modern Approach*, 4.ª ed.
- Yao, S. et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models*. ICLR.
- Rao, A. S. y Georgeff, M. P. (1995). *BDI Agents: From Theory to Practice*.
- Brooks, R. A. (1991). *Intelligence without representation*.
- Smith, R. G. (1980). *The Contract Net Protocol*.
- Wooldridge, M. (2009). *An Introduction to MultiAgent Systems*, 2.ª ed.
- Shiller, R. J. *Online Data* (S&P 500, dividendos, CAPE y tipos), Universidad de Yale.
- DeMiguel, V., Garlappi, L. y Uppal, R. (2009). *Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio Strategy?* Review of Financial Studies.