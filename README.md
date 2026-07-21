# 🔮 Astra — Oráculo de Datos

> Un agente de IA sencillo que analiza un CSV usando lenguaje natural. Le haces una pregunta, genera código pandas, lo ejecuta de verdad y te explica el resultado.

Proyecto demo del taller **"From Prompts to Agents: Intelligent Systems with Python"**.

---

## ¿Qué es un Agente de IA?

Un **agente de IA** es un sistema que puede percibir su entorno, razonar sobre él y tomar acciones para lograr un objetivo — sin que nadie le diga exactamente cómo hacerlo paso a paso.

A diferencia de un prompt suelto (que solo genera texto y puede inventar datos), un agente **usa una herramienta real** para obtener un resultado verificable, y luego explica ese resultado.

### Los 4 componentes de un agente

| Componente | Función |
|---|---|
| 👁 **Percepción** | Recibe la pregunta del usuario y el contexto del dataset |
| 🧠 **Razonamiento** | Un modelo de lenguaje (LLM) decide qué código escribir |
| 🛠 **Herramienta** | Python ejecuta ese código sobre el DataFrame real |
| 💬 **Respuesta** | El LLM convierte el resultado técnico en una explicación clara (JSON) |

### El ciclo completo

```mermaid
flowchart TD
    A[Pregunta] --> B[Contexto del CSV]
    B --> C[LLM genera código pandas]
    C --> D[Python ejecuta]
    D --> E[Resultado real]
    E --> F[LLM explica en JSON]
    F --> H[Verifica consistencia]
    H --> G[Respuesta y memoria]
```

Astra imprime cada una de estas etapas en consola, para que durante el taller se vea exactamente qué está haciendo el agente en cada paso.

---

## ¿Qué es Astra?

**Astra** es un agente analista de datos construido en Python puro (sin frameworks de agentes). Su misión es responder preguntas sobre un dataset en lenguaje natural, sin que el usuario tenga que escribir código.

### Ejemplo real

```
Tu pregunta: ¿Qué región tuvo el mayor volumen de ventas?

📝 Código generado:
    ventas_por_region = df.groupby('region')['ventas'].sum()
    resultado = ventas_por_region.sort_values(ascending=False)

📈 Resultado:
    Norte     3715.0
    Sur       3085.0
    Oriente   2495.0
    Centro    2145.0

🌟 Respuesta de Astra:
    Valor: 3715.0
    La región con mayor volumen de ventas fue Norte con $3,715.
    💡 Hay una diferencia de $1,570 con la región de menor desempeño (Centro).

✅ La explicación coincide con el resultado calculado.
```

---

## Arquitectura del proyecto

```
astra/
├── main.py              # Punto de entrada, configuración e interfaz interactiva
├── astra_agent.py        # Clase principal que orquesta el flujo y la memoria
├── data_loader.py        # Carga el dataset y extrae su schema
├── code_generator.py     # Usa el LLM para generar código pandas
├── code_executor.py       # Ejecuta el código en un namespace controlado
├── explainer.py           # Convierte el resultado en lenguaje natural
├── dataset.csv            # Dataset de ejemplo (ventas por producto)
├── requirements.txt       # Dependencias (solo 2)
├── test_astra.py          # Pruebas básicas, sin llamar a ningún modelo
├── WORKSHOP.md            # Guía del taller: de prompt a agente, paso a paso
└── README.md
```

Cada archivo tiene una sola responsabilidad. El agente es fácil de leer, modificar y extender.

---

## Tecnologías

- **Python 3.9+**
- **pandas** — análisis y manipulación de datos
- **openai** — cliente para conectarse al LLM (compatible con Ollama)
- **Ollama** — corre modelos de lenguaje localmente, sin API key

Sin LangChain, sin bases de datos, sin Docker, sin interfaz web. Solo Python.

---

## Instalación y uso (con Ollama)

### 1. Clona el repositorio e instala dependencias

```bash
git clone https://github.com/marisbotero/astra.git
cd astra

python -m venv .venv
source .venv/bin/activate      # Mac/Linux
.venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 2. Instala Ollama y descarga un modelo

Descarga Ollama desde [https://ollama.com](https://ollama.com) y luego:

```bash
ollama pull gemma2:2b       # liviano (~1.5 GB), ideal para empezar
ollama pull llama3.1:8b     # mejor calidad (~5 GB)
```

### 3. Corre Astra

```bash
# Terminal 1 — servidor de Ollama
ollama serve

# Terminal 2 — el agente
python main.py
```

La configuración vive en tres constantes al inicio de `main.py`:

```python
USE_OLLAMA   = True
MODEL        = "gemma2:2b"
DATASET_PATH = "dataset.csv"
```

---

## Uso opcional con OpenAI

Si prefieres usar la nube en vez de Ollama:

```python
# En main.py
USE_OLLAMA = False
MODEL      = "gpt-4o-mini"
```

```bash
export OPENAI_API_KEY="sk-..."
python main.py
```

---

## Preguntas de ejemplo

Basadas en las columnas reales de `dataset.csv` (`fecha, producto, categoria, ventas, cantidad, region, vendedor`):

```
¿Cuál es el total de ventas por categoría?                → suma por categoría
¿Cuál fue la venta individual más alta registrada?         → máximo
¿Cuál es el promedio de ventas por transacción?            → promedio
¿Qué ventas se hicieron en la región Norte?                → filtro
¿Qué región vendió más, Norte o Sur?                        → comparación
¿Qué vendedor tiene más ventas totales?                     → ranking
```

### Ejemplo de memoria (pregunta de seguimiento)

```
Tu pregunta: ¿Qué región tuvo más ventas?
🌟 Astra responde: La región Norte, con $3,715 en total.

Tu pregunta: ¿Y cuál quedó en segundo lugar?
🌟 Astra responde: La región Sur, con $3,085.
```

Astra recuerda las **últimas 3 interacciones** y las incluye como contexto al generar el siguiente código, para que preguntas como "¿y cuál...?" funcionen.

---

## Formato de salida estructurado (JSON)

La explicación final no es texto libre: Astra le pide al modelo un JSON con 3 claves (`valor`, `explicacion`, `insight`), para que la respuesta sea parseable por otro sistema, no solo legible por un humano.

```python
SYSTEM_PROMPT_EXPLICADOR = """... Responde ÚNICAMENTE con un objeto JSON con:
- "valor": el valor exacto del resultado
- "explicacion": 1-2 oraciones claras en español
- "insight": una conclusión útil y corta
"""
```

Los modelos reales (sobre todo los locales pequeños) no siempre siguen el formato al pie de la letra: pueden envolver el JSON en un bloque de código markdown, o usar un nombre de clave ligeramente distinto (por ejemplo `explanacion` en vez de `explicacion`). `parse_llm_json()` en `explainer.py` tolera ambos casos, y si el texto no es JSON válido en absoluto, lo usa igual como explicación en vez de perder la respuesta.

## Evaluación de consistencia

Después de explicar, Astra da un paso más: compara el valor que el modelo mencionó en su explicación contra el valor que **realmente calculó pandas** (`check_consistency()` en `explainer.py`). Es una heurística simple — compara números, no significado — pero alcanza para detectar el caso real que vimos durante las pruebas: un modelo pequeño que describe una región distinta a la que el cálculo real señala como líder.

```
6️⃣  Verificando consistencia...
   ⚠️  Astra no encontró el valor calculado dentro de su propia explicación.
      Tómalo con cautela.
```

Esto **no reemplaza una evaluación real** (no hay métricas, ni comparación entre corridas, ni un dataset de referencia) — es un chequeo mínimo para que el estudiante vea, en vivo, que "el modelo respondió" no es lo mismo que "el modelo respondió bien".

---

## Comandos de la consola

```
/clear  Limpia la memoria de la conversación
/exit   Sale del programa
```

Una pregunta que falla (columna inexistente, error de sintaxis del modelo, etc.) **no cierra el programa** — Astra muestra un mensaje breve y sigue esperando la siguiente pregunta.

---

## Seguridad al ejecutar código generado por IA

Astra ejecuta el código del LLM con dos capas simples, pensadas **solo para esta demo educativa**:

1. Un chequeo de texto que rechaza el código si menciona palabras evidentemente peligrosas: `import`, `open`, `exec`, `eval`, `os`, `sys`, `subprocess`, `requests`, `socket`, `__import__`.
2. Un namespace controlado: el código solo tiene acceso a `df` (una copia, nunca el original) y a `pd`, con un conjunto mínimo de builtins.

```python
namespace_seguro = {
    "df": df.copy(),
    "pd": pd,
    "__builtins__": {"len": len, "sum": sum, "min": min, ...}
}
exec(codigo_generado, namespace_seguro)
```

**Esto no es un sandbox real.** Es suficiente para bloquear los errores más obvios en una demo de taller, pero **no debe usarse así en producción**. Un sistema real necesita aislamiento de verdad (Docker, una VM, un servicio tipo E2B, etc.), porque un chequeo de palabras siempre se puede evadir.

---

## Cómo modificar el dataset

`dataset.csv` es un CSV normal con encabezado. Para usar el tuyo:

1. Reemplaza `dataset.csv` (o cambia `DATASET_PATH` en `main.py`).
2. Astra detecta automáticamente las columnas y tipos — no hay nada más que configurar.
3. Ajusta las preguntas de ejemplo que le hagas según las columnas reales de tu archivo.

---

## Limitaciones

- El namespace controlado bloquea lo obvio, no es un sandbox de producción (ver arriba).
- La memoria es una lista en RAM: se pierde al cerrar el programa (no hay persistencia ni base de datos).
- Modelos locales pequeños (`gemma2:2b`) pueden cometer errores de razonamiento al explicar el resultado, aunque el cálculo de pandas sea correcto — es un buen ejemplo para discutir en el taller.

---

## Licencia

MIT — libre para usar, modificar y compartir.
