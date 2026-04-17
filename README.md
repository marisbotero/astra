# 🔮 Astra — Oráculo de Datos

> Un agente de IA que analiza datasets usando lenguaje natural. Le haces una pregunta, él genera el código, lo ejecuta y te explica el resultado.

---

## ¿Qué es un Agente de IA?

Un **agente de IA** es un sistema que puede percibir su entorno, razonar sobre él y tomar acciones para lograr un objetivo — sin que nadie le diga exactamente cómo hacerlo paso a paso.

A diferencia de una búsqueda tradicional (que solo encuentra palabras), un agente **entiende la intención** detrás de una pregunta y decide por sí mismo qué hacer para responderla.

### Los 4 componentes de un agente

| Componente | Función |
|---|---|
| 👁 **Percepción** | Recibe la pregunta del usuario y los datos disponibles |
| 🧠 **Razonamiento** | Un modelo de lenguaje (LLM) decide qué análisis hacer |
| 🛠 **Herramientas** | Ejecuta código Python real sobre los datos |
| 💬 **Respuesta** | Convierte el resultado técnico en lenguaje natural claro |

### El ciclo completo

```
Usuario pregunta
      ↓
LLM entiende la intención
      ↓
LLM genera código Python/pandas
      ↓
El código se ejecuta sobre los datos reales
      ↓
LLM convierte el resultado en una explicación clara
      ↓
Usuario recibe el insight
```

---

## ¿Qué es Astra?

**Astra** es un agente analista de datos construido en Python. Su misión es responder preguntas sobre un dataset en lenguaje natural, sin que el usuario tenga que saber escribir código.

### Ejemplo real

```
👤 Usuario: ¿Qué región tuvo el mayor volumen de ventas?

⚙️  Código generado:
    ventas_por_region = df.groupby('region')['ventas'].sum()
    resultado = ventas_por_region.sort_values(ascending=False)

📊 Resultado:
    Norte     3715.0
    Sur       3085.0
    Oriente   2495.0
    Centro    2145.0

🌟 Astra responde:
    La región con mayor volumen de ventas fue Norte con $3,715.
    Hay una diferencia de $1,570 entre la región líder y la de
    menor desempeño (Centro).
```

---

## Arquitectura del proyecto

```
astra/
├── main.py              # Punto de entrada e interfaz interactiva
├── astra_agent.py       # Clase principal que orquesta el flujo
├── data_loader.py       # Carga el dataset y extrae su schema
├── code_generator.py    # Usa el LLM para generar código pandas
├── code_executor.py     # Ejecuta el código de forma segura
├── explainer.py         # Convierte el resultado en lenguaje natural
├── dataset.csv          # Dataset de ejemplo (ventas por producto)
└── requirements.txt     # Dependencias
```

Cada archivo tiene una sola responsabilidad. El agente es fácil de leer, modificar y extender.

---

## Tecnologías

- **Python 3.8+**
- **pandas** — análisis y manipulación de datos
- **openai** — cliente para conectarse al LLM (compatible con Ollama)
- **Ollama** — corre modelos de lenguaje localmente, sin API key

---

## Instalación y uso

### 1. Clona el repositorio

```bash
git clone https://github.com/marisbotero/astra.git
cd astra
```

### 2. Crea un entorno virtual e instala dependencias

```bash
python -m venv .venv
source .venv/bin/activate      # Mac/Linux
.venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 3. Instala Ollama y descarga un modelo

Descarga Ollama desde [https://ollama.com](https://ollama.com) y luego:

```bash
ollama pull gemma2:2b       # liviano (~1.5 GB), ideal para empezar
ollama pull llama3.1:8b     # mejor calidad (~5 GB)
```

### 4. Configura el modelo en `main.py`

```python
USE_OLLAMA = True           # True = local sin API key
MODEL      = "gemma2:2b"    # el modelo que descargaste
```

### 5. Corre Astra

```bash
# Terminal 1 — servidor de Ollama
ollama serve

# Terminal 2 — el agente
python main.py
```

### ¿Tienes API key de OpenAI?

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

```
¿Cuál es el producto que más ventas generó en total?
¿Qué región tuvo el mayor volumen de ventas?
¿En qué mes se vendió más: enero, febrero o marzo?
¿Quién es el vendedor con más ventas totales?
¿Cuál es el producto más vendido en la categoría Muebles?
¿Qué vendedor domina en la región Norte?
```

---

## Seguridad al ejecutar código generado por IA

Astra ejecuta el código del LLM dentro de un **namespace controlado**: solo tiene acceso a `pandas` y al DataFrame. No puede acceder al sistema operativo, la red ni los archivos del usuario.

```python
namespace_seguro = {
    "df": df,          # solo el DataFrame
    "pd": pd,          # solo pandas
    "__builtins__": { "len", "sum", "min", "max" }  # nada más
}
exec(codigo_generado, namespace_seguro)
```

Para producción real se recomienda un sandbox aislado (Docker, E2B, etc.).

---

## Licencia

MIT — libre para usar, modificar y compartir.
