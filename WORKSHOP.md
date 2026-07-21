# 🔮 Taller: de un prompt a un agente

Esta guía muestra, en 6 etapas, cómo se llega de "solo preguntarle a un modelo" a Astra tal como está en este repositorio. Cada etapa agrega **una** pieza nueva.

---

## Etapa 1: prompt simple

Lo más directo: preguntarle al modelo y esperar que sepa la respuesta.

```python
response = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "¿Qué región tuvo más ventas?"}],
)
print(response.choices[0].message.content)
```

**Problema:** el modelo no tiene el dataset. Va a **inventar** una respuesta que suena bien pero no tiene ningún dato real detrás. Esto es lo que en el taller llamamos *alucinación*: el modelo predice texto plausible, no consulta nada.

---

## Etapa 2: contexto

Si le damos las columnas, los tipos y una muestra de filas, el modelo entiende con qué está trabajando — pero todavía solo genera **texto**, no un resultado verificable.

Esto es exactamente lo que hace `data_loader.get_dataframe_info()`:

```python
info = {
    "columnas": list(df.columns),
    "tipos": {col: str(dtype) for col, dtype in df.dtypes.items()},
    "forma": f"{df.shape[0]} filas x {df.shape[1]} columnas",
    "muestra": df.head(3).to_dict(orient="records"),
}
```

Con esto el modelo ya no inventa nombres de columnas, pero seguimos confiando ciegamente en su respuesta en texto.

---

## Etapa 3: acción

En vez de pedirle la respuesta final, le pedimos **código** que la calcule. Esta es la idea central de un agente: el modelo decide *qué acción tomar*, no cuál es el resultado.

Este es el prompt de `code_generator.py` (resumido):

```python
SYSTEM_PROMPT = """Eres un experto analista de datos que escribe código Python con pandas.
Ya existe un DataFrame llamado 'df'. Solo puedes usar las columnas que te indiquen.
Guarda el resultado final en una variable llamada 'resultado'.
..."""
```

El modelo responde con algo como:

```python
resultado = df.groupby('region')['ventas'].sum().sort_values(ascending=False)
```

Todavía no hemos ejecutado nada — solo tenemos texto que *parece* código.

---

## Etapa 4: herramienta

Aquí es donde el agente deja de ser "solo un prompt": ejecutamos ese código de verdad, sobre el DataFrame real, en `code_executor.py`.

```python
namespace_seguro = {"df": df.copy(), "pd": pd, "__builtins__": {...}}
exec(code, namespace_seguro)
resultado = namespace_seguro.get("resultado")
```

Ahora `resultado` es un valor real, calculado por pandas — no una suposición del modelo. Esta es la "herramienta" que el agente usa.

---

## Etapa 5: agente

Conectamos las tres piezas en un ciclo: pregunta → código → ejecución → **explicación**. Esto es lo que hace `AstraAgent.ask()`:

```python
code = generate_code(question, df_info, client, model)
resultado, error = execute_code(code, df)
explicacion = explain_result(question, resultado, client, model)
```

El modelo interviene dos veces (generar código, explicar el resultado), pero el número que se explica siempre viene de una ejecución real de Python. Esa separación — *decidir* vs. *calcular* — es lo que distingue a un agente de un simple prompt.

---

## Etapa 6: memoria

Para que Astra pueda responder "¿y en segundo lugar?", necesita recordar la pregunta e interacción anterior. Agregamos una memoria muy simple, en RAM, sin embeddings ni base de datos:

```python
self.memory = []

def _remember(self, question, result, answer):
    self.memory.append({"question": question, "result": result, "answer": answer})
    self.memory = self.memory[-MEMORY_LIMIT:]  # solo las últimas 3
```

Esas últimas interacciones se incluyen como texto plano en el prompt de `generate_code()`, para que el modelo tenga contexto de la conversación:

```python
Preguntas anteriores (para dar contexto a preguntas de seguimiento):
- "¿Qué región tuvo más ventas?" → La región Norte, con $3,715 en total.
```

Con esto, Astra ya es un agente completo: percibe (pregunta + contexto), razona (genera código), actúa (ejecuta), responde (explica) y recuerda (memoria).

---

## Ejercicios finales

1. **Crea una nueva pregunta** para `dataset.csv` que use una columna que aún no se haya usado en los ejemplos del README (por ejemplo, algo con `cantidad` o `vendedor`). Ejecútala y revisa el código que genera Astra.

2. **Mejora una regla del prompt** en `code_generator.py` (`SYSTEM_PROMPT`). Por ejemplo, agrega una regla que pida que los resultados numéricos se redondeen a 2 decimales, y comprueba cómo cambia el código generado.

3. **Cambia el límite de memoria.** En `astra_agent.py`, modifica la constante `MEMORY_LIMIT` (por ejemplo de `3` a `1`) y observa cómo Astra deja de recordar preguntas más antiguas al hacer una pregunta de seguimiento.
