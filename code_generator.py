# =============================================================
# code_generator.py
# Responsabilidad: pedirle al LLM que genere código Python/pandas
# para responder la pregunta del usuario.
#
# Concepto clave: el "prompt de sistema" le explica al LLM
# exactamente qué debe hacer y en qué formato responder.
# =============================================================

from openai import OpenAI


# ── Prompt del sistema ──────────────────────────────────────
# Este prompt es el "cerebro de las instrucciones".
# Le decimos al LLM cómo comportarse y qué reglas seguir.
# Se mantiene corto a propósito: debe poder explicarse en el taller
# leyéndolo en voz alta en menos de un minuto.
SYSTEM_PROMPT = """Eres un experto analista de datos que escribe código Python con pandas.

Ya existe un DataFrame llamado 'df'. Solo puedes usar las columnas que te indiquen.

Reglas estrictas:
1. Usa solo las columnas listadas en el contexto (ninguna otra existe)
2. Guarda el resultado final en una variable llamada 'resultado'
3. No uses print(); no importes librerías (pandas ya está disponible como 'pd')
4. No abras archivos ni accedas a internet
5. No modifiques 'df' (crea copias o variables nuevas si lo necesitas)
6. Responde SOLO con código Python, sin explicaciones ni bloques markdown
7. Escribe código pequeño y fácil de leer (pocas líneas)
8. Si la pregunta no se puede responder con estas columnas, asigna a 'resultado'
   el texto: "No puedo responder esto con las columnas disponibles."
"""


def generate_code(
    question: str,
    df_info: dict,
    client: OpenAI,
    model: str = "gpt-4o-mini",
    memory: list = None,
) -> str:
    """
    Usa el LLM para generar código pandas que responde la pregunta.

    El truco está en el prompt: le damos al LLM el schema completo
    del DataFrame para que sepa exactamente con qué columnas trabajar,
    y opcionalmente las últimas interacciones para preguntas de seguimiento.

    Args:
        question: Pregunta del usuario en lenguaje natural
        df_info:  Schema del DataFrame (columnas, tipos, muestra, filas)
        client:   Cliente de OpenAI
        model:    Nombre del modelo a usar
        memory:   Últimas interacciones (lista de dicts con question/answer)

    Returns:
        Código Python como string, listo para ejecutarse
    """

    memoria_texto = ""
    if memory:
        lineas = [f'- "{m["question"]}" → {m["answer"]}' for m in memory]
        memoria_texto = "Preguntas anteriores (para dar contexto a preguntas de seguimiento):\n" + "\n".join(lineas)

    # ── Prompt del usuario ──────────────────────────────────
    # Combinamos la info del DataFrame con la pregunta concreta.
    user_prompt = f"""
Columnas y tipos:
{df_info['tipos']}

Filas totales: {df_info['forma']}

Muestra de datos (primeras 3 filas):
{df_info['muestra']}

{memoria_texto}

Pregunta a responder: "{question}"

Genera el código Python necesario. Recuerda: el resultado final en 'resultado'.
"""

    # ── Llamada al LLM ──────────────────────────────────────
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0,  # 0 = más determinista, ideal para código
    )

    code = response.choices[0].message.content

    if not code or not code.strip():
        raise ValueError("El modelo devolvió una respuesta vacía al generar el código.")

    # Limpiar posibles bloques de markdown que el LLM añada
    # aunque le digamos que no, a veces los pone igual
    code = code.replace("```python", "").replace("```", "").strip()

    return code
