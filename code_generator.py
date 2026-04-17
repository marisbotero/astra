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
SYSTEM_PROMPT = """Eres un experto analista de datos que escribe código Python con pandas.

Tu única tarea es generar código Python limpio y correcto para analizar un DataFrame.

Reglas estrictas:
1. Tienes disponible un DataFrame llamado 'df' con los datos
2. El resultado final SIEMPRE debe guardarse en una variable llamada 'resultado'
3. No uses print(), solo asigna el valor a 'resultado'
4. No importes librerías (pandas ya está disponible como 'pd')
5. Responde SOLO con el código, sin explicaciones ni bloques markdown
6. Si el resultado es un número, que sea un número. Si es una tabla, que sea un DataFrame.
"""


def generate_code(question: str, df_info: dict, client: OpenAI, model: str = "gpt-4o-mini") -> str:
    """
    Usa el LLM para generar código pandas que responde la pregunta.

    El truco está en el prompt: le damos al LLM el schema completo
    del DataFrame para que sepa exactamente con qué columnas trabajar.

    Args:
        question: Pregunta del usuario en lenguaje natural
        df_info:  Schema del DataFrame (columnas, tipos, muestra)
        client:   Cliente de OpenAI
        model:    Nombre del modelo a usar

    Returns:
        Código Python como string, listo para ejecutarse
    """

    # ── Prompt del usuario ──────────────────────────────────
    # Combinamos la info del DataFrame con la pregunta concreta.
    user_prompt = f"""
Tienes un DataFrame llamado 'df' con esta estructura:

Columnas y tipos:
{df_info['tipos']}

Muestra de datos (primeras 3 filas):
{df_info['muestra']}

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

    # Limpiar posibles bloques de markdown que el LLM añada
    # aunque le digamos que no, a veces los pone igual
    code = code.replace("```python", "").replace("```", "").strip()

    return code
