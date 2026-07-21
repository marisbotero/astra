# =============================================================
# explainer.py
# Responsabilidad: convertir el resultado técnico (un número,
# una tabla, etc.) en una explicación clara en lenguaje natural.
#
# Este es el paso final: transformar datos en insights.
# =============================================================

from openai import OpenAI
import pandas as pd


# ── Prompt del sistema para el explicador ───────────────────
SYSTEM_PROMPT_EXPLICADOR = """Eres Astra, un oráculo de datos amigable y claro.

Tu misión es explicar resultados de análisis de datos de forma:
- Clara y directa (sin tecnicismos innecesarios)
- En español
- Con el valor exacto del resultado incluido
- Con una conclusión o insight útil al final
- En máximo 3-4 oraciones

Nunca digas "según el análisis" ni "los datos muestran que".
Ve directo al punto con el valor y su significado.
"""


def explain_result(
    question: str,
    result: any,
    client: OpenAI,
    model: str = "gpt-4o-mini"
) -> str:
    """
    Convierte el resultado técnico del análisis en una explicación natural.

    Args:
        question: La pregunta original del usuario
        result:   El resultado del análisis (número, DataFrame, lista, etc.)
        client:   Cliente de OpenAI
        model:    Nombre del modelo a usar

    Returns:
        Explicación en lenguaje natural como string
    """

    # Convertir el resultado a texto legible
    # Si es un DataFrame, mostramos solo las primeras filas
    if isinstance(result, pd.DataFrame):
        result_texto = result.head(10).to_string()
    else:
        result_texto = str(result)

    # ── Prompt al LLM ───────────────────────────────────────
    user_prompt = f"""
El usuario preguntó: "{question}"

El resultado del análisis fue:
{result_texto}

Explica este resultado de forma clara y útil.
"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_EXPLICADOR},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0.5,  # Un poco más creativo para sonar natural
    )

    explanation = response.choices[0].message.content

    if not explanation or not explanation.strip():
        raise ValueError("El modelo devolvió una respuesta vacía al generar la explicación.")

    return explanation
