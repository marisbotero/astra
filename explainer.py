# =============================================================
# explainer.py
# Responsabilidad: convertir el resultado técnico (un número,
# una tabla, etc.) en una explicación clara en lenguaje natural,
# estructurada en JSON, y verificar que esa explicación sea
# consistente con el valor realmente calculado por pandas.
#
# Este es el paso final: transformar datos en insights confiables.
# =============================================================

import json
import re

from openai import OpenAI
import pandas as pd


# ── Prompt del sistema para el explicador ───────────────────
# Le pedimos JSON (no texto libre) para que la respuesta sea
# parseable por otros sistemas, no solo legible por humanos.
SYSTEM_PROMPT_EXPLICADOR = """Eres Astra, un oráculo de datos amigable y claro.

Responde ÚNICAMENTE con un objeto JSON (sin markdown, sin texto extra) con estas claves:
- "valor": el valor exacto del resultado
- "explicacion": 1-2 oraciones claras en español explicando el resultado
- "insight": una conclusión útil y corta

Nunca digas "según el análisis" ni "los datos muestran que".
"""

# Nombres de clave alternativos que un modelo puede usar en vez de los pedidos.
# Los modelos pequeños no siempre siguen el esquema al pie de la letra.
_CLAVES_VALOR = ["valor", "value"]
_CLAVES_EXPLICACION = ["explicacion", "explicación", "explanacion", "explanation"]
_CLAVES_INSIGHT = ["insight", "conclusion", "conclusión"]


def parse_llm_json(text: str, resultado_crudo: str) -> dict:
    """
    Convierte la respuesta del LLM en un dict con valor/explicacion/insight.

    Es tolerante a los errores típicos de un modelo real: bloques de
    markdown alrededor del JSON, o nombres de clave ligeramente distintos
    a los pedidos. Si el texto no es JSON válido, no se pierde la
    respuesta: se usa como 'explicacion' tal cual.

    Args:
        text:            Respuesta cruda del LLM
        resultado_crudo: El resultado real (como texto), para usarlo de
                          respaldo si el modelo no lo incluyó como 'valor'

    Returns:
        Dict con las claves "valor", "explicacion", "insight"
    """
    limpio = text.replace("```json", "").replace("```", "").strip()

    try:
        data = json.loads(limpio)
    except json.JSONDecodeError:
        return {"valor": resultado_crudo, "explicacion": text.strip(), "insight": ""}

    def _buscar(claves: list, default: str = "") -> str:
        for clave in claves:
            if data.get(clave):
                return str(data[clave])
        return default

    # Si ninguna clave conocida trae la explicación, usamos todo el JSON
    # como texto para no perder lo que el modelo quiso decir.
    respaldo_explicacion = " ".join(str(v) for v in data.values())

    return {
        "valor": _buscar(_CLAVES_VALOR, default=resultado_crudo),
        "explicacion": _buscar(_CLAVES_EXPLICACION, default=respaldo_explicacion),
        "insight": _buscar(_CLAVES_INSIGHT),
    }


def _valor_principal(resultado) -> str:
    """Extrae solo la fila/valor que responde la pregunta, no la tabla completa."""
    if isinstance(resultado, pd.DataFrame):
        if resultado.empty:
            return ""
        return resultado.iloc[0].to_string()
    if isinstance(resultado, pd.Series):
        if resultado.empty:
            return ""
        return f"{resultado.index[0]} {resultado.iloc[0]}"
    return str(resultado)


def check_consistency(resultado, parsed: dict) -> bool:
    """
    Verifica (de forma heurística) si la explicación del LLM menciona el
    valor que realmente calculó pandas.

    Esto NO es una evaluación exhaustiva: solo compara los números
    presentes en el valor principal del resultado contra los números
    mencionados en la respuesta del modelo. Sirve para detectar el caso
    real observado en la demo: un modelo pequeño que explica el resultado
    equivocado aunque el cálculo de pandas fue correcto.

    Args:
        resultado: El resultado real devuelto por code_executor
        parsed:    El dict ya parseado de explain_result()

    Returns:
        True si los números coinciden (o si el resultado no es numérico
        y por lo tanto no se puede verificar así), False si hay una
        discrepancia clara.
    """
    numeros_resultado = set(re.findall(r"\d+\.\d+|\d+", _valor_principal(resultado)))
    if not numeros_resultado:
        return True

    texto_respuesta = " ".join(parsed.values())
    numeros_respuesta = set(re.findall(r"\d+\.\d+|\d+", texto_respuesta))

    return bool(numeros_resultado & numeros_respuesta)


def explain_result(
    question: str,
    result: any,
    client: OpenAI,
    model: str = "gpt-4o-mini"
) -> dict:
    """
    Convierte el resultado técnico del análisis en una explicación
    estructurada (JSON parseado a dict).

    Args:
        question: La pregunta original del usuario
        result:   El resultado del análisis (número, DataFrame, lista, etc.)
        client:   Cliente de OpenAI
        model:    Nombre del modelo a usar

    Returns:
        Dict con las claves "valor", "explicacion", "insight"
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

Explica este resultado en el formato JSON pedido.
"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_EXPLICADOR},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0.5,  # Un poco más creativo para sonar natural
    )

    raw = response.choices[0].message.content

    if not raw or not raw.strip():
        raise ValueError("El modelo devolvió una respuesta vacía al generar la explicación.")

    return parse_llm_json(raw, resultado_crudo=result_texto)
