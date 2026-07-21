# =============================================================
# code_executor.py
# Responsabilidad: ejecutar el código generado de forma segura.
#
# ⚠️  NOTA DE SEGURIDAD PARA LA DEMO:
# Ejecutar código generado por un LLM tiene riesgos en producción.
# Aquí usamos dos capas simples, suficientes para una demo educativa
# pero NO para producción:
#   1. Un chequeo de texto que bloquea palabras evidentemente peligrosas
#      (import, open, exec, eval, os, sys, subprocess, requests, socket...)
#   2. Un namespace controlado que solo expone pandas y el DataFrame.
# En un sistema real se debería usar un sandbox aislado (Docker, E2B, etc.).
# =============================================================

from typing import Optional, Tuple

import pandas as pd

# Palabras que no deberían aparecer en código de análisis de datos.
# Si el LLM las genera, es señal de que intenta algo fuera de lugar.
PALABRAS_BLOQUEADAS = [
    "import", "open", "exec", "eval", "os", "sys",
    "subprocess", "requests", "socket", "__import__",
]


def _contiene_operacion_bloqueada(code: str) -> Optional[str]:
    """Revisa si el código menciona alguna palabra bloqueada. Devuelve la palabra o None."""
    tokens = code.replace("(", " ").replace(".", " ").split()
    for palabra in PALABRAS_BLOQUEADAS:
        if palabra in tokens:
            return palabra
    return None


def execute_code(code: str, df: pd.DataFrame) -> Tuple[object, Optional[str]]:
    """
    Ejecuta código Python en un namespace controlado y captura el resultado.

    Args:
        code: Código Python generado por el LLM
        df:   El DataFrame con los datos

    Returns:
        Tupla (resultado, error)
        - resultado: el valor de la variable 'resultado' tras ejecutar
        - error:     mensaje de error si algo salió mal, None si todo OK
    """

    palabra_bloqueada = _contiene_operacion_bloqueada(code)
    if palabra_bloqueada:
        return None, f"El código intentó usar '{palabra_bloqueada}', una operación bloqueada por seguridad."

    # ── Namespace controlado ────────────────────────────────
    # Solo estos objetos estarán disponibles al ejecutar el código.
    # Usamos una copia de df para que el código nunca modifique el original.
    namespace_seguro = {
        "df": df.copy(),
        "pd": pd,
        "__builtins__": {       # Solo builtins seguros y necesarios
            "len": len,
            "sum": sum,
            "min": min,
            "max": max,
            "round": round,
            "range": range,
            "enumerate": enumerate,
            "zip": zip,
            "list": list,
            "dict": dict,
            "str": str,
            "int": int,
            "float": float,
            "bool": bool,
        },
    }

    resultado = None
    error = None

    try:
        exec(code, namespace_seguro)
        resultado = namespace_seguro.get("resultado", None)

        if resultado is None:
            error = "El código no generó una variable llamada 'resultado'."

    except Exception as e:
        # Capturamos cualquier error (sintaxis, columna inexistente, etc.)
        # sin detener el programa.
        error = f"{type(e).__name__}: {str(e)}"

    return resultado, error
