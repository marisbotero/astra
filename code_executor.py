# =============================================================
# code_executor.py
# Responsabilidad: ejecutar el código generado de forma segura.
#
# ⚠️  NOTA DE SEGURIDAD PARA LA DEMO:
# Ejecutar código generado por un LLM tiene riesgos en producción.
# Para esta demo usamos un namespace controlado: solo exponemos
# pandas y el DataFrame, bloqueando acceso al sistema operativo.
# En producción real se usaría un sandbox aislado (ej: Docker, E2B).
# =============================================================

import sys
import io
import traceback
from typing import Optional, Tuple
from typing import Optional, Tuple
import pandas as pd


def execute_code(code: str, df: pd.DataFrame) ->tuple:
    """
    Ejecuta código Python en un namespace controlado y captura el resultado.

    Enfoque de seguridad básico para demo:
    - Solo pandas y el DataFrame están disponibles
    - No hay acceso a os, sys, open, etc.
    - Los errores se capturan sin detener el programa

    Args:
        code: Código Python generado por el LLM
        df:   El DataFrame con los datos

    Returns:
        Tupla (resultado, error)
        - resultado: el valor de la variable 'resultado' tras ejecutar
        - error:     mensaje de error si algo salió mal, None si todo OK
    """

    # ── Namespace controlado ────────────────────────────────
    # Solo estos objetos estarán disponibles al ejecutar el código.
    # El LLM no podrá acceder a nada más (no os, no requests, etc.)
    namespace_seguro = {
        "df": df,               # El DataFrame con los datos
        "pd": pd,               # pandas para análisis
        "__builtins__": {       # Solo builtins seguros y necesarios
            "len": len,
            "sum": sum,
            "min": min,
            "max": max,
            "round": round,
            "print": print,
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
        # Ejecutamos el código en el namespace controlado
        exec(code, namespace_seguro)

        # Recuperamos la variable 'resultado' que el LLM debe haber creado
        resultado = namespace_seguro.get("resultado", None)

        if resultado is None:
            error = "El código no generó una variable llamada 'resultado'."

    except Exception as e:
        # Capturamos cualquier error sin detener el programa
        error = f"{type(e).__name__}: {str(e)}"

    return resultado, error
