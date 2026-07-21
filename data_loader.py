# =============================================================
# data_loader.py
# Responsabilidad: cargar el dataset y extraer su "schema"
# para que el LLM entienda con qué datos está trabajando.
# =============================================================

import pandas as pd


def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Carga un archivo CSV y retorna un DataFrame de pandas.

    Convierte los errores más comunes (archivo faltante, CSV vacío)
    en mensajes claros en español, en lugar de un traceback crudo.

    Args:
        filepath: Ruta al archivo CSV

    Returns:
        DataFrame con los datos cargados
    """
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"🔭 No encontré el archivo '{filepath}'.\n"
            f"   Verifica la ruta en DATASET_PATH dentro de main.py."
        )
    except pd.errors.EmptyDataError:
        raise ValueError(
            f"🔭 El archivo '{filepath}' está vacío.\n"
            f"   Necesito un CSV con al menos una fila de datos."
        )

    if df.empty:
        raise ValueError(
            f"🔭 El archivo '{filepath}' no tiene filas.\n"
            f"   Necesito un CSV con al menos una fila de datos."
        )

    return df


def get_dataframe_info(df: pd.DataFrame) -> dict:
    """
    Extrae un resumen del DataFrame para pasarlo al LLM.
    Incluye columnas, tipos de datos y una muestra de filas.

    Este "schema" es la clave para que el LLM genere código correcto:
    sabe exactamente qué columnas existen y qué tipo de datos tienen.

    Args:
        df: El DataFrame cargado

    Returns:
        Diccionario con la información del DataFrame
    """
    info = {
        # Lista de nombres de columnas
        "columnas": list(df.columns),

        # Tipo de dato de cada columna (int, float, object, etc.)
        "tipos": {col: str(dtype) for col, dtype in df.dtypes.items()},

        # Número de filas y columnas
        "forma": f"{df.shape[0]} filas x {df.shape[1]} columnas",

        # Primeras 3 filas como ejemplo concreto para el LLM
        "muestra": df.head(3).to_dict(orient="records"),

        # Estadísticas básicas de columnas numéricas
        "estadisticas": df.describe().to_dict(),
    }
    return info
