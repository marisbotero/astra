# =============================================================
# astra_agent.py
# Responsabilidad: la clase principal que orquesta todo el flujo.
#
# AstraAgent es el "director de orquesta": recibe una pregunta
# y coordina los 4 módulos para entregar una respuesta final.
#
# Flujo:
#   pregunta → generar código → ejecutar → explicar → respuesta
#
# ── Compatibilidad de modelos ──────────────────────────────
# Este agente soporta dos modos:
#
# 1. OpenAI (nube, requiere API key):
#    agent = AstraAgent(dataset_path, api_key="sk-...", model="gpt-4o-mini")
#
# 2. Ollama (local, sin API key, 100% offline):
#    agent = AstraAgent(dataset_path, model="llama3.1:8b", use_ollama=True)
#
# Ollama usa la misma interfaz que OpenAI, solo cambia la URL base.
# Instalar Ollama: https://ollama.com  →  ollama pull llama3.1:8b
# =============================================================

from openai import OpenAI

from data_loader import load_dataset, get_dataframe_info
from code_generator import generate_code
from code_executor import execute_code
from explainer import explain_result


# URL del servidor local de Ollama
OLLAMA_BASE_URL = "http://localhost:11434/v1"


class AstraAgent:
    """
    Astra: Oráculo de Datos 🔮

    Agente de IA que analiza datasets usando lenguaje natural.
    Recibe preguntas, genera código Python, lo ejecuta y
    explica los resultados de forma clara.

    Soporta OpenAI (nube) y Ollama (local, sin API key).
    """

    def __init__(
        self,
        dataset_path: str,
        model: str      = "llama3.1:8b",
        use_ollama: bool = True,
        api_key: str    = None,
    ):
        """
        Inicializa el agente: carga los datos y configura el cliente LLM.

        Args:
            dataset_path: Ruta al archivo CSV con los datos
            model:        Nombre del modelo a usar
                          - Ollama:  "llama3.1:8b", "mistral", "gemma2:2b", etc.
                          - OpenAI:  "gpt-4o-mini", "gpt-4o", etc.
            use_ollama:   True = usa Ollama local (sin API key)
                          False = usa OpenAI en la nube (requiere api_key)
            api_key:      Solo necesario si use_ollama=False
        """
        self.model = model

        # ── Crear cliente LLM ─────────────────────────────────
        # Ollama expone una API compatible con OpenAI en localhost.
        # El truco: apuntamos la librería openai a la URL local de Ollama.
        # ¡No hace falta ninguna API key real!

        if use_ollama:
            self.client = OpenAI(
                base_url = OLLAMA_BASE_URL,
                api_key  = "ollama",   # valor requerido por la librería, pero ignorado
            )
            backend = f"Ollama local ({OLLAMA_BASE_URL})"
        else:
            if not api_key:
                raise ValueError("api_key es requerido cuando use_ollama=False")
            self.client = OpenAI(api_key=api_key)
            backend = "OpenAI en la nube"

        # ── Cargar datos ─────────────────────────────────────
        print("\n🌟 Iniciando Astra, el Oráculo de Datos...")
        print("─" * 50)
        print(f"🤖 Motor: {self.model}  |  Backend: {backend}")

        self.df = load_dataset(dataset_path)
        self.df_info = get_dataframe_info(self.df)

        print(f"✅ Dataset cargado: {self.df_info['forma']}")
        print(f"📊 Columnas: {', '.join(self.df_info['columnas'])}")
        print("─" * 50)
        print("🔮 Astra está lista para responder tus preguntas.\n")

    # ──────────────────────────────────────────────────────────
    def ask(self, question: str) -> str:
        """
        Método principal: recibe una pregunta y retorna un insight.

        Este es el "pipeline" completo del agente:
        1. Generar código Python basado en la pregunta
        2. Ejecutar ese código sobre el DataFrame
        3. Convertir el resultado en lenguaje natural

        Args:
            question: Pregunta del usuario en lenguaje natural

        Returns:
            Respuesta en lenguaje natural con el insight
        """

        print(f"\n{'═' * 50}")
        print(f"🔮 Pregunta: {question}")
        print(f"{'═' * 50}")

        # ── Paso 1: Generar código ────────────────────────────
        print("\n⚙️  [1/3] Generando código de análisis...")
        code = generate_code(
            question=question,
            df_info=self.df_info,
            client=self.client,
            model=self.model,
        )

        # Mostramos el código generado (útil para la demo)
        print(f"\n📝 Código generado:\n{'─'*40}")
        print(code)
        print("─" * 40)

        # ── Paso 2: Ejecutar código ───────────────────────────
        print("\n🚀 [2/3] Ejecutando análisis...")
        result, error = execute_code(code=code, df=self.df)

        # Si hubo un error, lo reportamos sin explotar
        if error:
            mensaje_error = f"❌ No pude ejecutar el análisis.\nError: {error}"
            print(mensaje_error)
            return mensaje_error

        print(f"📈 Resultado raw: {result}")

        # ── Paso 3: Explicar resultado ────────────────────────
        print("\n💬 [3/3] Generando explicación...")
        explanation = explain_result(
            question=question,
            result=result,
            client=self.client,
            model=self.model,
        )

        print(f"\n{'═' * 50}")
        print(f"🌟 Respuesta de Astra:\n")
        print(explanation)
        print(f"{'═' * 50}\n")

        return explanation
