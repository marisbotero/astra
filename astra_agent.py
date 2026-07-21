# =============================================================
# astra_agent.py
# Responsabilidad: la clase principal que orquesta todo el flujo.
#
# AstraAgent es el "director de orquesta": recibe una pregunta
# y coordina los 4 módulos para entregar una respuesta final.
#
# Flujo (los 6 pasos que se imprimen en consola):
#   1. Pregunta recibida
#   2. Contexto disponible (schema del dataset + memoria reciente)
#   3. Código generado (por el LLM)
#   4. Resultado de la ejecución (Python real sobre el DataFrame)
#   5. Explicación final, estructurada en JSON (valor/explicacion/insight)
#   6. Verificación de consistencia (¿la explicación menciona el valor real?)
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

from openai import APIConnectionError, OpenAI
import pandas as pd

from data_loader import load_dataset, get_dataframe_info
from code_generator import generate_code
from code_executor import execute_code
from explainer import explain_result, check_consistency


# URL del servidor local de Ollama
OLLAMA_BASE_URL = "http://localhost:11434/v1"

# Cuántas interacciones recientes recordar (memoria muy simple, en RAM)
MEMORY_LIMIT = 3


class AstraAgent:
    """
    Astra: Oráculo de Datos 🔮

    Agente de IA que analiza datasets usando lenguaje natural.
    Recibe preguntas, genera código Python, lo ejecuta y
    explica los resultados de forma clara. Recuerda las últimas
    interacciones para poder responder preguntas de seguimiento.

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
        self.use_ollama = use_ollama
        self.memory = []  # lista de dicts: {"question", "result", "answer"}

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
        # Si el CSV no existe o está vacío, data_loader lanza un
        # error con un mensaje ya amigable en español.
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
    def clear_memory(self) -> None:
        """Olvida las interacciones anteriores (comando /clear)."""
        self.memory = []

    # ──────────────────────────────────────────────────────────
    def _resumen_resultado(self, result) -> str:
        """Convierte el resultado en un texto corto para guardarlo en memoria."""
        if isinstance(result, pd.DataFrame):
            return result.head(3).to_string()
        return str(result)

    # ──────────────────────────────────────────────────────────
    def ask(self, question: str) -> str:
        """
        Método principal: recibe una pregunta y retorna un insight.

        Este método nunca lanza excepciones hacia afuera: cualquier error
        (de conexión, de código generado, de datos) se convierte en un
        mensaje amigable para no cerrar el programa.

        Args:
            question: Pregunta del usuario en lenguaje natural

        Returns:
            Respuesta en lenguaje natural con el insight (o un mensaje de error amigable)
        """

        # ── Paso 1: Pregunta recibida ─────────────────────────
        print(f"\n{'═' * 50}")
        print(f"1️⃣  Pregunta recibida: {question}")
        print(f"{'═' * 50}")

        # ── Paso 2: Contexto disponible ───────────────────────
        print("\n2️⃣  Contexto disponible:")
        print(f"   Columnas: {', '.join(self.df_info['columnas'])}")
        print(f"   Filas: {self.df_info['forma']}")
        if self.memory:
            print(f"   Memoria: {len(self.memory)} interacción(es) reciente(s)")

        # ── Paso 3: Generar código ────────────────────────────
        print("\n3️⃣  Generando código de análisis...")
        try:
            code = generate_code(
                question=question,
                df_info=self.df_info,
                client=self.client,
                model=self.model,
                memory=self.memory,
            )
        except APIConnectionError:
            return self._error_conexion()
        except Exception as e:
            return self._error_llm("generar el código", e)

        print(f"\n📝 Código generado:\n{'─'*40}")
        print(code)
        print("─" * 40)

        # ── Paso 4: Ejecutar código ───────────────────────────
        print("\n4️⃣  Ejecutando análisis...")
        result, error = execute_code(code=code, df=self.df)

        if error:
            mensaje_error = self._error_ejecucion(error)
            print(mensaje_error)
            return mensaje_error

        if result is None or (hasattr(result, "empty") and result.empty):
            mensaje = "🔭 El análisis no arrojó ningún dato para esta pregunta."
            print(f"📈 Resultado: (vacío)")
            print(mensaje)
            return mensaje

        print(f"📈 Resultado: {result}")

        # ── Paso 5: Explicar resultado ────────────────────────
        print("\n5️⃣  Generando explicación...")
        try:
            explanation = explain_result(
                question=question,
                result=result,
                client=self.client,
                model=self.model,
            )
        except APIConnectionError:
            return self._error_conexion()
        except Exception as e:
            return self._error_llm("generar la explicación", e)

        print(f"\n{'═' * 50}")
        print(f"🌟 Respuesta de Astra:\n")
        print(f"   Valor: {explanation['valor']}")
        print(f"   {explanation['explicacion']}")
        if explanation["insight"]:
            print(f"   💡 {explanation['insight']}")
        print(f"{'═' * 50}")

        # ── Paso 6: Verificar consistencia ────────────────────
        # ¿La explicación del LLM realmente menciona el valor calculado
        # por pandas? Es una heurística simple, no un juicio infalible.
        print("\n6️⃣  Verificando consistencia...")
        if check_consistency(result, explanation):
            print("   ✅ La explicación coincide con el resultado calculado.\n")
        else:
            print("   ⚠️  Astra no encontró el valor calculado dentro de su propia explicación.")
            print("      Tómalo con cautela.\n")

        respuesta_final = explanation["explicacion"]
        self._remember(question, self._resumen_resultado(result), respuesta_final)
        return respuesta_final

    # ──────────────────────────────────────────────────────────
    def _remember(self, question: str, result: str, answer: str) -> None:
        """Guarda una interacción en memoria, conservando solo las últimas MEMORY_LIMIT."""
        self.memory.append({"question": question, "result": result, "answer": answer})
        self.memory = self.memory[-MEMORY_LIMIT:]

    # ──────────────────────────────────────────────────────────
    def _error_conexion(self) -> str:
        backend = "Ollama" if self.use_ollama else "OpenAI"
        mensaje = f"🔭 Astra no pudo conectarse con {backend}."
        if self.use_ollama:
            mensaje += "\n   Comprueba que esté activo ejecutando: ollama serve"
            mensaje += f"\n   Y que tengas el modelo: ollama pull {self.model}"
        else:
            mensaje += "\n   Comprueba tu conexión y tu OPENAI_API_KEY."
        print(mensaje)
        return mensaje

    def _error_llm(self, accion: str, error: Exception) -> str:
        texto = str(error)
        if "not found" in texto.lower() or "404" in texto:
            mensaje = (
                f"🔭 El modelo '{self.model}' no está disponible.\n"
                f"   Si usas Ollama, descárgalo con: ollama pull {self.model}"
            )
        else:
            mensaje = f"🔭 Astra no pudo {accion}.\n   {texto}"
        print(mensaje)
        return mensaje

    def _error_ejecucion(self, error: str) -> str:
        if "KeyError" in error or "not in index" in error.lower():
            mensaje = (
                f"🔭 El código generado usó una columna que no existe.\n"
                f"   Columnas disponibles: {', '.join(self.df_info['columnas'])}"
            )
        elif "bloqueada" in error:
            mensaje = f"🔭 Bloqueé el código por seguridad: {error}"
        elif "no generó una variable" in error:
            mensaje = f"🔭 El código generado no produjo un resultado. Intenta reformular la pregunta."
        elif "SyntaxError" in error:
            mensaje = "🔭 El modelo generó código con errores de sintaxis. Intenta de nuevo o reformula la pregunta."
        else:
            mensaje = f"🔭 No pude ejecutar el análisis.\n   {error}"
        return mensaje
