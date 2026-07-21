# =============================================================
# main.py
# Punto de entrada del proyecto Astra.
#
# ── Guía de inicio rápido ─────────────────────────────────
#
# OPCIÓN A — Ollama (local, sin API key, recomendado):
#   1. Instalar Ollama:    https://ollama.com
#   2. Descargar modelo:   ollama pull gemma2:2b
#   3. Instalar deps:      pip install -r requirements.txt
#   4. Correr el servidor: ollama serve
#   5. Ejecutar:           python main.py
#
# OPCIÓN B — OpenAI (nube, requiere API key):
#   1. Instalar deps:      pip install -r requirements.txt
#   2. Configurar key:     export OPENAI_API_KEY="sk-..."
#   3. Cambiar USE_OLLAMA a False abajo
#   4. Ejecutar:           python main.py
# =============================================================

import os
from astra_agent import AstraAgent


# ════════════════════════════════════════════════════════════
# CONFIGURACIÓN — Edita aquí para cambiar el comportamiento
# ════════════════════════════════════════════════════════════

USE_OLLAMA   = True              # True = local sin API key | False = OpenAI

# Modelos disponibles con Ollama (elige uno):
#   "llama3.1:8b"   ← bueno para código, ~5 GB
#   "mistral"       ← rápido y liviano, ~4 GB
#   "gemma2:2b"     ← muy liviano, ideal si tienes poca RAM, ~1.5 GB
#   "codellama"     ← especializado en código Python
MODEL        = "gemma2:2b"

DATASET_PATH = "dataset.csv"    # Archivo de datos de la demo


def main():
    # ── Validaciones previas ──────────────────────────────────
    api_key = None

    if not USE_OLLAMA:
        # Solo necesitamos API key si usamos OpenAI en la nube
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("❌ USE_OLLAMA=False pero no encontré OPENAI_API_KEY.")
            print("   Ejecútala así: export OPENAI_API_KEY='sk-...'")
            print("   O cambia USE_OLLAMA = True para usar Ollama local.")
            return

    if USE_OLLAMA:
        print("ℹ️  Usando Ollama. Asegúrate de tener el servidor corriendo:")
        print(f"   ollama serve  (en otra terminal)")
        print(f"   ollama pull {MODEL}  (si aún no lo tienes)")
        print()

    # ── Crear el agente ───────────────────────────────────────
    # El agente carga los datos y configura el cliente LLM automáticamente.
    # Si el CSV no existe o está vacío, mostramos el error y salimos
    # sin un traceback largo.
    try:
        agent = AstraAgent(
            dataset_path = DATASET_PATH,
            model        = MODEL,
            use_ollama   = USE_OLLAMA,
            api_key      = api_key,
        )
    except (FileNotFoundError, ValueError) as e:
        print(f"\n{e}\n")
        return

    # ── Loop interactivo de preguntas ─────────────────────────
    print("🔮 Astra está lista.")
    print("\nPuedes preguntarme sobre el dataset.")
    print("Comandos:")
    print("  /clear  Limpiar memoria")
    print("  /exit   Salir\n")

    while True:
        try:
            question = input("Tu pregunta: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 ¡Hasta luego!")
            break

        if not question:
            print("   (Escribe una pregunta, /clear o /exit)")
            continue

        if question.lower() == "/exit":
            print("👋 ¡Hasta luego!")
            break

        if question.lower() == "/clear":
            agent.clear_memory()
            print("🧹 Memoria limpiada.\n")
            continue

        # Si algo falla, agent.ask() ya devuelve un mensaje amigable
        # en vez de lanzar una excepción, así que el loop nunca se cae.
        agent.ask(question)


if __name__ == "__main__":
    main()
