# =============================================================
# main.py
# Punto de entrada del proyecto Astra.
#
# ── Guía de inicio rápido ─────────────────────────────────
#
# OPCIÓN A — Ollama (local, sin API key, recomendado):
#   1. Instalar Ollama:    https://ollama.com
#   2. Descargar modelo:   ollama pull llama3.1:8b
#   3. Instalar deps:      pip install -r requirements.txt
#   4. Ejecutar:           python main.py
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
    # El agente carga los datos y configura el cliente LLM automáticamente
    agent = AstraAgent(
        dataset_path = DATASET_PATH,
        model        = MODEL,
        use_ollama   = USE_OLLAMA,
        api_key      = api_key,
    )

    # ── Loop interactivo de preguntas ─────────────────────────
    print("Escribe tu pregunta o 'salir' para terminar.\n")

    while True:
        try:
            question = input("👤 Tu pregunta: ").strip()
        except KeyboardInterrupt:
            print("\n\n👋 ¡Hasta luego!")
            break

        if question.lower() in ["salir", "exit", "quit", "q"]:
            print("👋 ¡Hasta luego!")
            break

        if not question:
            print("   (Escribe una pregunta o 'salir' para terminar)")
            continue

        agent.ask(question)


if __name__ == "__main__":
    main()
