# Nathaly — IA Local Personal

Asistente de Inteligencia Artificial **100% local y privada** diseñada para funcionar en tu PC:

- **Mapa Neuronal 3D interactivo:** Visualiza en 3D y en movimiento cómo funciona Nathaly por dentro (entrada, capas neuronales, RAG, herramientas, LLM en GPU y salida).
- **Documentos privados (RAG):** Lee e indexa `.txt`, `.md`, `.pdf`, `.py`, `.csv` en SQLite.
- **Memoria y herramientas locales:** Guarda notas persistentes e inspecciona tu equipo.
- **Voz local:** Lectura en voz alta offline (`pyttsx3`) + dictado por navegador.
- **LLM local con Ollama (streaming):** Respuestas en tiempo real con `qwen2.5:7b` y `keep_alive` en VRAM.

## Inicio rápido

```powershell
cd C:\Users\Christian\.gemini\antigravity\scratch\mi-ia-local
.\.venv\Scripts\python.exe -m mi_ia_local.cli serve
```

O haz doble clic en `iniciar.bat` y abre `http://127.0.0.1:8000`.
