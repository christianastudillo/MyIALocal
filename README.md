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

## Interfaz

Chat en burbujas (tus mensajes a la derecha, Nathaly a la izquierda) con estilo *liquid glass*,
selector de modelo, botón para copiar respuestas y pestaña de ayuda y sugerencias.

## Funciones

- **Herramientas:** el modelo crea tareas y notas y busca en tus documentos cuando se lo pides.
- **Fechas:** «recuérdame entregar el informe el viernes a las 10».
- **Conversaciones** separadas con buscador, **imágenes** (`ollama pull qwen2.5vl:7b`) y **código** (`ollama pull qwen2.5-coder:7b`).
- **Estudio:** resumen, preguntas y tarjetas desde Documentos (usa los primeros 12 000 caracteres).
- **Voz local:** `pip install faster-whisper` (descarga el modelo la primera vez).
- **Búsqueda web:** `pip install ddgs` y activa 🌐. Lo que se busca sale de tu PC.
- **Copias:** una diaria en `data/backups` (se guardan 7).

## Configuración opcional: `data/config.env`

```ini
# Avisos de Windows mientras Nathaly esté encendida (aunque cierres el navegador)
NATHALY_AVISOS=1
# Calendario de Google en solo lectura: "Dirección secreta en formato iCal"
NATHALY_ICS_URL=https://...
# Obligatoria para usarla desde el celular
NATHALY_PASSWORD=elige-una-clave-larga
```

Para el celular: `python -m mi_ia_local.cli serve --host 0.0.0.0` y abre `http://IP-DE-TU-PC:8000`
desde la misma red (cualquier usuario; la contraseña es la de arriba). La conexión no va cifrada:
úsala solo en tu red de casa. Los eventos repetitivos del calendario no se expanden.

## Tareas

Pestaña **Tareas**, o en el chat: «agrega tarea: ...» y «agrega tarea urgente: ...».
Los avisos solo llegan con la página abierta en el navegador. «Exportar a calendario»
descarga un archivo `.ics` que se importa en Google Calendar u Outlook (no se sincroniza solo).

## Modelos

El menú bajo el chat lista los modelos instalados en Ollama.

```powershell
ollama pull qwen2.5:14b   # 9 GB: más capaz, pero en una GPU de 8 GB usa también la RAM y va más lento
ollama pull qwen2.5:3b    # más ligero y rápido
ollama list
```

## Ajustes (variables de entorno)

| Variable | Por defecto | Uso |
|---|---|---|
| `OLLAMA_MODEL` | `qwen2.5:7b` | Modelo en modo automático |
| `OLLAMA_NUM_CTX` | `8192` | Tamaño de contexto; bájalo a `4096` si falta memoria de GPU |
| `NATHALY_ALLOWED_HOSTS` | vacío | Nombres adicionales aceptados, separados por comas |

## Actualizar paquetes

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade fastapi uvicorn httpx pydantic pypdf
```

PyTorch con CUDA se actualiza con el comando que indica https://pytorch.org/get-started/locally/

## Privacidad y seguridad

- El servidor escucha solo en `127.0.0.1` y rechaza peticiones con otro nombre de host.
- Chats, notas y sugerencias se guardan sin cifrar en `data/memory.db`; no lo subas a GitHub.
- Para cifrar los datos en reposo, activa el cifrado de disco de Windows.
