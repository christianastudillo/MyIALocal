# Bienvenida a Nathaly

Este archivo es un documento local de ejemplo dentro de `data/docs/`.
Puedes agregar aquí tus propios archivos `.txt`, `.md`, `.pdf`, `.py` o `.csv` y preguntarle a Nathaly sobre ellos.

## Arquitectura de Nathaly
1. **Red Neuronal Interna (PyTorch):** Clasifica tus mensajes en intenciones (`buscar_documentos`, `nota_personal`, `herramienta_pc`, `chat_general`) corriendo en tu GPU NVIDIA RTX 5060 o CPU.
2. **Motor RAG en SQLite:** Fragmenta tus documentos y los indexa para responder con fuentes reales.
3. **Memoria Personal:** Guarda notas y recordatorios persistentes en `data/memory.db`.
4. **LLM Local con Ollama:** Usa `qwen2.5:7b` y `nomic-embed-text` para respuestas privadas sin nube.
