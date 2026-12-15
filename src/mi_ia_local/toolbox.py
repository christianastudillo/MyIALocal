"""Herramientas que el modelo de Ollama puede decidir usar durante una conversación."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .dates import parse_when
from .extras import calendar_events, web_search
from .rag import search_documents
from .tasks import add_task, set_task_done, weekly_summary
from .tools import save_note


def _spec(name: str, description: str, required: list[str], **props: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
                "required": required,
            },
        },
    }


def tool_specs(web: bool, already_saved: bool) -> list[dict[str, Any]]:
    specs = [
        _spec("listar_tareas", "Lista tareas pendientes, con su id, y próximos eventos.", []),
        _spec("completar_tarea", "Marca una tarea como hecha.", ["id"], id="Número de la tarea"),
        _spec("buscar_documentos", "Busca en los archivos del usuario.", ["consulta"], consulta="Qué buscar"),
    ]
    if not already_saved:
        specs += [
            _spec(
                "crear_tarea", "Crea una tarea o recordatorio solo si el usuario lo pide.", ["titulo"],
                titulo="Qué hay que hacer",
                fecha="Cuándo, tal como lo dijo el usuario (ej. 'el viernes a las 10')",
                prioridad="alta, media o baja",
                proyecto="Proyecto, si lo menciona",
            ),
            _spec("guardar_nota", "Guarda una nota solo si el usuario lo pide.", ["texto"], texto="Contenido"),
        ]
    if web:
        specs.append(_spec("buscar_web", "Busca en internet datos actuales.", ["consulta"], consulta="Qué buscar"))
    return specs


def run_tool(name: str, args: dict[str, Any], db_path: Path, web: bool) -> tuple[str, str]:
    """Ejecuta una herramienta. Devuelve (resultado para el modelo, etiqueta visible)."""

    def arg(key: str) -> str:
        return str(args.get(key) or "").strip()

    try:
        if name == "crear_tarea":
            _, due = parse_when(arg("fecha"))
            if arg("fecha") and not due:
                due = arg("fecha")  # quizá ya viene en formato ISO
            priority = arg("prioridad") if arg("prioridad") in ("alta", "media", "baja") else "media"
            task, created = add_task(db_path, arg("titulo"), arg("proyecto"), priority, due or None)
            label = f"{'Tarea guardada' if created else 'Tarea ya existente'} (#{task['id']})"
            return f"{label}: {task['title']} · fecha: {task['due'] or 'sin fecha'}", label
        if name == "guardar_nota":
            note = save_note(db_path, arg("texto"))
            return f"Nota guardada: {note['content']}", f"Nota guardada (#{note['id']})"
        if name == "listar_tareas":
            events = "\n".join(calendar_events()) or "ninguno"
            ids = weekly_summary(db_path, with_ids=True)
            return f"{ids}\n\nEventos del calendario:\n{events}", "Tareas consultadas"
        if name == "completar_tarea":
            ok = set_task_done(db_path, int(arg("id").lstrip("#")), True)
            return ("Hecho." if ok else "No existe esa tarea."), "Tarea completada" if ok else ""
        if name == "buscar_documentos":
            hits = search_documents(arg("consulta"), db_path)
            text = "\n".join(f"[{h.filename}]: {h.text}" for h in hits) or "Sin coincidencias."
            return text, "Documentos consultados"
        if name == "buscar_web" and web:
            return web_search(arg("consulta")), "Búsqueda web"
        return "Herramienta no disponible.", ""
    except (ValueError, OverflowError) as exc:
        return f"No se pudo: {exc}", ""
