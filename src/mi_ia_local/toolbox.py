"""Herramientas que el modelo de Ollama puede decidir usar durante una conversación."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import re
from pathlib import Path
from typing import Any

from .dates import parse_when
from .extras import calendar_events, web_search
from .rag import search_documents
from .tasks import add_task, set_task_done, weekly_summary
from .tools import save_note



@dataclass(frozen=True)
class ToolPermissions:
    """Política que debe decidir el backend, no Ollama."""
    allow_writes: bool = False
    allow_web: bool = False

_ALLOWED = frozenset({"crear_tarea", "guardar_nota", "listar_tareas", "completar_tarea", "buscar_documentos", "buscar_web"})
_WRITES = frozenset({"crear_tarea", "guardar_nota", "completar_tarea"})
_FIELDS = {
    "crear_tarea": {"titulo", "fecha", "prioridad", "proyecto"},
    "guardar_nota": {"texto"},
    "listar_tareas": set(),
    "completar_tarea": {"id"},
    "buscar_documentos": {"consulta"},
    "buscar_web": {"consulta"},
}
_REQUIRED = {"crear_tarea": "titulo", "guardar_nota": "texto", "completar_tarea": "id", "buscar_documentos": "consulta", "buscar_web": "consulta"}

def _validate(name: str, args: dict[str, Any]) -> dict[str, str]:
    if name not in _ALLOWED or not isinstance(args, dict):
        raise ValueError("Herramienta o argumentos no permitidos")
    if set(args) - _FIELDS[name]:
        raise ValueError("Parámetros desconocidos")
    result: dict[str, str] = {}
    for key, value in args.items():
        if not isinstance(value, str):
            raise ValueError("Los parámetros deben ser texto")
        value = value.strip()
        limit = 250 if key in {"titulo", "consulta"} else 2000
        if len(value) > limit or any(ord(c) < 32 and c not in "\n\t" for c in value):
            raise ValueError("Parámetro demasiado largo o inválido")
        result[key] = value
    if name in _REQUIRED and not result.get(_REQUIRED[name]):
        raise ValueError("Falta un parámetro obligatorio")
    if name == "crear_tarea":
        if result.get("prioridad", "media") not in {"alta", "media", "baja"}:
            raise ValueError("Prioridad no válida")
        if len(result.get("proyecto", "")) > 100:
            raise ValueError("Nombre de proyecto demasiado largo")
    if name == "completar_tarea":
        task_id = result["id"].removeprefix("#")
        if not re.fullmatch(r"[0-9]{1,12}", task_id) or int(task_id) == 0:
            raise ValueError("Identificador de tarea inválido")
    return result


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
                "additionalProperties": False,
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


def run_tool(name: str, args: dict[str, Any], db_path: Path, web: bool, *, permissions: ToolPermissions | None = None) -> tuple[str, str]:
    """Ejecuta una herramienta. Devuelve (resultado para el modelo, etiqueta visible)."""

    policy = permissions or ToolPermissions(allow_writes=True, allow_web=web)
    if name not in _ALLOWED or (name in _WRITES and not policy.allow_writes):
        return "Herramienta no autorizada", ""
    if name == "buscar_web" and (not web or not policy.allow_web):
        return "Acceso web no autorizado", ""
    try:
        validated = _validate(name, args)
    except (ValueError, TypeError) as exc:
        return f"No se pudo: {exc}", ""

    def arg(key: str) -> str:
        return validated.get(key, "")

    try:
        if name == "crear_tarea":
            _, due = parse_when(arg("fecha"))
            if arg("fecha") and not due:
                try:
                    due = datetime.fromisoformat(arg("fecha")).isoformat(timespec="minutes")
                except ValueError as exc:
                    raise ValueError("Fecha no reconocida") from exc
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
