"""Tareas locales: prioridades, proyectos, resumen semanal y exportación a calendario."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .neural_net import normalize_text

PRIORITIES = ("alta", "media", "baja")
_FIELDS = "id, title, project, priority, due, done, completed_at"


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            project TEXT NOT NULL DEFAULT '',
            priority TEXT NOT NULL DEFAULT 'media',
            due TEXT,
            done INTEGER NOT NULL DEFAULT 0,
            completed_at TEXT
        )
        """
        )
    except Exception:
        conn.close()
        raise
    return conn


def _to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
    task = dict(zip(_FIELDS.split(", "), row))
    task["done"] = bool(task["done"])
    return task


def list_tasks(db_path: Path) -> list[dict[str, Any]]:
    """Pendientes primero, por prioridad y fecha."""
    with closing(_connect(db_path)) as conn, conn:
        rows = conn.execute(
            f"""
            SELECT {_FIELDS} FROM tasks
            ORDER BY done,
                     CASE priority WHEN 'alta' THEN 0 WHEN 'media' THEN 1 ELSE 2 END,
                     due IS NULL, due, id
            """
        ).fetchall()
    return [_to_dict(r) for r in rows]


def add_task(
    db_path: Path,
    title: str,
    project: str = "",
    priority: str = "media",
    due: str | None = None,
) -> tuple[dict[str, Any], bool]:
    """Crea una tarea. Si ya hay una pendiente igual, la actualiza y no la duplica."""
    clean = " ".join(title.split())
    if not clean:
        raise ValueError("La tarea no puede estar vacía.")
    if priority not in PRIORITIES:
        raise ValueError("Prioridad no válida.")
    if due:
        due = datetime.fromisoformat(due).strftime("%Y-%m-%dT%H:%M")
    project = " ".join(project.split())

    existing = next(
        (
            t
            for t in list_tasks(db_path)
            if not t["done"]
            and normalize_text(t["title"]) == normalize_text(clean)
            and normalize_text(t["project"]) == normalize_text(project)
        ),
        None,
    )
    with closing(_connect(db_path)) as conn, conn:
        if existing:
            task_id = existing["id"]
            if priority == "media":
                priority = existing["priority"]
            conn.execute(
                "UPDATE tasks SET priority = ?, due = ? WHERE id = ?",
                (priority, due or existing["due"], task_id),
            )
        else:
            task_id = conn.execute(
                "INSERT INTO tasks (title, project, priority, due) VALUES (?, ?, ?, ?)",
                (clean, project, priority, due or None),
            ).lastrowid
        row = conn.execute(f"SELECT {_FIELDS} FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return _to_dict(row), existing is None


def set_task_done(db_path: Path, task_id: int, done: bool) -> bool:
    stamp = datetime.now().strftime("%Y-%m-%dT%H:%M") if done else None
    with closing(_connect(db_path)) as conn, conn:
        changed = conn.execute(
            "UPDATE tasks SET done = ?, completed_at = ? WHERE id = ?",
            (int(done), stamp, task_id),
        ).rowcount
    return changed > 0


def delete_task(db_path: Path, task_id: int) -> bool:
    with closing(_connect(db_path)) as conn, conn:
        changed = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,)).rowcount
    return changed > 0


def format_task(task: dict[str, Any], with_id: bool = False) -> str:
    extra = [task["priority"]]
    if task["project"]:
        extra.append(task["project"])
    if task["due"]:
        extra.append(task["due"].replace("T", " "))
    prefix = f"#{task['id']} " if with_id else ""
    return f"{prefix}{task['title']} ({', '.join(extra)})"


def weekly_summary(db_path: Path, now: datetime | None = None, with_ids: bool = False) -> str:
    now = now or datetime.now()
    fmt = "%Y-%m-%dT%H:%M"
    today = now.strftime(fmt)
    week_ago = (now - timedelta(days=7)).strftime(fmt)
    next_week = (now + timedelta(days=7)).strftime(fmt)
    tasks = list_tasks(db_path)
    pending = [t for t in tasks if not t["done"]]
    groups = [
        ("Atrasadas", [t for t in pending if t["due"] and t["due"] < today]),
        ("Más adelante", [t for t in pending if t["due"] and t["due"] > next_week]),
        ("Próximos 7 días", [t for t in pending if t["due"] and today <= t["due"] <= next_week]),
        ("Sin fecha", [t for t in pending if not t["due"]]),
        ("Completadas (7 días)", [t for t in tasks if t["done"] and (t["completed_at"] or "") >= week_ago]),
    ]
    blocks = [
        f"{name}:\n" + "\n".join(f"- {format_task(t, with_ids)}" for t in items)
        for name, items in groups
        if items
    ]
    return "\n\n".join(blocks) or "No hay tareas registradas."


def _ics_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def export_ics(db_path: Path) -> str:
    """Tareas pendientes con fecha, en formato iCalendar (Google Calendar, Outlook)."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Nathaly//Tareas//ES"]
    for task in list_tasks(db_path):
        if task["done"] or not task["due"]:
            continue
        start = datetime.fromisoformat(task["due"])
        lines += [
            "BEGIN:VEVENT",
            f"UID:nathaly-tarea-{task['id']}@local",
            f"DTSTAMP:{stamp}",
            f"DTSTART:{start:%Y%m%dT%H%M%S}",
            f"DTEND:{start + timedelta(minutes=30):%Y%m%dT%H%M%S}",
            f"SUMMARY:{_ics_escape(task['title'])}",
            "BEGIN:VALARM",
            "TRIGGER:-PT30M",
            "ACTION:DISPLAY",
            f"DESCRIPTION:{_ics_escape(task['title'])}",
            "END:VALARM",
            "END:VEVENT",
        ]
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"
