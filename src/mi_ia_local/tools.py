"""Herramientas locales seguras, memoria persistente y aprendizaje de uso en SQLite."""

from __future__ import annotations

import os
import platform
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from .config import Settings
from .rag import SUPPORTED_EXTENSIONS


def init_memory_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                intent TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_preferences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'manual',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS learning_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_message TEXT NOT NULL,
                assistant_reply TEXT NOT NULL,
                predicted_intent TEXT NOT NULL,
                target_intent TEXT NOT NULL,
                rating INTEGER NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def save_note(db_path: Path, content: str) -> dict[str, Any]:
    init_memory_db(db_path)
    clean = content.strip()
    if not clean:
        raise ValueError("La nota no puede estar vacía.")
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("INSERT INTO notes (content) VALUES (?)", (clean,))
        conn.commit()
        note_id = int(cur.lastrowid)
        row = conn.execute(
            "SELECT id, content, created_at FROM notes WHERE id = ?", (note_id,)
        ).fetchone()
    return {"id": row[0], "content": row[1], "created_at": row[2]}


def list_notes(db_path: Path, limit: int = 30) -> list[dict[str, Any]]:
    init_memory_db(db_path)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, content, created_at FROM notes ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [{"id": r[0], "content": r[1], "created_at": r[2]} for r in rows]


def search_notes(db_path: Path, query: str, limit: int = 10) -> list[dict[str, Any]]:
    init_memory_db(db_path)
    words = [w.strip().lower() for w in query.split() if len(w.strip()) >= 2]
    all_notes = list_notes(db_path, limit=100)
    if not words:
        return all_notes[:limit]
    matched = [
        note
        for note in all_notes
        if any(word in note["content"].lower() for word in words)
    ]
    return matched[:limit]


def delete_note(db_path: Path, note_id: int) -> bool:
    init_memory_db(db_path)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
        conn.commit()
    return cur.rowcount > 0


def save_preference(
    db_path: Path, content: str, source: str = "manual"
) -> dict[str, Any]:
    """Guarda una preferencia o estilo de uso sin duplicar entradas iguales."""
    init_memory_db(db_path)
    clean = " ".join(content.strip().split())
    if not clean:
        raise ValueError("La preferencia no puede estar vacía.")
    with sqlite3.connect(db_path) as conn:
        existing = conn.execute(
            "SELECT id, content, source, created_at FROM user_preferences WHERE LOWER(content) = LOWER(?)",
            (clean,),
        ).fetchone()
        if existing:
            return {
                "id": existing[0],
                "content": existing[1],
                "source": existing[2],
                "created_at": existing[3],
            }
        cur = conn.execute(
            "INSERT INTO user_preferences (content, source) VALUES (?, ?)",
            (clean, source),
        )
        conn.commit()
        pref_id = int(cur.lastrowid)
        row = conn.execute(
            "SELECT id, content, source, created_at FROM user_preferences WHERE id = ?",
            (pref_id,),
        ).fetchone()
    return {"id": row[0], "content": row[1], "source": row[2], "created_at": row[3]}


def list_preferences(db_path: Path, limit: int = 20) -> list[dict[str, Any]]:
    init_memory_db(db_path)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, content, source, created_at FROM user_preferences ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        {"id": r[0], "content": r[1], "source": r[2], "created_at": r[3]}
        for r in rows
    ]


def delete_preference(db_path: Path, pref_id: int) -> bool:
    init_memory_db(db_path)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("DELETE FROM user_preferences WHERE id = ?", (pref_id,))
        conn.commit()
    return cur.rowcount > 0


def save_feedback(
    db_path: Path,
    user_message: str,
    assistant_reply: str,
    predicted_intent: str,
    target_intent: str,
    rating: int,
) -> dict[str, Any]:
    init_memory_db(db_path)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO learning_feedback
            (user_message, assistant_reply, predicted_intent, target_intent, rating)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                user_message.strip(),
                assistant_reply.strip()[:800],
                predicted_intent,
                target_intent,
                rating,
            ),
        )
        conn.commit()
        fb_id = int(cur.lastrowid)
    return {"id": fb_id, "rating": rating, "target_intent": target_intent}


def learning_stats(db_path: Path) -> dict[str, Any]:
    init_memory_db(db_path)
    with sqlite3.connect(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM learning_feedback").fetchone()[0]
        positive = conn.execute(
            "SELECT COUNT(*) FROM learning_feedback WHERE rating > 0"
        ).fetchone()[0]
        corrected = conn.execute(
            "SELECT COUNT(*) FROM learning_feedback WHERE rating < 0"
        ).fetchone()[0]
        prefs = conn.execute("SELECT COUNT(*) FROM user_preferences").fetchone()[0]
    return {
        "total_feedback": int(total),
        "positive_feedback": int(positive),
        "corrected_feedback": int(corrected),
        "preferences_count": int(prefs),
    }


def save_chat_message(
    db_path: Path, role: str, content: str, intent: str | None = None
) -> None:
    init_memory_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO chat_history (role, content, intent) VALUES (?, ?, ?)",
            (role, content, intent),
        )
        conn.commit()


def get_chat_history(db_path: Path, limit: int = 20) -> list[dict[str, Any]]:
    init_memory_db(db_path)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, role, content, intent, created_at
            FROM chat_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    rows.reverse()
    return [
        {
            "id": r[0],
            "role": r[1],
            "content": r[2],
            "intent": r[3],
            "created_at": r[4],
        }
        for r in rows
    ]


def clear_chat_history(db_path: Path) -> None:
    init_memory_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM chat_history")
        conn.commit()


def list_docs_files(docs_dir: Path) -> list[dict[str, Any]]:
    docs_dir.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []
    for path in sorted(docs_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(
                {
                    "name": path.name,
                    "size_bytes": path.stat().st_size,
                    "extension": path.suffix.lower(),
                }
            )
    return files


def get_system_info(settings: Settings) -> dict[str, Any]:
    disk = shutil.disk_usage(settings.base_dir)
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    return {
        "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu_cores": os.cpu_count(),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "pytorch_version": torch.__version__,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "docs_count": len(list_docs_files(settings.docs_dir)),
    }
