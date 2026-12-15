"""Funciones del día a día: copias, calendario externo, resumen, avisos, web y ofimática."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import threading
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import httpx

from .tasks import format_task, list_tasks

_ICS_CACHE: dict[str, tuple[float, str]] = {}


def load_env_file(path: Path) -> None:
    """Lee `CLAVE=valor` de data/config.env sin pisar variables ya definidas."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip('"'))


def backup_database(db_path: Path, keep: int = 7) -> Path | None:
    """Una copia por día en data/backups; conserva las últimas `keep`."""
    if not db_path.exists():
        return None
    folder = db_path.parent / "backups"
    folder.mkdir(exist_ok=True)
    target = folder / f"memory-{datetime.now():%Y%m%d}.db"
    if not target.exists():
        source, copy = sqlite3.connect(db_path), sqlite3.connect(target)
        try:
            source.backup(copy)
        finally:
            source.close()
            copy.close()
    for old in sorted(folder.glob("memory-*.db"))[:-keep]:
        old.unlink()
    return target


def parse_ics(text: str) -> list[tuple[datetime, str]]:
    """Eventos (inicio local, título). Los eventos repetitivos no se expanden."""
    events: list[tuple[datetime, str]] = []
    current: dict[str, str] | None = None
    for line in text.replace("\r\n ", "").replace("\n ", "").splitlines():
        if line == "BEGIN:VEVENT":
            current = {}
        elif line == "END:VEVENT" and current is not None:
            raw = current.get("DTSTART", "")
            try:
                if len(raw) == 8:
                    start = datetime.strptime(raw, "%Y%m%d")
                else:
                    start = datetime.strptime(raw[:15], "%Y%m%dT%H%M%S")
                    if raw.endswith("Z"):
                        start = start.replace(tzinfo=timezone.utc).astimezone().replace(tzinfo=None)
                events.append((start, current.get("SUMMARY", "(sin título)").replace("\\,", ",")))
            except ValueError:
                pass
            current = None
        elif current is not None and ":" in line:
            key, value = line.split(":", 1)
            current[key.split(";")[0]] = value
    return sorted(events)


def calendar_events(days: int = 7) -> list[str]:
    """Lee (solo lectura) el calendario indicado en NATHALY_ICS_URL."""
    url = os.environ.get("NATHALY_ICS_URL", "")
    if not url:
        return []
    cached = _ICS_CACHE.get(url)
    if not cached or time.monotonic() - cached[0] > 600:
        try:
            resp = httpx.get(url, timeout=8, follow_redirects=True)
            resp.raise_for_status()
            cached = (time.monotonic(), resp.text)
            _ICS_CACHE[url] = cached
        except httpx.HTTPError:
            return ["(no se pudo leer el calendario)"]
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    return [
        f"{start:%Y-%m-%d %H:%M} {title}"
        for start, title in parse_ics(cached[1])
        if today <= start <= today + timedelta(days=days)
    ]


def daily_summary(db_path: Path, now: datetime | None = None) -> str:
    now = now or datetime.now()
    today = now.strftime("%Y-%m-%d")
    pending = [t for t in list_tasks(db_path) if not t["done"]]
    groups = [
        ("Atrasadas", [t for t in pending if t["due"] and t["due"][:10] < today]),
        ("Hoy", [t for t in pending if t["due"] and t["due"][:10] == today]),
        ("Urgentes", [t for t in pending if t["priority"] == "alta" and not t["due"]]),
    ]
    blocks = [
        f"{name}:\n" + "\n".join(f"- {format_task(t)}" for t in items)
        for name, items in groups
        if items
    ]
    events = [e for e in calendar_events(1) if e.startswith(today)]
    if events:
        blocks.append("Calendario:\n" + "\n".join(f"- {e[11:]}" for e in events))
    return "\n\n".join(blocks)


_TOAST = """
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType=WindowsRuntime] > $null
$x = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent(1)
$t = $x.GetElementsByTagName('text')
$t.Item(0).AppendChild($x.CreateTextNode('Nathaly')) > $null
$t.Item(1).AppendChild($x.CreateTextNode($env:NATHALY_TOAST)) > $null
$app = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe'
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show([Windows.UI.Notifications.ToastNotification]::new($x))
"""


def windows_toast(message: str) -> None:
    # El texto viaja en una variable de entorno: nunca se interpreta como código.
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", _TOAST],
        env={**os.environ, "NATHALY_TOAST": message[:200]},
        capture_output=True,
        timeout=20,
        check=False,
    )


def due_reminders(db_path: Path, sent: set[str], lead_minutes: int = 30) -> list[str]:
    limit = (datetime.now() + timedelta(minutes=lead_minutes)).strftime("%Y-%m-%dT%H:%M")
    messages = []
    for task in list_tasks(db_path):
        key = f"{task['id']}|{task['due']}"
        if not task["done"] and task["due"] and task["due"] <= limit and key not in sent:
            sent.add(key)
            messages.append(f"{task['title']} · {task['due'].replace('T', ' ')}")
    return messages


def start_windows_reminders(db_path: Path) -> None:
    """Con NATHALY_AVISOS=1, avisa aunque el navegador esté cerrado."""
    if os.name != "nt" or os.environ.get("NATHALY_AVISOS") != "1":
        return

    def loop() -> None:
        sent: set[str] = set()
        while True:
            try:
                for message in due_reminders(db_path, sent):
                    windows_toast(message)
            except Exception as exc:  # un fallo puntual no debe parar los avisos
                print(f"Aviso no enviado: {exc}")
            time.sleep(60)

    threading.Thread(target=loop, daemon=True).start()


def web_search(query: str) -> str:
    try:
        from ddgs import DDGS
    except ImportError:
        return "La búsqueda web no está instalada (pip install ddgs)."
    try:
        results = list(DDGS().text(query, max_results=5))
    except Exception as exc:
        return f"La búsqueda web falló: {exc}"
    return "\n".join(
        f"- {r.get('title', '')} ({r.get('href', '')}): {r.get('body', '')[:300]}" for r in results
    ) or "Sin resultados."


def extract_office_text(path: Path) -> str:
    """Texto de .docx, .pptx y .xlsx usando solo la biblioteca estándar."""
    with zipfile.ZipFile(path) as z:
        if sum(i.file_size for i in z.infolist()) > 100 * 1024 * 1024:
            raise ValueError("El documento es demasiado grande al descomprimirlo.")
        names = sorted(z.namelist())
        ext = path.suffix.lower()
        if ext == ".docx":
            parts, block = [n for n in names if n == "word/document.xml"], "p"
        elif ext == ".pptx":
            parts, block = [n for n in names if n.startswith("ppt/slides/slide") and n.endswith(".xml")], "p"
        else:
            return _xlsx_text(z, names)
        lines = []
        for name in parts:
            for element in ElementTree.fromstring(z.read(name)).iter():
                if element.tag.rsplit("}", 1)[-1] == block:
                    text = "".join(c.text or "" for c in element.iter() if c.tag.rsplit("}", 1)[-1] == "t")
                    if text:
                        lines.append(text)
    return "\n".join(lines)


def _xlsx_text(z: zipfile.ZipFile, names: list[str]) -> str:
    def local(element: Any) -> str:
        return element.tag.rsplit("}", 1)[-1]

    shared: list[str] = []
    if "xl/sharedStrings.xml" in names:
        for item in ElementTree.fromstring(z.read("xl/sharedStrings.xml")):
            shared.append("".join(c.text or "" for c in item.iter() if local(c) == "t"))
    lines = []
    for name in (n for n in names if n.startswith("xl/worksheets/sheet")):
        for row in (e for e in ElementTree.fromstring(z.read(name)).iter() if local(e) == "row"):
            cells = []
            for cell in row:
                value = next((c.text or "" for c in cell.iter() if local(c) in ("v", "t")), "")
                if cell.get("t") == "s" and value:
                    value = shared[int(value)]
                cells.append(value)
            lines.append(" | ".join(cells))
    return "\n".join(lines)
