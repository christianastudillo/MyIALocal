"""Fechas y horas escritas en español: "el viernes a las 10", "mañana", "en 2 horas"."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timedelta

_DAYS = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]
_MONTHS = [
    "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
    "agosto", "septiembre", "octubre", "noviembre", "diciembre",
]


def _plain(text: str) -> str:
    """Minúsculas y sin tildes, conservando la longitud para poder recortar el original."""
    return "".join(unicodedata.normalize("NFD", c)[0] for c in text).lower()


def parse_when(text: str, now: datetime | None = None) -> tuple[str, str | None]:
    """Devuelve (texto sin la fecha, fecha ISO 'AAAA-MM-DDTHH:MM' o None)."""
    now = now or datetime.now()
    plain = _plain(text)
    spans: list[tuple[int, int]] = []

    def take(pattern: str) -> re.Match[str] | None:
        for m in re.finditer(pattern, plain):
            if not any(a < m.end() and m.start() < b for a, b in spans):
                spans.append(m.span())
                return m
        return None

    rel = take(r"\b(?:en|dentro de)\s+(\d{1,3})\s+(minutos?|horas?|dias?|semanas?)\b")
    hour = minute = None
    clock = take(
        r"\ba\s+las?\s+(\d{1,2})(?::(\d{2}))?"
        r"(?:\s*(am|pm)\b|\s+de\s+la\s+(manana|tarde|noche))?"
    )
    if clock:
        hour, minute = int(clock[1]), int(clock[2] or 0)
        part = clock[3] or clock[4]
        if part in ("pm", "tarde", "noche") and hour < 12:
            hour += 12
        if part in ("am", "manana") and hour == 12:
            hour = 0
        if hour > 23 or minute > 59:
            return text.strip(), None

    day = None
    try:
        if m := take(r"\bpasado\s+manana\b"):
            day = now + timedelta(days=2)
        elif m := take(r"(?<!la )\bmanana\b"):
            day = now + timedelta(days=1)
        elif m := take(r"\bhoy\b"):
            day = now
        elif m := take(r"\b(?:el\s+|este\s+|proximo\s+|el\s+proximo\s+)?(" + "|".join(_DAYS) + r")\b"):
            ahead = (_DAYS.index(m[1]) - now.weekday()) % 7 or 7
            day = now + timedelta(days=ahead)
        elif m := take(r"\b(?:el\s+)?(\d{1,2})\s+de\s+(" + "|".join(_MONTHS) + r")(?:\s+(?:de|del)\s+(\d{4}))?\b"):
            day = datetime(int(m[3] or now.year), _MONTHS.index(m[2]) + 1, int(m[1]))
            if not m[3] and day.date() < now.date():
                day = day.replace(year=day.year + 1)
        elif m := take(r"\b(?:el\s+)?(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b"):
            day = datetime(int(m[3] or now.year), int(m[2]), int(m[1]))
            if not m[3] and day.date() < now.date():
                day = day.replace(year=day.year + 1)
    except ValueError:
        return text.strip(), None

    when = None
    if rel:
        amount, unit = int(rel[1]), rel[2]
        key = {"m": "minutes", "h": "hours", "d": "days", "s": "weeks"}[unit[0]]
        when = now + timedelta(**{key: amount})
        if hour is not None and key in ("days", "weeks"):
            when = when.replace(hour=hour, minute=minute)
    elif day is not None:
        when = day.replace(hour=9 if hour is None else hour, minute=minute or 0)
    elif hour is not None:
        when = now.replace(hour=hour, minute=minute)
        if when <= now:
            when += timedelta(days=1)

    if when is None:
        return text.strip(), None
    for a, b in sorted(spans, reverse=True):
        text = text[:a] + " " + text[b:]
    title = " ".join(text.split()).strip(" ,.;:-")
    title = re.sub(r"\s+(?:para|el|a)$", "", title, flags=re.IGNORECASE)
    title = re.sub(r"^(?:que|de)\s+", "", title, flags=re.IGNORECASE)
    return title, when.strftime("%Y-%m-%dT%H:%M")
