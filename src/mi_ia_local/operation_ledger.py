"""Registro persistente de autorizaciones de un solo uso para Nathaly.

Un estado 'executing' que sobrevive a un fallo NO se reintenta: requiere revisión.
"""
from __future__ import annotations

import json
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

WRITES = frozenset({'crear_tarea', 'guardar_nota', 'completar_tarea'})


class OperationLedger:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.execute('''CREATE TABLE IF NOT EXISTS tool_operations (
                id TEXT PRIMARY KEY,
                tool TEXT NOT NULL,
                args_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN
                    ('pending','rejected','expired','executing','completed','failed')),
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                decided_at REAL,
                finished_at REAL,
                result TEXT,
                label TEXT
            )''')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_tool_operations_status ON tool_operations(status, expires_at)')

    def _connection(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.execute('PRAGMA busy_timeout=10000')
        return closing(conn)

    def propose(self, name: str, args: dict[str, str], ttl: int = 120) -> dict[str, Any]:
        if name not in WRITES:
            raise ValueError('Herramienta no autorizada')
        if not 1 <= ttl <= 600:
            raise ValueError('TTL no válido')
        token = secrets.token_urlsafe(32)
        now = time.time()
        with self._connection() as conn, conn:
            conn.execute('INSERT INTO tool_operations (id,tool,args_json,status,created_at,expires_at) VALUES (?,?,?,?,?,?)',
                         (token, name, json.dumps(args, sort_keys=True, ensure_ascii=False), 'pending', now, now + ttl))
        return {'approval_id': token, 'tool': name, 'arguments': args, 'status': 'pending', 'expires_in_seconds': ttl}

    def pending(self) -> list[dict[str, Any]]:
        now = time.time()
        with self._connection() as conn, conn:
            conn.execute("UPDATE tool_operations SET status='expired', decided_at=? WHERE status='pending' AND expires_at<=?", (now, now))
            rows = conn.execute('SELECT id,tool,args_json,expires_at FROM tool_operations WHERE status=? ORDER BY created_at LIMIT 100', ('pending',)).fetchall()
        return [{'approval_id': r[0], 'tool': r[1], 'arguments': json.loads(r[2]),
                 'expires_in_seconds': max(0, int(r[3]-now)), 'status': 'pending'} for r in rows]

    def decide(self, approval_id: str, approve: bool) -> dict[str, Any]:
        """Reclama atómicamente una acción; una segunda aprobación jamás la reclama."""
        now = time.time()
        with self._connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute('SELECT tool,args_json,status,expires_at FROM tool_operations WHERE id=?', (approval_id,)).fetchone()
            if row is None:
                conn.rollback()
                return {'status': 'expired_or_unknown'}
            tool, args_json, state, expires = row
            if state != 'pending':
                conn.rollback()
                return {'status': state, 'already_processed': True}
            if expires <= now:
                conn.execute("UPDATE tool_operations SET status='expired', decided_at=? WHERE id=?", (now, approval_id))
                conn.commit()
                return {'status': 'expired_or_unknown'}
            state = 'executing' if approve else 'rejected'
            conn.execute('UPDATE tool_operations SET status=?, decided_at=? WHERE id=? AND status=?',
                         (state, now, approval_id, 'pending'))
            conn.commit()
        if not approve:
            return {'status': 'rejected'}
        return {'status': 'claimed', 'tool': tool, 'arguments': json.loads(args_json)}

    def finish(self, approval_id: str, result: str, label: str, *, failed: bool = False) -> None:
        with self._connection() as conn, conn:
            conn.execute("UPDATE tool_operations SET status=?, result=?, label=?, finished_at=? WHERE id=? AND status='executing'",
                         ('failed' if failed else 'completed', result[:4000], label[:200], time.time(), approval_id))

    def history(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute('SELECT id,tool,status,created_at,decided_at,finished_at,label FROM tool_operations ORDER BY created_at DESC LIMIT ?',
                                (max(1, min(limit, 100)),)).fetchall()
        return [dict(zip(('approval_id','tool','status','created_at','decided_at','finished_at','label'), row)) for row in rows]
