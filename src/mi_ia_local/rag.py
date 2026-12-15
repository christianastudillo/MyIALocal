"""Motor RAG local: lectura, fragmentación e indexación de documentos en SQLite."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from .neural_net import normalize_text

SUPPORTED_EXTENSIONS = {".txt", ".md", ".py", ".json", ".csv", ".pdf", ".log", ".docx", ".pptx", ".xlsx"}

# Palabras tan comunes que no ayudan a decidir qué fragmento es relevante.
_STOPWORDS = frozenset(
    "de la el en que los las un una unos unas por con para del al se su sus lo le les "
    "es son como mas pero este esta esto ese esa eso mi mis tu tus me te nos ya muy "
    "hay ser fue sobre entre cuando donde cual cuales quien".split()
)

# Fragmentos ya leídos y parseados: {ruta_db: (firma, filas)}.
_CHUNK_CACHE: dict[str, tuple[tuple[Any, ...], list[tuple[Any, ...]]]] = {}


def _load_chunks(db_path: Path) -> list[tuple[Any, ...]]:
    """Devuelve los fragmentos parseados y solo relee SQLite si cambiaron los documentos."""
    with sqlite3.connect(db_path) as conn:
        signature = conn.execute(
            "SELECT COUNT(*), MAX(id), (SELECT group_concat(file_hash) FROM documents) FROM chunks"
        ).fetchone()
        key = str(db_path)
        cached = _CHUNK_CACHE.get(key)
        if cached and cached[0] == signature:
            return cached[1]
        rows = conn.execute(
            """
            SELECT d.filename, d.filepath, c.chunk_index, c.text, c.token_counts, c.embedding
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id
            """
        ).fetchall()
    parsed = [
        (r[0], r[1], r[2], r[3], json.loads(r[4]), json.loads(r[5]) if r[5] else None)
        for r in rows
    ]
    _CHUNK_CACHE[key] = (signature, parsed)
    return parsed


@dataclass
class SearchHit:
    filename: str
    filepath: str
    chunk_index: int
    text: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "filepath": self.filepath,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "score": round(self.score, 4),
        }


def init_rag_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filepath TEXT UNIQUE NOT NULL,
                filename TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                token_counts TEXT NOT NULL,
                embedding TEXT,
                FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id)")
        conn.commit()


def extract_text_from_file(path: Path) -> str:
    """Extrae texto plano de archivos de texto o PDF."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    if ext in (".docx", ".pptx", ".xlsx"):
        from .extras import extract_office_text

        return extract_office_text(path).strip()
    return path.read_text(encoding="utf-8", errors="replace").strip()


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> list[str]:
    """Divide texto largo en fragmentos manejables con solapamiento."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        end = start + chunk_size
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def _tokenize_for_rag(text: str) -> list[str]:
    norm = normalize_text(text)
    return [tok for tok in norm.split() if len(tok) >= 2]


def _cosine_dense(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def index_file(
    file_path: Path,
    db_path: Path,
    embed_fn: Any | None = None,
) -> dict[str, Any]:
    """Indexa o actualiza un único documento en SQLite."""
    init_rag_db(db_path)
    resolved = file_path.resolve()
    if not resolved.exists() or resolved.suffix.lower() not in SUPPORTED_EXTENSIONS:
        return {"filepath": str(resolved), "status": "skipped", "chunks": 0}

    try:
        content = extract_text_from_file(resolved)
    except Exception:  # un archivo dañado no debe impedir que arranque la app
        return {"filepath": str(resolved), "status": "error", "chunks": 0}
    file_hash = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()
    chunks = chunk_text(content)

    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        existing = conn.execute(
            "SELECT id, file_hash, chunk_count FROM documents WHERE filepath = ?",
            (str(resolved),),
        ).fetchone()

        if existing and existing[1] == file_hash:
            return {
                "filepath": str(resolved),
                "status": "unchanged",
                "chunks": int(existing[2]),
            }

        if existing:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (existing[0],))
            conn.execute(
                """
                UPDATE documents
                SET file_hash = ?, chunk_count = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (file_hash, len(chunks), existing[0]),
            )
            doc_id = int(existing[0])
        else:
            cur = conn.execute(
                """
                INSERT INTO documents (filepath, filename, file_hash, chunk_count)
                VALUES (?, ?, ?, ?)
                """,
                (str(resolved), resolved.name, file_hash, len(chunks)),
            )
            doc_id = int(cur.lastrowid)

        for idx, piece in enumerate(chunks):
            counts = dict(Counter(_tokenize_for_rag(piece)))
            emb_json: str | None = None
            if embed_fn is not None:
                try:
                    vec = embed_fn(piece)
                    if vec:
                        emb_json = json.dumps(vec)
                except Exception:
                    emb_json = None
            conn.execute(
                """
                INSERT INTO chunks (doc_id, chunk_index, text, token_counts, embedding)
                VALUES (?, ?, ?, ?, ?)
                """,
                (doc_id, idx, piece, json.dumps(counts), emb_json),
            )
        conn.commit()

    return {"filepath": str(resolved), "status": "indexed", "chunks": len(chunks)}


def index_directory(
    docs_dir: Path,
    db_path: Path,
    embed_fn: Any | None = None,
) -> list[dict[str, Any]]:
    """Indexa todos los documentos soportados dentro de `docs_dir`."""
    init_rag_db(db_path)
    docs_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for path in sorted(docs_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            results.append(index_file(path, db_path, embed_fn=embed_fn))
    return results


def list_documents(db_path: Path) -> list[dict[str, Any]]:
    init_rag_db(db_path)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT filename, filepath, chunk_count, updated_at
            FROM documents
            ORDER BY updated_at DESC
            """
        ).fetchall()
    return [
        {
            "filename": r[0],
            "filepath": r[1],
            "chunk_count": int(r[2]),
            "updated_at": r[3],
        }
        for r in rows
    ]


def search_documents(
    query: str,
    db_path: Path,
    top_k: int = 4,
    embed_fn: Any | None = None,
) -> list[SearchHit]:
    """Busca los fragmentos más relevantes usando similitud léxica TF-IDF + embeddings si hay."""
    init_rag_db(db_path)
    query_tokens = [t for t in _tokenize_for_rag(query) if t not in _STOPWORDS]
    if not query_tokens:
        return []

    rows = _load_chunks(db_path)
    if not rows:
        return []

    query_emb: list[float] | None = None
    if embed_fn is not None and any(r[5] is not None for r in rows):
        try:
            query_emb = embed_fn(query)
        except Exception:
            query_emb = None

    total_chunks = len(rows)
    df: Counter[str] = Counter()
    for row in rows:
        df.update(row[4].keys())

    query_tf = Counter(query_tokens)
    hits: list[SearchHit] = []
    for filename, filepath, chunk_index, text, doc_tf, emb in rows:
        lexical_score = 0.0
        doc_len = max(1, sum(doc_tf.values()))
        for tok, q_cnt in query_tf.items():
            if tok in doc_tf:
                idf = math.log(1.0 + (total_chunks + 1.0) / (df[tok] + 1.0))
                tf = doc_tf[tok] / math.sqrt(doc_len)
                lexical_score += tf * idf * q_cnt

        dense_score = 0.0
        if query_emb and emb:
            dense_score = max(0.0, _cosine_dense(query_emb, emb))

        score = lexical_score + (2.0 * dense_score if dense_score > 0 else 0.0)
        if score > 0:
            hits.append(
                SearchHit(
                    filename=filename,
                    filepath=filepath,
                    chunk_index=int(chunk_index),
                    text=text,
                    score=score,
                )
            )

    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:top_k]
