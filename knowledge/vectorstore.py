"""SQLite backed storage + in-memory numpy similarity search."""
import json
import os
import shutil
import sqlite3
import threading
import time
import uuid

import numpy as np

from config import DB_PATH, DEFAULT_SETTINGS, UPLOAD_DIR

_WRITE_LOCK = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS knowledge_bases (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT DEFAULT '',
    embed_model TEXT DEFAULT '',
    chat_model TEXT DEFAULT '',
    chunk_size INTEGER DEFAULT 500,
    overlap INTEGER DEFAULT 50,
    top_k INTEGER DEFAULT 5,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    kb_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    kind TEXT DEFAULT '文本',
    size INTEGER DEFAULT 0,
    status TEXT DEFAULT 'processing',
    error TEXT DEFAULT '',
    note TEXT DEFAULT '',
    chars INTEGER DEFAULT 0,
    chunk_count INTEGER DEFAULT 0,
    created_at REAL,
    FOREIGN KEY(kb_id) REFERENCES knowledge_bases(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    kb_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    idx INTEGER DEFAULT 0,
    text TEXT NOT NULL,
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_chunks_kb ON chunks(kb_id);
CREATE INDEX IF NOT EXISTS idx_docs_kb ON documents(kb_id);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""


def _connect():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    with _connect() as conn:
        conn.executescript(SCHEMA)
        for key, value in DEFAULT_SETTINGS.items():
            conn.execute("INSERT OR IGNORE INTO settings(key, value) VALUES(?,?)", (key, json.dumps(value, ensure_ascii=False)))
        conn.commit()


def _kb_dir(kb_id: str) -> str:
    d = os.path.join(UPLOAD_DIR, kb_id)
    os.makedirs(d, exist_ok=True)
    return d


def create_kb(name, description="", embed_model="", chat_model="", chunk_size=500, overlap=50, top_k=5):
    kb_id = uuid.uuid4().hex[:12]
    with _WRITE_LOCK, _connect() as conn:
        conn.execute(
            "INSERT INTO knowledge_bases(id,name,description,embed_model,chat_model,chunk_size,overlap,top_k,created_at)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (kb_id, name.strip(), description, embed_model, chat_model, chunk_size, overlap, top_k, time.time()),
        )
        conn.commit()
    _kb_dir(kb_id)
    return kb_id


def update_kb(kb_id, **fields):
    allowed = {"name", "description", "embed_model", "chat_model", "chunk_size", "overlap", "top_k"}
    pairs = {k: v for k, v in fields.items() if k in allowed}
    if not pairs:
        return
    set_clause = ", ".join(f"{k}=?" for k in pairs)
    with _WRITE_LOCK, _connect() as conn:
        conn.execute(f"UPDATE knowledge_bases SET {set_clause} WHERE id=?", (*pairs.values(), kb_id))
        conn.commit()


def get_kb(kb_id):
    with _connect() as conn:
        row = conn.execute("SELECT * FROM knowledge_bases WHERE id=?", (kb_id,)).fetchone()
        if not row:
            return None
        kb = dict(row)
        kb["doc_count"] = conn.execute("SELECT COUNT(*) FROM documents WHERE kb_id=?", (kb_id,)).fetchone()[0]
        kb["chunk_count"] = conn.execute("SELECT COUNT(*) FROM chunks WHERE kb_id=?", (kb_id,)).fetchone()[0]
        kb["chars"] = conn.execute("SELECT COALESCE(SUM(chars),0) FROM documents WHERE kb_id=?", (kb_id,)).fetchone()[0]
        kb["indexed_docs"] = sum(1 for d in _list_docs(conn, kb_id) if d["status"] == "indexed")
        return kb


def list_kbs():
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM knowledge_bases ORDER BY created_at DESC").fetchall()
        out = []
        for row in rows:
            kb = dict(row)
            kb["doc_count"] = conn.execute("SELECT COUNT(*) FROM documents WHERE kb_id=?", (kb["id"],)).fetchone()[0]
            kb["indexed_docs"] = conn.execute(
                "SELECT COUNT(*) FROM documents WHERE kb_id=? AND status='indexed'", (kb["id"],)
            ).fetchone()[0]
            kb["chunk_count"] = conn.execute("SELECT COUNT(*) FROM chunks WHERE kb_id=?", (kb["id"],)).fetchone()[0]
            out.append(kb)
        return out


def delete_kb(kb_id):
    with _WRITE_LOCK, _connect() as conn:
        conn.execute("DELETE FROM knowledge_bases WHERE id=?", (kb_id,))
        conn.commit()
    shutil.rmtree(os.path.join(UPLOAD_DIR, kb_id), ignore_errors=True)


def _list_docs(conn, kb_id):
    return [dict(r) for r in conn.execute("SELECT * FROM documents WHERE kb_id=? ORDER BY created_at DESC", (kb_id,)).fetchall()]


def list_documents(kb_id):
    with _connect() as conn:
        return _list_docs(conn, kb_id)


def get_document(doc_id):
    with _connect() as conn:
        return conn.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()


def add_document(kb_id, filename, kind, size):
    doc_id = uuid.uuid4().hex[:12]
    with _WRITE_LOCK, _connect() as conn:
        conn.execute(
            "INSERT INTO documents(id,kb_id,filename,kind,size,created_at) VALUES(?,?,?,?,?,?)",
            (doc_id, kb_id, filename, kind, size, time.time()),
        )
        conn.commit()
    return doc_id


def update_document(doc_id, **fields):
    allowed = {"status", "error", "note", "chars", "chunk_count", "kind"}
    pairs = {k: v for k, v in fields.items() if k in allowed}
    if not pairs:
        return
    set_clause = ", ".join(f"{k}=?" for k in pairs)
    with _WRITE_LOCK, _connect() as conn:
        conn.execute(f"UPDATE documents SET {set_clause} WHERE id=?", (*pairs.values(), doc_id))
        conn.commit()


def delete_document(doc_id):
    with _WRITE_LOCK, _connect() as conn:
        conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
        conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
        conn.commit()


def clear_documents(kb_id):
    with _WRITE_LOCK, _connect() as conn:
        conn.execute("DELETE FROM documents WHERE kb_id=?", (kb_id,))
        conn.execute("DELETE FROM chunks WHERE kb_id=?", (kb_id,))
        conn.commit()


def add_chunks(kb_id, doc_id, texts, embeddings):
    """embeddings: np.ndarray or None"""
    rows = []
    if embeddings is not None:
        embeddings = np.asarray(embeddings, dtype=np.float32)
    for idx, t in enumerate(texts):
        blob = None
        if embeddings is not None and idx < len(embeddings):
            blob = embeddings[idx].astype(np.float32).tobytes()
        rows.append((uuid.uuid4().hex[:16], kb_id, doc_id, idx, t, blob))
    with _WRITE_LOCK, _connect() as conn:
        conn.executemany("INSERT INTO chunks(id,kb_id,doc_id,idx,text,embedding) VALUES(?,?,?,?,?,?)", rows)
        conn.commit()


def list_chunks(kb_id, doc_id=None, limit=200):
    with _connect() as conn:
        if doc_id:
            rows = conn.execute(
                "SELECT id,doc_id,idx,text FROM chunks WHERE kb_id=? AND doc_id=? ORDER BY idx LIMIT ?",
                (kb_id, doc_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id,doc_id,idx,text FROM chunks WHERE kb_id=? ORDER BY idx LIMIT ?", (kb_id, limit)
            ).fetchall()
    return [dict(r) for r in rows]


def count_chunks(kb_id):
    with _connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM chunks WHERE kb_id=?", (kb_id,)).fetchone()[0]


def search_chunks(embedder, kb_id, query, top_k=5, min_score=0.0):
    """Return top-k chunks by cosine similarity."""
    with _connect() as conn:
        rows = conn.execute("SELECT id,doc_id,idx,text,embedding FROM chunks WHERE kb_id=?", (kb_id,)).fetchall()
    if not rows:
        return []
    vecs, metas = [], []
    for r in rows:
        emb = r["embedding"]
        if emb:
            vecs.append(np.frombuffer(emb, dtype=np.float32))
        metas.append((r["id"], r["doc_id"], r["idx"], r["text"]))
    if not vecs:
        return []
    matrix = np.stack(vecs).astype(np.float32)
    q = np.asarray(embedder.embed([query])[0], dtype=np.float32)
    q_norm = np.linalg.norm(q)
    if q_norm == 0:
        return []
    scores = (matrix @ q) / q_norm
    order = np.argsort(-scores)[: max(1, top_k)]
    results = []
    for i in order:
        score = float(scores[i])
        if score < min_score:
            continue
        cid, doc_id, idx, text = metas[i]
        results.append({"id": cid, "doc_id": doc_id, "idx": idx, "text": text, "score": score})
    return results


def get_settings():
    with _connect() as conn:
        rows = conn.execute("SELECT key,value FROM settings").fetchall()
    data = dict(DEFAULT_SETTINGS)
    for r in rows:
        try:
            data[r["key"]] = json.loads(r["value"])
        except Exception:
            data[r["key"]] = r["value"]
    return data


def save_settings(patch: dict):
    allowed = set(DEFAULT_SETTINGS.keys())
    with _WRITE_LOCK, _connect() as conn:
        for k, v in patch.items():
            if k in allowed:
                conn.execute(
                    "INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (k, json.dumps(v, ensure_ascii=False)),
                )
        conn.commit()


def dashboard_stats():
    with _connect() as conn:
        return {
            "kb_count": conn.execute("SELECT COUNT(*) FROM knowledge_bases").fetchone()[0],
            "doc_count": conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
            "chunk_count": conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
            "indexed_docs": conn.execute("SELECT COUNT(*) FROM documents WHERE status='indexed'").fetchone()[0],
        }