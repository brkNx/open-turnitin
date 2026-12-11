"""SQLite storage and Winnowing fingerprint index for the local repository & scan history."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.parser import tokenize_with_offsets

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "open_turnitin.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection and ensure schema exists."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    _init_schema(conn)
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            filename TEXT,
            text TEXT NOT NULL,
            word_count INTEGER NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS fingerprints (
            hash TEXT NOT NULL,
            doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            token_pos INTEGER NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_fingerprints_hash ON fingerprints(hash);
        CREATE INDEX IF NOT EXISTS idx_fingerprints_doc ON fingerprints(doc_id);

        CREATE TABLE IF NOT EXISTS reports (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            similarity_score REAL NOT NULL,
            ai_score REAL NOT NULL,
            word_count INTEGER NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    conn.commit()


def _kgram_hash(gram: tuple[str, ...]) -> str:
    joined = " ".join(gram).encode("utf-8")
    return hashlib.blake2b(joined, digest_size=8).hexdigest()


def winnow_fingerprints(
    words: list[str],
    k: int = 5,
    window: int = 4,
) -> list[tuple[str, int]]:
    """Compute Winnowing (Schleimer et al.) fingerprints: (hash, token_start_pos)."""
    if len(words) < k:
        return []

    hashes = [_kgram_hash(tuple(words[i : i + k])) for i in range(len(words) - k + 1)]
    if len(hashes) <= window:
        min_idx = min(range(len(hashes)), key=lambda idx: (hashes[idx], -idx))
        return [(hashes[min_idx], min_idx)]

    selected: list[tuple[str, int]] = []
    last_picked = -1
    for start in range(len(hashes) - window + 1):
        win = hashes[start : start + window]
        # Rightmost minimum on tie
        rel_min = 0
        min_val = win[0]
        for idx in range(1, window):
            if win[idx] <= min_val:
                min_val = win[idx]
                rel_min = idx
        abs_idx = start + rel_min
        if abs_idx != last_picked:
            selected.append((min_val, abs_idx))
            last_picked = abs_idx
    return selected


def add_document(
    title: str,
    text: str,
    filename: str | None = None,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Store document and index its Winnowing fingerprints."""
    tokens = tokenize_with_offsets(text)
    words = [t[0] for t in tokens]
    fps = winnow_fingerprints(words)
    created_at = _utc_now()

    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO documents (title, filename, text, word_count, created_at) VALUES (?, ?, ?, ?, ?)",
            (title, filename or "", text, len(words), created_at),
        )
        doc_id = int(cur.lastrowid)
        if fps:
            conn.executemany(
                "INSERT INTO fingerprints (hash, doc_id, token_pos) VALUES (?, ?, ?)",
                [(h, doc_id, pos) for h, pos in fps],
            )
        conn.commit()
        return {
            "id": doc_id,
            "title": title,
            "filename": filename or "",
            "word_count": len(words),
            "fingerprint_count": len(fps),
            "created_at": created_at,
        }
    finally:
        conn.close()


def list_documents(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT id, title, filename, word_count, created_at FROM documents ORDER BY id DESC"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def delete_document(doc_id: int, db_path: Path = DB_PATH) -> bool:
    conn = get_connection(db_path)
    try:
        cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def count_documents(db_path: Path = DB_PATH) -> int:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT COUNT(*) AS c FROM documents").fetchone()
        return int(row["c"]) if row else 0
    finally:
        conn.close()


def query_candidate_docs(
    hashes: list[str],
    limit: int = 15,
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    """Return top candidate documents ranked by shared Winnowing fingerprint count."""
    if not hashes:
        return []

    unique_hashes = list(dict.fromkeys(hashes))
    conn = get_connection(db_path)
    try:
        counts: dict[int, int] = {}
        chunk_size = 400
        for i in range(0, len(unique_hashes), chunk_size):
            chunk = unique_hashes[i : i + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"SELECT doc_id, COUNT(*) AS hits FROM fingerprints WHERE hash IN ({placeholders}) GROUP BY doc_id",
                chunk,
            ).fetchall()
            for r in rows:
                did = int(r["doc_id"])
                counts[did] = counts.get(did, 0) + int(r["hits"])

        if not counts:
            return []

        top_ids = [
            did for did, _ in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:limit]
        ]
        placeholders = ",".join("?" for _ in top_ids)
        docs = conn.execute(
            f"SELECT id, title, filename, text, word_count, created_at FROM documents WHERE id IN ({placeholders})",
            top_ids,
        ).fetchall()
        doc_map = {int(d["id"]): dict(d) for d in docs}
        results = []
        for did in top_ids:
            if did in doc_map:
                d = doc_map[did]
                d["fingerprint_hits"] = counts[did]
                results.append(d)
        return results
    finally:
        conn.close()


def save_report(report: dict[str, Any], db_path: Path = DB_PATH) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT OR REPLACE INTO reports
            (id, title, similarity_score, ai_score, word_count, payload_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report["id"],
                report["title"],
                float(report["similarity"]["overall_score"]),
                float(report["ai_detection"]["overall_score"]),
                int(report["word_count"]),
                json.dumps(report, ensure_ascii=False),
                report["created_at"],
            ),
        )
        conn.commit()
    finally:
        conn.close()


def list_reports(limit: int = 50, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT id, title, similarity_score, ai_score, word_count, created_at
            FROM reports
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_report(report_id: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT payload_json FROM reports WHERE id = ?",
            (report_id,),
        ).fetchone()
        if not row:
            return None
        return json.loads(row["payload_json"])
    finally:
        conn.close()
