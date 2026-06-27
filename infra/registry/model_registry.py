import json
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)


class RegistryDatabase:
    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._local = threading.local()
        self._lock = threading.Lock()
        self._init_db()

    @property
    def _conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA foreign_keys=ON")
        return self._local.conn

    def _init_db(self) -> None:
        with self._lock:
            conn = sqlite3.connect(self._db_path, check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS models (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    source TEXT NOT NULL,
                    architecture TEXT NOT NULL,
                    quantization TEXT NOT NULL DEFAULT 'fp16',
                    status TEXT NOT NULL DEFAULT 'pending',
                    components TEXT NOT NULL DEFAULT '[]',
                    metadata TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS checkpoints (
                    id TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    path TEXT NOT NULL,
                    metrics TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS model_tags (
                    model_id TEXT NOT NULL,
                    tag TEXT NOT NULL,
                    PRIMARY KEY (model_id, tag),
                    FOREIGN KEY (model_id) REFERENCES models(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_models_name ON models(name);
                CREATE INDEX IF NOT EXISTS idx_models_status ON models(status);
                CREATE INDEX IF NOT EXISTS idx_checkpoints_model ON checkpoints(model_id);
            """)
            conn.commit()
            conn.close()

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        return self._conn.execute(sql, params)

    def executemany(self, sql: str, params: list) -> sqlite3.Cursor:
        return self._conn.executemany(sql, params)

    def commit(self) -> None:
        self._conn.commit()

    def close(self) -> None:
        if hasattr(self._local, "conn") and self._local.conn:
            self._local.conn.close()
            self._local.conn = None


class ModelRegistry:
    def __init__(self, db: Optional[RegistryDatabase] = None) -> None:
        self._db = db or RegistryDatabase()

    def register_model(
        self,
        name: str,
        source: str,
        architecture: str,
        quantization: str = "fp16",
        components: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        model_id = str(uuid4())
        comps = json.dumps(components or [])
        meta = json.dumps(metadata or {})
        self._db.execute(
            "INSERT INTO models (id, name, source, architecture, quantization, status, components, metadata, created_at, updated_at) VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)",
            (model_id, name, source, architecture, quantization, comps, meta, now, now),
        )
        self._db.commit()
        return self._row_to_dict(self._db.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone())

    def get_model(self, model_id: str) -> Optional[dict[str, Any]]:
        row = self._db.execute("SELECT * FROM models WHERE id=?", (model_id,)).fetchone()
        if row is None:
            return None
        result = self._row_to_dict(row)
        result["checkpoints"] = self.list_checkpoints(model_id)
        result["tags"] = self.list_tags(model_id)
        return result

    def get_model_by_name(self, name: str) -> Optional[dict[str, Any]]:
        row = self._db.execute("SELECT * FROM models WHERE name=?", (name,)).fetchone()
        if row is None:
            return None
        result = self._row_to_dict(row)
        result["checkpoints"] = self.list_checkpoints(result["id"])
        result["tags"] = self.list_tags(result["id"])
        return result

    def update_model(self, model_id: str, **updates: Any) -> Optional[dict[str, Any]]:
        existing = self.get_model(model_id)
        if existing is None:
            return None
        allowed = {"name", "source", "architecture", "quantization", "status", "components", "metadata"}
        fields = []
        params = []
        for key, value in updates.items():
            if key in allowed:
                if key in ("components", "metadata"):
                    value = json.dumps(value)
                fields.append(f"{key}=?")
                params.append(value)
        if not fields:
            return existing
        fields.append("updated_at=?")
        params.append(datetime.now(timezone.utc).isoformat())
        params.append(model_id)
        self._db.execute(f"UPDATE models SET {', '.join(fields)} WHERE id=?", tuple(params))
        self._db.commit()
        return self.get_model(model_id)

    def delete_model(self, model_id: str) -> bool:
        existing = self.get_model(model_id)
        if existing is None:
            return False
        self._db.execute("DELETE FROM checkpoints WHERE model_id=?", (model_id,))
        self._db.execute("DELETE FROM model_tags WHERE model_id=?", (model_id,))
        self._db.execute("DELETE FROM models WHERE id=?", (model_id,))
        self._db.commit()
        return True

    def set_model_status(self, model_id: str, status: str) -> Optional[dict[str, Any]]:
        valid = {"pending", "loading", "ready", "error", "unloaded"}
        if status not in valid:
            raise ValueError(f"Invalid status: {status}. Must be one of {valid}")
        return self.update_model(model_id, status=status)

    def list_models(
        self, status: Optional[str] = None, architecture: Optional[str] = None, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM models WHERE 1=1"
        params: list[Any] = []
        if status:
            query += " AND status=?"
            params.append(status)
        if architecture:
            query += " AND architecture=?"
            params.append(architecture)
        query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        rows = self._db.execute(query, tuple(params)).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def search_models(self, query_str: str, limit: int = 20) -> list[dict[str, Any]]:
        pattern = f"%{query_str}%"
        rows = self._db.execute(
            "SELECT * FROM models WHERE name LIKE ? OR source LIKE ? OR architecture LIKE ? LIMIT ?",
            (pattern, pattern, pattern, limit),
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def add_checkpoint(
        self, model_id: str, path: str, version: Optional[int] = None, metrics: Optional[dict[str, Any]] = None
    ) -> Optional[dict[str, Any]]:
        existing = self.get_model(model_id)
        if existing is None:
            return None
        ckpt_id = str(uuid4())
        now = datetime.now(timezone.utc).isoformat()
        if version is None:
            last = self._db.execute(
                "SELECT MAX(version) as mv FROM checkpoints WHERE model_id=?", (model_id,)
            ).fetchone()
            version = (last["mv"] or 0) + 1
        self._db.execute(
            "INSERT INTO checkpoints (id, model_id, version, path, metrics, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (ckpt_id, model_id, version, path, json.dumps(metrics or {}), now),
        )
        self._db.commit()
        return self._row_to_dict(self._db.execute("SELECT * FROM checkpoints WHERE id=?", (ckpt_id,)).fetchone())

    def list_checkpoints(self, model_id: str) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT * FROM checkpoints WHERE model_id=? ORDER BY version DESC", (model_id,)
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_checkpoint(self, checkpoint_id: str) -> Optional[dict[str, Any]]:
        row = self._db.execute("SELECT * FROM checkpoints WHERE id=?", (checkpoint_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def delete_checkpoint(self, checkpoint_id: str) -> bool:
        row = self._db.execute("SELECT id FROM checkpoints WHERE id=?", (checkpoint_id,)).fetchone()
        if row is None:
            return False
        self._db.execute("DELETE FROM checkpoints WHERE id=?", (checkpoint_id,))
        self._db.commit()
        return True

    def add_tag(self, model_id: str, tag: str) -> bool:
        existing = self.get_model(model_id)
        if existing is None:
            return False
        try:
            self._db.execute("INSERT INTO model_tags (model_id, tag) VALUES (?, ?)", (model_id, tag))
            self._db.commit()
            return True
        except sqlite3.IntegrityError:
            return False

    def remove_tag(self, model_id: str, tag: str) -> bool:
        cur = self._db.execute("DELETE FROM model_tags WHERE model_id=? AND tag=?", (model_id, tag))
        self._db.commit()
        return cur.rowcount > 0

    def list_tags(self, model_id: str) -> list[str]:
        rows = self._db.execute("SELECT tag FROM model_tags WHERE model_id=?", (model_id,)).fetchall()
        return [r["tag"] for r in rows]

    def get_models_by_tag(self, tag: str) -> list[dict[str, Any]]:
        rows = self._db.execute(
            "SELECT m.* FROM models m JOIN model_tags t ON m.id=t.model_id WHERE t.tag=? ORDER BY m.created_at DESC",
            (tag,),
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        for field in ("components", "metadata", "metrics"):
            if field in d and isinstance(d[field], str):
                try:
                    d[field] = json.loads(d[field])
                except (json.JSONDecodeError, TypeError):
                    pass
        return d

    def close(self) -> None:
        self._db.close()
