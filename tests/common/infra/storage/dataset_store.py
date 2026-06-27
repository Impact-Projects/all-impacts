import hashlib
import json
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Optional, Union
from uuid import uuid4

logger = logging.getLogger(__name__)


class DatasetStore:
    def __init__(self, db_path: str = ":memory:", storage_path: Optional[str] = None) -> None:
        self._db_path = db_path
        self._storage_path = Path(storage_path or "dataset_store")
        self._storage_path.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        conn = self._conn()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS datasets (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT DEFAULT '',
                format TEXT NOT NULL DEFAULT 'jsonl',
                record_count INTEGER DEFAULT 0,
                size_bytes INTEGER DEFAULT 0,
                checksum TEXT DEFAULT '',
                metadata TEXT DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS dataset_records (
                id TEXT PRIMARY KEY,
                dataset_id TEXT NOT NULL,
                index INTEGER NOT NULL,
                data TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_records_dataset ON dataset_records(dataset_id);
            CREATE INDEX IF NOT EXISTS idx_datasets_name ON datasets(name);
        """)
        conn.commit()
        conn.close()

    def create_dataset(
        self, name: str, description: str = "", format: str = "jsonl", metadata: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        dataset_id = str(uuid4())
        with self._lock:
            conn = self._conn()
            conn.execute(
                "INSERT INTO datasets (id, name, description, format, metadata, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (dataset_id, name, description, format, json.dumps(metadata or {}), now, now),
            )
            conn.commit()
            conn.close()
        return self.get_dataset(dataset_id)

    def get_dataset(self, dataset_id: str) -> Optional[dict[str, Any]]:
        conn = self._conn()
        row = conn.execute("SELECT * FROM datasets WHERE id=?", (dataset_id,)).fetchone()
        conn.close()
        if row is None:
            return None
        return self._row_to_dict(row)

    def get_dataset_by_name(self, name: str) -> Optional[dict[str, Any]]:
        conn = self._conn()
        row = conn.execute("SELECT * FROM datasets WHERE name=?", (name,)).fetchone()
        conn.close()
        if row is None:
            return None
        return self._row_to_dict(row)

    def list_datasets(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        conn = self._conn()
        rows = conn.execute(
            "SELECT * FROM datasets ORDER BY created_at DESC LIMIT ? OFFSET ?", (limit, offset)
        ).fetchall()
        conn.close()
        return [self._row_to_dict(r) for r in rows]

    def update_dataset(self, dataset_id: str, **updates: Any) -> Optional[dict[str, Any]]:
        existing = self.get_dataset(dataset_id)
        if existing is None:
            return None
        allowed = {"name", "description", "format", "metadata"}
        fields = []
        params: list[Any] = []
        for key, value in updates.items():
            if key in allowed:
                if key == "metadata":
                    value = json.dumps(value)
                fields.append(f"{key}=?")
                params.append(value)
        if not fields:
            return existing
        fields.append("updated_at=?")
        params.append(datetime.now(timezone.utc).isoformat())
        params.append(dataset_id)
        conn = self._conn()
        conn.execute(f"UPDATE datasets SET {', '.join(fields)} WHERE id=?", tuple(params))
        conn.commit()
        conn.close()
        return self.get_dataset(dataset_id)

    def delete_dataset(self, dataset_id: str) -> bool:
        existing = self.get_dataset(dataset_id)
        if existing is None:
            return False
        conn = self._conn()
        conn.execute("DELETE FROM dataset_records WHERE dataset_id=?", (dataset_id,))
        conn.execute("DELETE FROM datasets WHERE id=?", (dataset_id,))
        conn.commit()
        conn.close()
        return True

    def add_record(self, dataset_id: str, data: dict[str, Any]) -> Optional[dict[str, Any]]:
        existing = self.get_dataset(dataset_id)
        if existing is None:
            return None
        record_id = str(uuid4())
        now = datetime.now(timezone.utc).isoformat()
        conn = self._conn()
        max_idx = conn.execute(
            "SELECT COALESCE(MAX(index), -1) as mi FROM dataset_records WHERE dataset_id=?", (dataset_id,)
        ).fetchone()["mi"]
        idx = max_idx + 1
        conn.execute(
            "INSERT INTO dataset_records (id, dataset_id, index, data, created_at) VALUES (?, ?, ?, ?, ?)",
            (record_id, dataset_id, idx, json.dumps(data), now),
        )
        conn.execute(
            "UPDATE datasets SET record_count = (SELECT COUNT(*) FROM dataset_records WHERE dataset_id=?), updated_at=? WHERE id=?",
            (dataset_id, now, dataset_id),
        )
        conn.commit()
        conn.close()
        return {"id": record_id, "dataset_id": dataset_id, "index": idx, "data": data, "created_at": now}

    def add_records(self, dataset_id: str, records: list[dict[str, Any]]) -> int:
        count = 0
        for record in records:
            result = self.add_record(dataset_id, record)
            if result is not None:
                count += 1
        return count

    def get_record(self, record_id: str) -> Optional[dict[str, Any]]:
        conn = self._conn()
        row = conn.execute("SELECT * FROM dataset_records WHERE id=?", (record_id,)).fetchone()
        conn.close()
        if row is None:
            return None
        return self._row_to_dict(row)

    def list_records(
        self, dataset_id: str, limit: int = 1000, offset: int = 0
    ) -> list[dict[str, Any]]:
        conn = self._conn()
        rows = conn.execute(
            "SELECT * FROM dataset_records WHERE dataset_id=? ORDER BY index ASC LIMIT ? OFFSET ?",
            (dataset_id, limit, offset),
        ).fetchall()
        conn.close()
        return [self._row_to_dict(r) for r in rows]

    def delete_record(self, record_id: str) -> bool:
        conn = self._conn()
        cur = conn.execute("DELETE FROM dataset_records WHERE id=?", (record_id,))
        if cur.rowcount == 0:
            conn.close()
            return False
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "UPDATE datasets SET record_count = (SELECT COUNT(*) FROM dataset_records WHERE dataset_id=?), updated_at=? WHERE id=?",
            (cur.lastrowid, now, cur.lastrowid),
        )
        conn.commit()
        conn.close()
        return True

    def import_jsonl(self, dataset_id: str, file_path: Union[str, Path]) -> int:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        count = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data = json.loads(line)
                    self.add_record(dataset_id, data)
                    count += 1
        return count

    def export_jsonl(self, dataset_id: str, output_path: Union[str, Path]) -> int:
        records = self.list_records(dataset_id, limit=1000000)
        path = Path(output_path)
        with open(path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r["data"], default=str) + "\n")
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        conn = self._conn()
        conn.execute("UPDATE datasets SET checksum=? WHERE id=?", (checksum, dataset_id))
        conn.commit()
        conn.close()
        return len(records)

    def search_records(
        self, dataset_id: str, query: str, limit: int = 100
    ) -> list[dict[str, Any]]:
        conn = self._conn()
        rows = conn.execute(
            "SELECT * FROM dataset_records WHERE dataset_id=? AND data LIKE ? LIMIT ?",
            (dataset_id, f"%{query}%", limit),
        ).fetchall()
        conn.close()
        return [self._row_to_dict(r) for r in rows]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        for field in ("metadata", "data"):
            if field in d and isinstance(d[field], str):
                try:
                    d[field] = json.loads(d[field])
                except (json.JSONDecodeError, TypeError):
                    pass
        return d
