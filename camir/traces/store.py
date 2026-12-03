"""SQLite store (transactional writes, cache lookups) with Parquet export for replay.

The cache key for generations is (prompt_id, tier, config_hash); for verifications it is
(prompt_id, candidate_tier, candidate_config_hash, verifier_config_hash). A row that exists is
never recomputed, so hosted calls are never paid for twice.
"""

import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Type

import pandas as pd
from pydantic import BaseModel

from camir.traces.schema import TraceRow, VerificationRow

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DB_PATH = REPO_ROOT / "traces" / "camir_traces.sqlite"

_SQL_TYPES = {int: "INTEGER", float: "REAL", bool: "INTEGER", str: "TEXT"}


def _columns(model: Type[BaseModel]) -> Dict[str, str]:
    cols = {}
    for name, field in model.model_fields.items():
        ann = field.annotation
        base = getattr(ann, "__args__", (ann,))[0] if getattr(ann, "__args__", None) else ann
        cols[name] = _SQL_TYPES.get(base, "TEXT")
    return cols


def _bool_fields(model: Type[BaseModel]) -> List[str]:
    return [n for n, f in model.model_fields.items() if f.annotation is bool]


class TraceStore:
    def __init__(self, db_path: Optional[Path | str] = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        t_cols = ", ".join(f"{k} {v}" for k, v in _columns(TraceRow).items())
        v_cols = ", ".join(f"{k} {v}" for k, v in _columns(VerificationRow).items())
        with self._get_connection() as conn:
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS traces ({t_cols}, PRIMARY KEY (trace_id), "
                "UNIQUE(prompt_id, tier, config_hash))"
            )
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS verifications ({v_cols}, PRIMARY KEY (verification_id), "
                "UNIQUE(prompt_id, candidate_tier, candidate_config_hash, verifier_config_hash))"
            )

    # ------------------------------------------------------------------ generic helpers
    def _insert(self, table: str, row: BaseModel) -> bool:
        d = row.model_dump()
        for k in _bool_fields(type(row)):
            d[k] = int(d[k])
        cols = ", ".join(d)
        params = ", ".join(f":{k}" for k in d)
        with self._get_connection() as conn:
            try:
                conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({params})", d)
                return True
            except sqlite3.IntegrityError:
                return False

    @staticmethod
    def _to_model(model: Type[BaseModel], r: sqlite3.Row) -> BaseModel:
        d = dict(r)
        for k in _bool_fields(model):
            d[k] = bool(d[k])
        return model(**d)

    # ------------------------------------------------------------------ generations
    def save_trace(self, row: TraceRow, overwrite: bool = False) -> bool:
        """Insert a TraceRow. Returns False (and writes nothing) if the cache key already exists."""
        if overwrite:
            with self._get_connection() as conn:
                conn.execute(
                    "DELETE FROM traces WHERE prompt_id=? AND tier=? AND config_hash=?",
                    (row.prompt_id, row.tier, row.config_hash),
                )
        return self._insert("traces", row)

    def get_trace(self, prompt_id: str, tier: str, config_hash: str) -> Optional[TraceRow]:
        with self._get_connection() as conn:
            r = conn.execute(
                "SELECT * FROM traces WHERE prompt_id=? AND tier=? AND config_hash=?",
                (prompt_id, tier.lower(), config_hash),
            ).fetchone()
        return self._to_model(TraceRow, r) if r else None

    def get_all_traces(self) -> List[TraceRow]:
        with self._get_connection() as conn:
            rows = conn.execute("SELECT * FROM traces").fetchall()
        return [self._to_model(TraceRow, r) for r in rows]

    def count_traces(self) -> int:
        with self._get_connection() as conn:
            return conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0]

    # ------------------------------------------------------------------ verifications
    def save_verification(self, row: VerificationRow) -> bool:
        return self._insert("verifications", row)

    def get_verification(
        self, prompt_id: str, candidate_tier: str, candidate_config_hash: str, verifier_config_hash: str
    ) -> Optional[VerificationRow]:
        with self._get_connection() as conn:
            r = conn.execute(
                "SELECT * FROM verifications WHERE prompt_id=? AND candidate_tier=? "
                "AND candidate_config_hash=? AND verifier_config_hash=?",
                (prompt_id, candidate_tier, candidate_config_hash, verifier_config_hash),
            ).fetchone()
        return self._to_model(VerificationRow, r) if r else None

    def get_all_verifications(self) -> List[VerificationRow]:
        with self._get_connection() as conn:
            rows = conn.execute("SELECT * FROM verifications").fetchall()
        return [self._to_model(VerificationRow, r) for r in rows]

    # ------------------------------------------------------------------ export
    def export_to_parquet(self, output_path: Path | str, table: str = "traces") -> int:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with self._get_connection() as conn:
            df = pd.read_sql_query(f"SELECT * FROM {table}", conn)
        df.to_parquet(out, index=False)
        return len(df)
