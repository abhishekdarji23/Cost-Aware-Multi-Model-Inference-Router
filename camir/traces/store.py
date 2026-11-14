"""Transactional SQLite and Parquet storage engine for CAMIR execution traces."""

from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional
import pandas as pd
from camir.traces.schema import TraceRow

DEFAULT_DB_PATH = Path("traces/camir_traces.sqlite")


class TraceStore:
    """Persistent storage engine for TraceRows using SQLite with Parquet export."""

    def __init__(self, db_path: Optional[Path | str] = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    prompt_id TEXT NOT NULL,
                    dataset TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    prompt_text TEXT NOT NULL,
                    output_text TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    answer_token_logprob REAL,
                    cost_usd REAL NOT NULL,
                    t_prefill_s REAL NOT NULL,
                    t_ttft_s REAL NOT NULL,
                    t_decode_s REAL NOT NULL,
                    t_total_s REAL NOT NULL,
                    tpot_s REAL NOT NULL,
                    energy_j REAL,
                    energy_method TEXT NOT NULL,
                    cache_disabled INTEGER NOT NULL,
                    thermal_state TEXT NOT NULL,
                    hardware_profile TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(prompt_id, tier, config_hash)
                );
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_prompt_tier_hash 
                ON traces(prompt_id, tier, config_hash);
            """)

    def save_trace(self, row: TraceRow, overwrite: bool = False) -> bool:
        """Insert or update a TraceRow. Returns True if inserted/updated, False if skipped."""
        query_insert = """
            INSERT INTO traces (
                trace_id, prompt_id, dataset, tier, model_id, config_hash,
                prompt_text, output_text, prompt_tokens, output_tokens,
                answer_token_logprob, cost_usd, t_prefill_s, t_ttft_s,
                t_decode_s, t_total_s, tpot_s, energy_j, energy_method,
                cache_disabled, thermal_state, hardware_profile, created_at
            ) VALUES (
                :trace_id, :prompt_id, :dataset, :tier, :model_id, :config_hash,
                :prompt_text, :output_text, :prompt_tokens, :output_tokens,
                :answer_token_logprob, :cost_usd, :t_prefill_s, :t_ttft_s,
                :t_decode_s, :t_total_s, :tpot_s, :energy_j, :energy_method,
                :cache_disabled, :thermal_state, :hardware_profile, :created_at
            )
        """
        row_dict = row.model_dump()
        row_dict["cache_disabled"] = int(row.cache_disabled)

        with self._get_connection() as conn:
            if overwrite:
                conn.execute("DELETE FROM traces WHERE prompt_id=? AND tier=? AND config_hash=?",
                             (row.prompt_id, row.tier, row.config_hash))
            try:
                conn.execute(query_insert, row_dict)
                return True
            except sqlite3.IntegrityError:
                # Row already exists and overwrite=False
                return False

    def get_trace(
        self, prompt_id: str, tier: str, config_hash: str
    ) -> Optional[TraceRow]:
        """Fetch a specific trace by unique key tuple (prompt_id, tier, config_hash)."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM traces WHERE prompt_id=? AND tier=? AND config_hash=?",
                (prompt_id, tier.lower(), config_hash),
            )
            row = cursor.fetchone()
            if not row:
                return None
            d = dict(row)
            d["cache_disabled"] = bool(d["cache_disabled"])
            return TraceRow(**d)

    def count_traces(self) -> int:
        """Count total stored trace rows."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM traces;")
            return cursor.fetchone()[0]

    def get_all_traces(self) -> List[TraceRow]:
        """Fetch all stored trace rows."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT * FROM traces;")
            results = []
            for r in cursor.fetchall():
                d = dict(r)
                d["cache_disabled"] = bool(d["cache_disabled"])
                results.append(TraceRow(**d))
            return results

    def export_to_parquet(self, output_path: Path | str) -> int:
        """Export all traces to columnar Parquet format. Returns count of rows exported."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with self._get_connection() as conn:
            df = pd.read_sql_query("SELECT * FROM traces", conn)
        df.to_parquet(out, index=False)
        return len(df)

