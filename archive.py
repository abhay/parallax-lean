"""MAP-Elites Quality-Diversity SQLite archive for verified mechanisms."""

from __future__ import annotations

import json
import random
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MECHANISM_FLAGS: tuple[str, ...] = (
    "use_spatial_rope",
    "use_anchor_refresh",
    "min_parallax_ctrl",
    "causal_window_align",
    "bounded_memory",
)


def compute_niche(sim_config: dict[str, Any], sim_result: dict[str, Any]) -> tuple[str, str, str]:
    """Map a candidate into a 3D behavioral grid (complexity, memory_tier, ate_tier)."""
    active_flags = sum(1 for flag in MECHANISM_FLAGS if bool(sim_config.get(flag, False)))
    if active_flags <= 2:
        complexity = "low"
    elif active_flags <= 4:
        complexity = "medium"
    else:
        complexity = "high"

    max_kv = int(sim_result.get("max_kv_tokens", 0))
    if max_kv < 40_000:
        memory_tier = "compact"
    elif max_kv < 60_000:
        memory_tier = "bounded"
    else:
        memory_tier = "unbounded"

    ate = float(sim_result.get("ate_meters", float("inf")))
    if ate < 0.5:
        ate_tier = "tight"
    elif ate < 1.0:
        ate_tier = "nominal"
    elif ate < 1.5:
        ate_tier = "margin"
    else:
        ate_tier = "unsafe"

    return complexity, memory_tier, ate_tier


class MAPElitesArchive:
    """SQLite-backed Quality-Diversity archive retaining the best verified design per niche."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS elites (
                    niche_key TEXT PRIMARY KEY,
                    complexity TEXT NOT NULL,
                    memory_tier TEXT NOT NULL,
                    ate_tier TEXT NOT NULL,
                    step_id INTEGER NOT NULL,
                    hypothesis TEXT NOT NULL,
                    lean_code TEXT NOT NULL,
                    sim_config_json TEXT NOT NULL,
                    score REAL NOT NULL,
                    ate_meters REAL NOT NULL,
                    max_kv_tokens INTEGER NOT NULL,
                    flops_giga REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def upsert(
        self,
        *,
        step_id: int,
        hypothesis: str,
        lean_code: str,
        sim_config: dict[str, Any],
        sim_result: dict[str, Any],
    ) -> tuple[bool, str]:
        """Insert or replace a niche occupant when verified and strictly higher-scoring."""
        complexity, memory_tier, ate_tier = compute_niche(sim_config, sim_result)
        niche_key = f"{complexity}:{memory_tier}:{ate_tier}"

        if not sim_result.get("passed", False):
            return False, niche_key

        score = float(sim_result["score"])
        with self._connect() as conn:
            row = conn.execute(
                "SELECT score FROM elites WHERE niche_key = ?",
                (niche_key,),
            ).fetchone()
            if row is not None and score <= float(row["score"]):
                return False, niche_key

            conn.execute(
                """
                INSERT INTO elites (
                    niche_key, complexity, memory_tier, ate_tier, step_id,
                    hypothesis, lean_code, sim_config_json, score,
                    ate_meters, max_kv_tokens, flops_giga, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(niche_key) DO UPDATE SET
                    step_id = excluded.step_id,
                    hypothesis = excluded.hypothesis,
                    lean_code = excluded.lean_code,
                    sim_config_json = excluded.sim_config_json,
                    score = excluded.score,
                    ate_meters = excluded.ate_meters,
                    max_kv_tokens = excluded.max_kv_tokens,
                    flops_giga = excluded.flops_giga,
                    created_at = excluded.created_at
                """,
                (
                    niche_key,
                    complexity,
                    memory_tier,
                    ate_tier,
                    step_id,
                    hypothesis,
                    lean_code,
                    json.dumps(sim_config, sort_keys=True),
                    score,
                    float(sim_result["ate_meters"]),
                    int(sim_result["max_kv_tokens"]),
                    float(sim_result["flops_giga"]),
                    datetime.now(UTC).isoformat(),
                ),
            )
        return True, niche_key

    def all_elites(self) -> list[dict[str, Any]]:
        """Return all occupied niches ordered by descending score."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM elites ORDER BY score DESC").fetchall()
        return [
            {
                "niche_key": row["niche_key"],
                "step_id": row["step_id"],
                "hypothesis": row["hypothesis"],
                "lean_code": row["lean_code"],
                "sim_config": json.loads(row["sim_config_json"]),
                "score": row["score"],
                "ate_meters": row["ate_meters"],
                "max_kv_tokens": row["max_kv_tokens"],
                "flops_giga": row["flops_giga"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def sample_parents(
        self,
        k: int = 2,
        rng: random.Random | None = None,
    ) -> list[dict[str, Any]]:
        """Sample up to k distinct occupied niches for categorical mutation or crossover."""
        elites = self.all_elites()
        if len(elites) <= k:
            return elites
        chooser = rng or random.Random()
        return chooser.sample(elites, k)

    def format_summary(self, limit: int = 6) -> str:
        """Format top archive niches for Proposer context."""
        elites = self.all_elites()[:limit]
        if not elites:
            return "Archive empty (no verified niches yet)."
        lines = []
        for e in elites:
            lines.append(
                f"- [{e['niche_key']}] score={e['score']} ate={e['ate_meters']}m "
                f"kv={e['max_kv_tokens']} cfg={json.dumps(e['sim_config'])} | {e['hypothesis']}"
            )
        return "\n".join(lines)
