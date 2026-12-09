"""MAP-Elites Quality-Diversity SQLite archive for verified mechanisms."""

from __future__ import annotations

import itertools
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

TARGET_NICHE_AXES: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    "gct": (
        ("low", "medium", "high"),
        ("compact", "bounded"),
        ("tight", "nominal", "margin"),
    ),
    "codesign": (
        ("ultra", "efficient"),
        ("high", "medium"),
        ("compliant", "rigid"),
    ),
    "coupled": (
        ("tight", "safe"),
        ("ultra", "efficient"),
        ("compact", "bounded"),
    ),
    "multilink": (
        ("ultra", "efficient"),
        ("high", "medium"),
        ("adaptive", "fixed"),
    ),
    "biped": (
        ("ultra", "efficient"),
        ("contracting", "stable"),
        ("adaptive", "fixed"),
    ),
    "biped3d": (
        ("ultra", "efficient"),
        ("robust3d", "stable"),
        ("adaptive", "fixed"),
    ),
    "coupled3d": (
        ("fast", "steady"),
        ("robust3d", "stable"),
        ("verified", "unpatched"),
    ),
    "quadruped3d": (
        ("fast", "steady"),
        ("robust3d", "stable"),
        ("verified", "unpatched"),
    ),
    "quadruped_climb": (
        ("agile", "steady"),
        ("climber", "stable"),
        ("grf_crawl", "basic"),
    ),
    "quadruped_parkour": (
        ("agile", "steady"),
        ("clean_gaps", "stable"),
        ("stone_ice", "basic"),
    ),
    "verified_shield": (
        ("agile", "steady"),
        ("surgical", "guarded"),
        ("verified_shield", "unshielded"),
    ),
    "biped3d_climb": (
        ("agile", "steady"),
        ("stair_shield", "climber"),
        ("verified_biped", "basic"),
    ),
}


def compute_niche(
    sim_config: dict[str, Any],
    sim_result: dict[str, Any],
    track: str = "gct",
) -> tuple[str, str, str]:
    """Map a candidate into a track-specific 3D behavioral grid."""
    if track == "gct":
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

    if track == "codesign":
        cot = float(sim_result.get("cost_of_transport", float("inf")))
        if cot < 0.4:
            efficiency_tier = "ultra"
        elif cot < 0.8:
            efficiency_tier = "efficient"
        else:
            efficiency_tier = "heavy"

        recovery_rate = float(sim_result.get("recovery_rate", 0.0))
        if recovery_rate >= 0.95:
            robustness_tier = "high"
        elif recovery_rate >= 0.85:
            robustness_tier = "medium"
        else:
            robustness_tier = "low"

        k_t = float(sim_config.get("k_t", 0.0))
        compliance_tier = "compliant" if k_t > 0.0 else "rigid"

        return efficiency_tier, robustness_tier, compliance_tier

    if track == "coupled":
        ate = float(sim_result.get("ate_meters", float("inf")))
        recovery_rate = float(sim_result.get("recovery_rate", 0.0))
        if ate < 0.5 and recovery_rate >= 0.95:
            safety_tier = "tight"
        elif ate < 1.0 and recovery_rate >= 0.90:
            safety_tier = "safe"
        else:
            safety_tier = "marginal"

        cot = float(sim_result.get("cost_of_transport", float("inf")))
        if cot < 0.2:
            efficiency_tier = "ultra"
        elif cot < 0.8:
            efficiency_tier = "efficient"
        else:
            efficiency_tier = "heavy"

        max_kv = int(sim_result.get("max_kv_tokens", 0))
        if max_kv < 40_000:
            memory_tier = "compact"
        elif max_kv < 60_000:
            memory_tier = "bounded"
        else:
            memory_tier = "unbounded"

        return safety_tier, efficiency_tier, memory_tier

    if track == "multilink":
        cot = float(sim_result.get("cost_of_transport", float("inf")))
        if cot < 0.05:
            efficiency_tier = "ultra"
        elif cot < 0.15:
            efficiency_tier = "efficient"
        else:
            efficiency_tier = "heavy"

        recovery_rate = float(sim_result.get("recovery_rate", 0.0))
        if recovery_rate >= 0.98:
            robustness_tier = "high"
        elif recovery_rate >= 0.90:
            robustness_tier = "medium"
        else:
            robustness_tier = "low"

        beta = float(sim_config.get("adaptive_beta", 0.0))
        gain_tier = "adaptive" if beta > 0.0 else "fixed"
        return efficiency_tier, robustness_tier, gain_tier

    if track == "biped":
        cot = float(sim_result.get("cost_of_transport", sim_result.get("mean_cot", float("inf"))))
        if cot < 0.006:
            efficiency_tier = "ultra"
        elif cot < 0.020:
            efficiency_tier = "efficient"
        else:
            efficiency_tier = "heavy"

        surv = float(sim_result.get("survival_rate", sim_result.get("recovery_rate", 0.0)))
        poincare = float(sim_result.get("median_poincare_ratio", float("inf")))
        if surv >= 0.95 and poincare <= 1.05:
            stability_tier = "contracting"
        elif surv >= 0.85:
            stability_tier = "stable"
        else:
            stability_tier = "unstable"

        beta = float(sim_config.get("adaptive_beta", 0.0))
        gain_tier = "adaptive" if beta > 0.0 else "fixed"
        return efficiency_tier, stability_tier, gain_tier

    if track == "biped3d":
        cot = float(sim_result.get("cost_of_transport", sim_result.get("mean_cot", float("inf"))))
        if cot < 0.009:
            efficiency_tier = "ultra"
        elif cot < 0.025:
            efficiency_tier = "efficient"
        else:
            efficiency_tier = "heavy"

        surv = float(sim_result.get("survival_rate", sim_result.get("recovery_rate", 0.0)))
        poincare = float(sim_result.get("median_poincare_ratio", float("inf")))
        roll_deg = float(sim_result.get("median_peak_roll_deg", float("inf")))
        if surv >= 0.98 and poincare <= 1.05 and roll_deg <= 6.0:
            stability_tier = "robust3d"
        elif surv >= 0.80:
            stability_tier = "stable"
        else:
            stability_tier = "unstable"

        beta_sum = float(sim_config.get("adaptive_beta_roll", 0.0)) + float(
            sim_config.get("adaptive_beta_pitch", 0.0)
        )
        gain_tier = "adaptive" if beta_sum > 0.0 else "fixed"
        return efficiency_tier, stability_tier, gain_tier

    if track == "coupled3d":
        fwd_x = float(sim_result.get("mean_forward_x_m", 0.0))
        cot = float(sim_result.get("cost_of_transport", sim_result.get("mean_cot", float("inf"))))
        if fwd_x >= 1.85 and cot < 1.65:
            stride_tier = "fast"
        elif fwd_x >= 1.50:
            stride_tier = "steady"
        else:
            stride_tier = "slow"

        surv = float(sim_result.get("survival_rate", sim_result.get("recovery_rate", 0.0)))
        yaw_deg = float(sim_result.get("median_peak_yaw_deg", float("inf")))
        if surv >= 0.95 and yaw_deg <= 18.0:
            stability_tier = "robust3d"
        elif surv >= 0.80:
            stability_tier = "stable"
        else:
            stability_tier = "unstable"

        s_floor = float(sim_config.get("s_floor", 0.0))
        spatial_rope = float(sim_config.get("use_spatial_rope", 0.0)) >= 0.5
        perception_tier = "verified" if (s_floor >= 0.8 and spatial_rope) else "unpatched"
        return stride_tier, stability_tier, perception_tier

    if track == "quadruped3d":
        fwd_x = float(sim_result.get("mean_forward_x_m", 0.0))
        cot = float(sim_result.get("cost_of_transport", sim_result.get("mean_cot", float("inf"))))
        if fwd_x >= 2.80 and cot < 1.35:
            stride_tier = "fast"
        elif fwd_x >= 2.00:
            stride_tier = "steady"
        else:
            stride_tier = "slow"

        surv = float(sim_result.get("survival_rate", sim_result.get("recovery_rate", 0.0)))
        yaw_deg = float(sim_result.get("median_peak_yaw_deg", float("inf")))
        if surv >= 0.95 and yaw_deg <= 14.0:
            stability_tier = "robust3d"
        elif surv >= 0.80:
            stability_tier = "stable"
        else:
            stability_tier = "unstable"

        s_floor = float(sim_config.get("s_floor", 0.0))
        spatial_rope = float(sim_config.get("use_spatial_rope", 0.0)) >= 0.5
        perception_tier = "verified" if (s_floor >= 0.8 and spatial_rope) else "unpatched"
        return stride_tier, stability_tier, perception_tier

    if track == "quadruped_climb":
        fwd_x = float(sim_result.get("mean_forward_x_m", 0.0))
        cot = float(sim_result.get("cost_of_transport", sim_result.get("mean_cot", float("inf"))))
        if fwd_x >= 2.85 and cot < 1.45:
            speed_tier = "agile"
        elif fwd_x >= 2.20:
            speed_tier = "steady"
        else:
            speed_tier = "slow"

        surv = float(sim_result.get("survival_rate", sim_result.get("recovery_rate", 0.0)))
        climb = float(sim_result.get("ledge_climb_rate", 0.0))
        if surv >= 0.95 and climb >= 0.95:
            climb_tier = "climber"
        elif surv >= 0.80 and climb >= 0.75:
            climb_tier = "stable"
        else:
            climb_tier = "failed"

        use_grf = float(sim_config.get("use_grf_cone_proj", 0.0)) >= 0.5
        crawl_frac = float(sim_result.get("mean_crawl_frac", 0.0))
        mode_tier = "grf_crawl" if (use_grf and crawl_frac > 0.05) else "basic"
        return speed_tier, climb_tier, mode_tier

    if track == "quadruped_parkour":
        fwd_x = float(sim_result.get("mean_forward_x_m", 0.0))
        cot = float(sim_result.get("cost_of_transport", sim_result.get("mean_cot", float("inf"))))
        if fwd_x >= 3.80 and cot < 1.45:
            speed_tier = "agile"
        elif fwd_x >= 2.80:
            speed_tier = "steady"
        else:
            speed_tier = "slow"

        surv = float(sim_result.get("survival_rate", sim_result.get("recovery_rate", 0.0)))
        canyon = float(sim_result.get("canyon_clear_rate", 0.0))
        gaps = float(sim_result.get("mean_gap_drops", float("inf")))
        if surv >= 0.95 and canyon >= 0.95 and gaps <= 0.50:
            gap_tier = "clean_gaps"
        elif surv >= 0.80 and canyon >= 0.75:
            gap_tier = "stable"
        else:
            gap_tier = "failed"

        has_stone = float(sim_config.get("stone_margin", 0.0)) >= 0.015
        has_ice = float(sim_config.get("slip_cone_decay", 0.0)) >= 0.20
        mode_tier = "stone_ice" if (has_stone and has_ice) else "basic"
        return speed_tier, gap_tier, mode_tier

    if track == "verified_shield":
        fwd_x = float(sim_result.get("mean_forward_x_m", 0.0))
        cot = float(sim_result.get("cost_of_transport", sim_result.get("mean_cot", float("inf"))))
        if fwd_x >= 4.20 and cot < 1.65:
            speed_tier = "agile"
        elif fwd_x >= 3.50:
            speed_tier = "steady"
        else:
            speed_tier = "slow"

        surv = float(sim_result.get("survival_rate", sim_result.get("recovery_rate", 0.0)))
        canyon = float(sim_result.get("canyon_clear_rate", 0.0))
        int_rate = float(sim_result.get("intervention_rate", 1.0))
        slew_v = int(sim_result.get("total_slew_violations", 1))
        if surv >= 0.95 and canyon >= 0.95 and int_rate <= 0.25 and slew_v == 0:
            minimality_tier = "surgical"
        elif surv >= 0.85 and canyon >= 0.80 and int_rate <= 0.45 and slew_v == 0:
            minimality_tier = "guarded"
        else:
            minimality_tier = "unsafe"

        shield_on = float(sim_config.get("shield_enabled", 0.0)) >= 0.5
        nn_active = float(sim_config.get("neural_policy_gain", 0.0)) >= 0.35
        arch_tier = "verified_shield" if (shield_on and nn_active) else "unshielded"
        return speed_tier, minimality_tier, arch_tier

    if track == "biped3d_climb":
        fwd_x = float(sim_result.get("mean_forward_x_m", 0.0))
        cot = float(sim_result.get("cost_of_transport", sim_result.get("mean_cot", float("inf"))))
        if fwd_x >= 2.75 and cot < 2.60:
            speed_tier = "agile"
        elif fwd_x >= 2.25:
            speed_tier = "steady"
        else:
            speed_tier = "slow"

        surv = float(sim_result.get("survival_rate", sim_result.get("recovery_rate", 0.0)))
        clr = float(sim_result.get("stair_clear_rate", 0.0))
        slew_v = int(sim_result.get("total_slew_violations", 1))
        int_rate = float(sim_result.get("intervention_rate", 1.0))
        if surv >= 0.90 and clr >= 0.85 and slew_v == 0 and int_rate <= 0.35:
            climb_tier = "stair_shield"
        elif surv >= 0.80 and clr >= 0.75 and slew_v == 0:
            climb_tier = "climber"
        else:
            climb_tier = "failed"

        shield_on = float(sim_config.get("shield_enabled", 0.0)) >= 0.5
        s_floor = float(sim_config.get("s_floor", 0.0))
        arch_tier = "verified_biped" if (shield_on and s_floor >= 0.8) else "basic"
        return speed_tier, climb_tier, arch_tier

    raise ValueError(
        f"Unsupported track {track!r}; expected 'gct', 'codesign', 'coupled', "
        "'multilink', 'biped', 'biped3d', 'coupled3d', 'quadruped3d', "
        "'quadruped_climb', 'quadruped_parkour', 'verified_shield', or 'biped3d_climb'."
    )


def format_niche_key(dims: tuple[str, str, str], track: str = "gct") -> str:
    """Format a 3D behavioral coordinate into its canonical archive key."""
    base = f"{dims[0]}:{dims[1]}:{dims[2]}"
    return base if track == "gct" else f"{track}:{base}"


class MAPElitesArchive:
    """SQLite-backed Quality-Diversity archive retaining the best verified design per niche."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS elites (
                    niche_key TEXT PRIMARY KEY,
                    track TEXT NOT NULL DEFAULT 'gct',
                    complexity TEXT NOT NULL,
                    memory_tier TEXT NOT NULL,
                    ate_tier TEXT NOT NULL,
                    step_id INTEGER NOT NULL,
                    hypothesis TEXT NOT NULL,
                    lean_code TEXT NOT NULL,
                    sim_config_json TEXT NOT NULL,
                    sim_result_json TEXT NOT NULL DEFAULT '{}',
                    score REAL NOT NULL,
                    ate_meters REAL NOT NULL,
                    max_kv_tokens INTEGER NOT NULL,
                    flops_giga REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(elites)").fetchall()
            }
            if "track" not in existing_cols:
                conn.execute("ALTER TABLE elites ADD COLUMN track TEXT NOT NULL DEFAULT 'gct'")
            if "sim_result_json" not in existing_cols:
                conn.execute(
                    "ALTER TABLE elites ADD COLUMN sim_result_json TEXT NOT NULL DEFAULT '{}'"
                )

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "niche_key": row["niche_key"],
            "track": row["track"],
            "step_id": row["step_id"],
            "hypothesis": row["hypothesis"],
            "lean_code": row["lean_code"],
            "sim_config": json.loads(row["sim_config_json"]),
            "sim_result": json.loads(row["sim_result_json"]),
            "score": row["score"],
            "ate_meters": row["ate_meters"],
            "max_kv_tokens": row["max_kv_tokens"],
            "flops_giga": row["flops_giga"],
            "created_at": row["created_at"],
        }

    def upsert(
        self,
        *,
        step_id: int,
        hypothesis: str,
        lean_code: str,
        sim_config: dict[str, Any],
        sim_result: dict[str, Any],
        track: str = "gct",
    ) -> tuple[bool, str]:
        """Insert or replace a niche occupant when verified and strictly higher-scoring."""
        dim0, dim1, dim2 = compute_niche(sim_config, sim_result, track=track)
        niche_key = format_niche_key((dim0, dim1, dim2), track=track)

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
                    niche_key, track, complexity, memory_tier, ate_tier, step_id,
                    hypothesis, lean_code, sim_config_json, sim_result_json, score,
                    ate_meters, max_kv_tokens, flops_giga, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(niche_key) DO UPDATE SET
                    track = excluded.track,
                    complexity = excluded.complexity,
                    memory_tier = excluded.memory_tier,
                    ate_tier = excluded.ate_tier,
                    step_id = excluded.step_id,
                    hypothesis = excluded.hypothesis,
                    lean_code = excluded.lean_code,
                    sim_config_json = excluded.sim_config_json,
                    sim_result_json = excluded.sim_result_json,
                    score = excluded.score,
                    ate_meters = excluded.ate_meters,
                    max_kv_tokens = excluded.max_kv_tokens,
                    flops_giga = excluded.flops_giga,
                    created_at = excluded.created_at
                """,
                (
                    niche_key,
                    track,
                    dim0,
                    dim1,
                    dim2,
                    step_id,
                    hypothesis,
                    lean_code,
                    json.dumps(sim_config, sort_keys=True),
                    json.dumps(sim_result, sort_keys=True),
                    score,
                    float(sim_result.get("ate_meters", 0.0)),
                    int(sim_result.get("max_kv_tokens", 0)),
                    float(sim_result.get("flops_giga", 0.0)),
                    datetime.now(UTC).isoformat(),
                ),
            )
        return True, niche_key

    def get_elite(self, niche_key: str) -> dict[str, Any] | None:
        """Fetch a single verified elite by niche_key."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM elites WHERE niche_key = ?",
                (niche_key,),
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def all_elites(self, track: str | None = None) -> list[dict[str, Any]]:
        """Return all occupied niches ordered by descending score, optionally filtered by track."""
        with self._connect() as conn:
            if track is None:
                rows = conn.execute("SELECT * FROM elites ORDER BY score DESC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM elites WHERE track = ? ORDER BY score DESC",
                    (track,),
                ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def unoccupied_niches(self, track: str = "gct") -> list[str]:
        """Return valid passing target niche keys for `track` not currently occupied."""
        if track not in TARGET_NICHE_AXES:
            raise ValueError(
                f"Unsupported track {track!r}; expected one of {sorted(TARGET_NICHE_AXES)}."
            )
        occupied = {elite["niche_key"] for elite in self.all_elites(track=track)}
        axes = TARGET_NICHE_AXES[track]
        target_keys = [format_niche_key(dims, track=track) for dims in itertools.product(*axes)]
        return [key for key in target_keys if key not in occupied]

    def sample_parents(
        self,
        k: int = 2,
        rng: random.Random | None = None,
        track: str | None = None,
    ) -> list[dict[str, Any]]:
        """Sample up to k distinct occupied niches for categorical mutation or crossover."""
        elites = self.all_elites(track=track)
        if len(elites) <= k:
            return elites
        chooser = rng or random.Random()
        return chooser.sample(elites, k)

    def format_summary(self, limit: int = 6, track: str | None = None) -> str:
        """Format top archive niches for Proposer context."""
        elites = self.all_elites(track=track)[:limit]
        if not elites:
            return "Archive empty (no verified niches yet)."
        lines = []
        for e in elites:
            if e["track"] in ("codesign", "multilink", "biped", "biped3d"):
                sim = e["sim_result"]
                cot = sim.get("cost_of_transport", sim.get("mean_cot", "n/a"))
                rec = sim.get("survival_rate", sim.get("recovery_rate", "n/a"))
                torque = sim.get("max_torque_ratio", "n/a")
                poinc = sim.get("median_poincare_ratio")
                poinc_str = f" poincare={poinc}" if poinc is not None else ""
                roll_deg = sim.get("median_peak_roll_deg")
                roll_str = f" roll_deg={roll_deg}" if roll_deg is not None else ""
                slip_ep = sim.get("mean_slip_per_ep")
                slip_str = f" slip_ep={slip_ep}" if slip_ep is not None else ""
                lines.append(
                    f"- [{e['niche_key']}] score={e['score']} cot={cot} "
                    f"recovery={rec} torque_ratio={torque}{poinc_str}{roll_str}{slip_str} "
                    f"cfg={json.dumps(e['sim_config'])} | {e['hypothesis']}"
                )
            elif e["track"] == "coupled":
                sim = e["sim_result"]
                cot = sim.get("cost_of_transport", "n/a")
                rec = sim.get("recovery_rate", "n/a")
                torque = sim.get("max_torque_ratio", "n/a")
                lines.append(
                    f"- [{e['niche_key']}] score={e['score']} ate={e['ate_meters']}m "
                    f"kv={e['max_kv_tokens']} cot={cot} recovery={rec} torque_ratio={torque} "
                    f"cfg={json.dumps(e['sim_config'])} | {e['hypothesis']}"
                )
            else:
                lines.append(
                    f"- [{e['niche_key']}] score={e['score']} ate={e['ate_meters']}m "
                    f"kv={e['max_kv_tokens']} cfg={json.dumps(e['sim_config'])} | {e['hypothesis']}"
                )
        return "\n".join(lines)
