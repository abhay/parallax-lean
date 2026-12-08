import random
import sqlite3
from pathlib import Path

import pytest

from archive import MAPElitesArchive, compute_niche, format_niche_key


def _sim(passed: bool, score: float, ate: float, kv: int) -> dict:
    return {
        "passed": passed,
        "score": score,
        "ate_meters": ate,
        "max_kv_tokens": kv,
        "flops_giga": 0.4,
    }


def test_archive_retains_only_verified_strictly_better_niche_occupants(tmp_path: Path) -> None:
    archive = MAPElitesArchive(tmp_path / "archive.db")
    cfg = {
        "use_spatial_rope": True,
        "use_anchor_refresh": True,
        "min_parallax_ctrl": True,
        "causal_window_align": True,
        "bounded_memory": True,
    }

    inserted_fail, _ = archive.upsert(
        step_id=1,
        hypothesis="failed candidate",
        lean_code="import GCTAxioms",
        sim_config=cfg,
        sim_result=_sim(passed=False, score=0.0, ate=5.0, kv=96_000),
    )
    assert inserted_fail is False
    assert archive.all_elites() == []

    inserted_first, niche = archive.upsert(
        step_id=2,
        hypothesis="initial verified",
        lean_code="import GCTAxioms -- v1",
        sim_config=cfg,
        sim_result=_sim(passed=True, score=15.0, ate=0.45, kv=36_384),
    )
    assert inserted_first is True
    assert niche == "high:compact:tight"

    inserted_worse, _ = archive.upsert(
        step_id=3,
        hypothesis="worse candidate in same niche",
        lean_code="import GCTAxioms -- worse",
        sim_config=cfg,
        sim_result=_sim(passed=True, score=12.0, ate=0.48, kv=36_384),
    )
    assert inserted_worse is False
    assert archive.all_elites()[0]["hypothesis"] == "initial verified"

    inserted_better, _ = archive.upsert(
        step_id=4,
        hypothesis="improved candidate in same niche",
        lean_code="import GCTAxioms -- v2",
        sim_config=cfg,
        sim_result=_sim(passed=True, score=22.0, ate=0.35, kv=36_384),
    )
    assert inserted_better is True
    elites = archive.all_elites()
    assert len(elites) == 1
    assert elites[0]["hypothesis"] == "improved candidate in same niche"


def test_archive_tracks_distinct_niches_and_samples_distinct_parents(tmp_path: Path) -> None:
    archive = MAPElitesArchive(tmp_path / "archive.db")
    low_cfg = {"use_spatial_rope": True, "bounded_memory": True}
    high_cfg = {
        "use_spatial_rope": True,
        "use_anchor_refresh": True,
        "min_parallax_ctrl": True,
        "causal_window_align": True,
        "bounded_memory": True,
    }

    archive.upsert(
        step_id=1,
        hypothesis="low complexity",
        lean_code="import GCTAxioms",
        sim_config=low_cfg,
        sim_result=_sim(passed=True, score=8.0, ate=1.1, kv=36_384),
    )
    archive.upsert(
        step_id=2,
        hypothesis="high complexity",
        lean_code="import GCTAxioms",
        sim_config=high_cfg,
        sim_result=_sim(passed=True, score=20.0, ate=0.39, kv=36_384),
    )

    parents = archive.sample_parents(k=2, rng=random.Random(0))
    assert len(parents) == 2
    assert {p["niche_key"] for p in parents} == {"low:compact:margin", "high:compact:tight"}


@pytest.mark.parametrize(
    ("sim_config", "sim_result", "expected_dims"),
    [
        (
            {"k_t": 12.0},
            {"cost_of_transport": 0.35, "recovery_rate": 0.98},
            ("ultra", "high", "compliant"),
        ),
        (
            {"k_t": 0.0},
            {"cost_of_transport": 0.65, "recovery_rate": 0.88},
            ("efficient", "medium", "rigid"),
        ),
        (
            {"k_t": -0.5},
            {"cost_of_transport": 0.95, "recovery_rate": 0.70},
            ("heavy", "low", "rigid"),
        ),
    ],
)
def test_codesign_compute_niche_tiers(
    sim_config: dict,
    sim_result: dict,
    expected_dims: tuple[str, str, str],
) -> None:
    assert compute_niche(sim_config, sim_result, track="codesign") == expected_dims


def test_archive_isolates_tracks_and_preserves_full_sim_result(tmp_path: Path) -> None:
    archive = MAPElitesArchive(tmp_path / "archive.db")

    ok_gct, gct_niche = archive.upsert(
        step_id=1,
        hypothesis="gct spatial rope",
        lean_code="import GCTAxioms",
        sim_config={"use_spatial_rope": True, "bounded_memory": True},
        sim_result=_sim(passed=True, score=18.0, ate=0.42, kv=36_000),
        track="gct",
    )
    assert ok_gct is True
    assert gct_niche == "low:compact:tight"

    codesign_sim = {
        "passed": True,
        "score": 42.5,
        "cost_of_transport": 0.32,
        "recovery_rate": 0.97,
        "max_torque_ratio": 0.78,
        "friction_violations": 0,
    }
    ok_cs, cs_niche = archive.upsert(
        step_id=2,
        hypothesis="compliant parallel tendon",
        lean_code="import Axioms.CoDesign",
        sim_config={"k_t": 14.0, "c_t": 1.2, "kp": 24.0},
        sim_result=codesign_sim,
        track="codesign",
    )
    assert ok_cs is True
    assert cs_niche == "codesign:ultra:high:compliant"

    gct_elites = archive.all_elites(track="gct")
    cs_elites = archive.all_elites(track="codesign")
    assert [e["niche_key"] for e in gct_elites] == ["low:compact:tight"]
    assert [e["niche_key"] for e in cs_elites] == ["codesign:ultra:high:compliant"]
    assert cs_elites[0]["sim_result"] == codesign_sim
    assert cs_elites[0]["ate_meters"] == 0.0
    assert cs_elites[0]["max_kv_tokens"] == 0

    assert [p["niche_key"] for p in archive.sample_parents(k=2, track="codesign")] == [
        "codesign:ultra:high:compliant"
    ]
    assert "cot=0.32" in archive.format_summary(track="codesign")
    assert "low:compact:tight" not in archive.format_summary(track="codesign")


def test_archive_migrates_legacy_db_missing_track_and_sim_result_columns(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE elites (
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
        conn.execute(
            """
            INSERT INTO elites VALUES (
                'high:compact:tight', 'high', 'compact', 'tight', 1,
                'legacy elite', 'import GCTAxioms', '{}', 19.5, 0.4, 32000, 0.3,
                '2026-01-01T00:00:00+00:00'
            )
            """
        )

    archive = MAPElitesArchive(db_path)
    legacy_elites = archive.all_elites(track="gct")
    assert len(legacy_elites) == 1
    assert legacy_elites[0]["track"] == "gct"
    assert legacy_elites[0]["hypothesis"] == "legacy elite"

    inserted, niche = archive.upsert(
        step_id=2,
        hypothesis="post-migration codesign",
        lean_code="import Axioms.CoDesign",
        sim_config={"k_t": 8.0},
        sim_result={
            "passed": True,
            "score": 30.0,
            "cost_of_transport": 0.55,
            "recovery_rate": 0.96,
            "max_torque_ratio": 0.8,
            "friction_violations": 0,
        },
        track="codesign",
    )
    assert inserted is True
    assert niche == "codesign:efficient:high:compliant"
    assert len(archive.all_elites()) == 2


@pytest.mark.parametrize(
    ("sim_result", "expected_dims", "expected_key"),
    [
        (
            {
                "ate_meters": 0.42,
                "recovery_rate": 0.96,
                "cost_of_transport": 0.15,
                "max_kv_tokens": 35_000,
            },
            ("tight", "ultra", "compact"),
            "coupled:tight:ultra:compact",
        ),
        (
            {
                "ate_meters": 0.48,
                "recovery_rate": 0.92,
                "cost_of_transport": 0.45,
                "max_kv_tokens": 52_000,
            },
            ("safe", "efficient", "bounded"),
            "coupled:safe:efficient:bounded",
        ),
        (
            {
                "ate_meters": 1.15,
                "recovery_rate": 0.85,
                "cost_of_transport": 0.95,
                "max_kv_tokens": 64_000,
            },
            ("marginal", "heavy", "unbounded"),
            "coupled:marginal:heavy:unbounded",
        ),
    ],
)
def test_coupled_compute_niche_and_key_format(
    sim_result: dict,
    expected_dims: tuple[str, str, str],
    expected_key: str,
) -> None:
    dims = compute_niche({}, sim_result, track="coupled")
    assert dims == expected_dims
    assert format_niche_key(dims, track="coupled") == expected_key


def test_unoccupied_niches_shrinks_as_elites_fill_per_track(tmp_path: Path) -> None:
    archive = MAPElitesArchive(tmp_path / "archive.db")

    gct_initial = archive.unoccupied_niches(track="gct")
    cs_initial = archive.unoccupied_niches(track="codesign")
    coupled_initial = archive.unoccupied_niches(track="coupled")
    assert len(gct_initial) == 18
    assert len(cs_initial) == 8
    assert len(coupled_initial) == 8
    assert "high:compact:tight" in gct_initial
    assert "codesign:ultra:high:compliant" in cs_initial
    assert "coupled:tight:ultra:compact" in coupled_initial

    archive.upsert(
        step_id=1,
        hypothesis="coupled elite",
        lean_code="import Axioms.Coupled",
        sim_config={"use_spatial_rope": True, "bounded_memory": True, "k_t": 12.0},
        sim_result={
            "passed": True,
            "score": 44.0,
            "ate_meters": 0.35,
            "max_kv_tokens": 34_000,
            "flops_giga": 0.3,
            "cost_of_transport": 0.16,
            "recovery_rate": 0.97,
            "max_torque_ratio": 0.68,
            "friction_violations": 0,
        },
        track="coupled",
    )
    archive.upsert(
        step_id=2,
        hypothesis="failing coupled candidate should not fill niche",
        lean_code="import Axioms.Coupled",
        sim_config={},
        sim_result={
            "passed": False,
            "score": 0.0,
            "ate_meters": 0.75,
            "max_kv_tokens": 50_000,
            "flops_giga": 0.4,
            "cost_of_transport": 0.5,
            "recovery_rate": 0.91,
            "max_torque_ratio": 1.2,
            "friction_violations": 2,
        },
        track="coupled",
    )

    coupled_after = archive.unoccupied_niches(track="coupled")
    assert len(coupled_after) == 7
    assert "coupled:tight:ultra:compact" not in coupled_after
    assert "coupled:safe:efficient:bounded" in coupled_after
    assert len(archive.unoccupied_niches(track="gct")) == 18
    assert len(archive.unoccupied_niches(track="codesign")) == 8

    summary = archive.format_summary(track="coupled")
    assert "coupled:tight:ultra:compact" in summary
    assert "ate=0.35m" in summary
    assert "cot=0.16" in summary
