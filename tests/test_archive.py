import random
from pathlib import Path

from archive import MAPElitesArchive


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
