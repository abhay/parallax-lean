import json
from pathlib import Path

import pytest

import promote
from archive import MAPElitesArchive
from promote import derive_namespace_name, generate_report, promote_niche, strip_candidate_wrapper

DISCOVERED_TEMPLATE = """import GCTAxioms
import Axioms.CoDesign

namespace Discovered

end Discovered
"""

VALID_CANDIDATE = """import GCTAxioms

namespace Candidate

open GCTRobotics

def boundedCap (k : Nat) : Nat := k

theorem cap_eq (k : Nat) : boundedCap k = k := rfl

end Candidate
"""


def _setup_workspace(tmp_path: Path) -> tuple[Path, MAPElitesArchive]:
    (tmp_path / "Axioms").mkdir()
    (tmp_path / "Axioms" / "Discovered.lean").write_text(DISCOVERED_TEMPLATE, encoding="utf-8")
    archive = MAPElitesArchive(tmp_path / "archive.db")
    return tmp_path, archive


def test_generate_report_aggregates_elites_statuses_and_recurring_errors(tmp_path: Path) -> None:
    workspace, archive = _setup_workspace(tmp_path)
    archive.upsert(
        step_id=1,
        hypothesis="gct spatial rope",
        lean_code=VALID_CANDIDATE,
        sim_config={"use_spatial_rope": True, "bounded_memory": True},
        sim_result={
            "passed": True,
            "score": 21.0,
            "ate_meters": 0.41,
            "max_kv_tokens": 36_000,
            "flops_giga": 0.35,
        },
        track="gct",
    )
    archive.upsert(
        step_id=2,
        hypothesis="compliant tendon",
        lean_code=(
            "import Axioms.CoDesign\n"
            "namespace CoDesignCandidate\n"
            "theorem ok : True := trivial\n"
            "end CoDesignCandidate\n"
        ),
        sim_config={"k_t": 12.0},
        sim_result={
            "passed": True,
            "score": 48.0,
            "cost_of_transport": 0.35,
            "recovery_rate": 0.97,
            "max_torque_ratio": 0.75,
            "friction_violations": 0,
        },
        track="codesign",
    )

    ledger_rows = [
        {"step": 1, "track": "gct", "status": "VERIFIED"},
        {
            "step": 2,
            "track": "gct",
            "status": "LEAN_FAIL",
            "error": "/tmp/Candidate_w0.lean:12:4: error: unknown identifier 'foo'",
        },
        {
            "step": 3,
            "track": "gct",
            "status": "LEAN_FAIL",
            "error": "/tmp/Candidate_w1.lean:19:2: error: unknown identifier 'foo'",
        },
        {
            "step": 4,
            "track": "gct",
            "status": "FALSIFIED_IN_SIM",
            "sim": {"passed": False, "ate_meters": 2.3, "max_kv_tokens": 90_000},
        },
        {
            "step": 5,
            "track": "codesign",
            "status": "FALSIFIED_IN_SIM",
            "sim": {
                "passed": False,
                "cost_of_transport": 0.95,
                "recovery_rate": 0.70,
                "max_torque_ratio": 1.3,
                "friction_violations": 2,
            },
        },
    ]
    (workspace / "ledger.jsonl").write_text(
        "\n".join(json.dumps(row) for row in ledger_rows) + "\n",
        encoding="utf-8",
    )

    full_report = generate_report(workspace)
    assert "Archive Elites (2 occupied niches):" in full_report
    assert "LEAN_FAIL: 2" in full_report
    assert "FALSIFIED_IN_SIM: 2" in full_report
    assert "(2x) error: unknown identifier 'foo'" in full_report
    assert "ate_exceeded, kv_unbounded" in full_report

    codesign_report = generate_report(workspace, track="codesign")
    assert "Archive Elites (1 occupied niches):" in codesign_report
    assert "codesign:ultra:high:compliant" in codesign_report
    assert "low:compact:tight" not in codesign_report
    assert "high_cot, low_recovery, torque_limit, friction_violation" in codesign_report
    assert "LEAN_FAIL" not in codesign_report


def test_promote_strips_candidate_wrapper_supports_dry_run_and_appends_on_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, archive = _setup_workspace(tmp_path)
    _, niche = archive.upsert(
        step_id=4,
        hypothesis="bounded kv cap",
        lean_code=VALID_CANDIDATE,
        sim_config={"use_spatial_rope": True, "bounded_memory": True},
        sim_result={
            "passed": True,
            "score": 22.5,
            "ate_meters": 0.35,
            "max_kv_tokens": 32_000,
            "flops_giga": 0.3,
        },
        track="gct",
    )

    body = strip_candidate_wrapper(VALID_CANDIDATE)
    assert "import GCTAxioms" not in body
    assert "namespace Candidate" not in body
    assert "end Candidate" not in body
    assert "theorem cap_eq" in body
    assert (
        strip_candidate_wrapper(
            "import GCTAxioms\nnamespace GCTRobotics\ndef x := 1\nend GCTRobotics\n"
        )
        == "open GCTRobotics\ndef x := 1"
    )
    assert derive_namespace_name(niche) == "LowCompactTight"

    dry = promote_niche(workspace, niche, dry_run=True)
    assert dry.ok is True
    assert dry.dry_run is True
    assert dry.namespace_name == "LowCompactTight"
    assert "namespace Discovered.LowCompactTight" in dry.lean_block
    assert "end Discovered.LowCompactTight" in dry.lean_block
    assert "import GCTAxioms" not in dry.lean_block
    assert (workspace / "Axioms" / "Discovered.lean").read_text(encoding="utf-8") == (
        DISCOVERED_TEMPLATE
    )

    monkeypatch.setattr(promote, "run_discovered_lean_check", lambda *_, **__: (True, ""))
    promoted = promote_niche(workspace, niche, namespace_name="BoundedCapV1")
    assert promoted.ok is True
    assert promoted.rolled_back is False
    content = (workspace / "Axioms" / "Discovered.lean").read_text(encoding="utf-8")
    assert "namespace Discovered.BoundedCapV1" in content
    assert "theorem cap_eq (k : Nat) : boundedCap k = k := rfl" in content
    assert "end Discovered.BoundedCapV1" in content


def test_promote_rejects_duplicate_namespace_and_audit_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, archive = _setup_workspace(tmp_path)
    _, good_niche = archive.upsert(
        step_id=1,
        hypothesis="good elite",
        lean_code=VALID_CANDIDATE,
        sim_config={"use_spatial_rope": True, "bounded_memory": True},
        sim_result={
            "passed": True,
            "score": 20.0,
            "ate_meters": 0.4,
            "max_kv_tokens": 30_000,
            "flops_giga": 0.2,
        },
    )
    _, cheat_niche = archive.upsert(
        step_id=2,
        hypothesis="sorry elite",
        lean_code=(
            "import GCTAxioms\nnamespace Candidate\ntheorem bad : True := by sorry\nend Candidate\n"
        ),
        sim_config={
            "use_spatial_rope": True,
            "use_anchor_refresh": True,
            "min_parallax_ctrl": True,
            "causal_window_align": True,
            "bounded_memory": True,
        },
        sim_result={
            "passed": True,
            "score": 99.0,
            "ate_meters": 0.2,
            "max_kv_tokens": 30_000,
            "flops_giga": 0.2,
        },
    )

    monkeypatch.setattr(promote, "run_discovered_lean_check", lambda *_, **__: (True, ""))
    first = promote_niche(workspace, good_niche, namespace_name="UniqueMech")
    assert first.ok is True
    before_dup = (workspace / "Axioms" / "Discovered.lean").read_text(encoding="utf-8")

    dup = promote_niche(workspace, good_niche, namespace_name="UniqueMech")
    assert dup.ok is False
    assert "already exists" in dup.message
    assert (workspace / "Axioms" / "Discovered.lean").read_text(encoding="utf-8") == before_dup

    audit_fail = promote_niche(workspace, cheat_niche, namespace_name="BadMech")
    assert audit_fail.ok is False
    assert "sorry" in audit_fail.message
    assert (workspace / "Axioms" / "Discovered.lean").read_text(encoding="utf-8") == before_dup


def test_promote_rolls_back_discovered_file_when_lean_check_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace, archive = _setup_workspace(tmp_path)
    _, niche = archive.upsert(
        step_id=9,
        hypothesis="broken lean after namespace move",
        lean_code=VALID_CANDIDATE,
        sim_config={"use_spatial_rope": True, "bounded_memory": True},
        sim_result={
            "passed": True,
            "score": 15.0,
            "ate_meters": 0.45,
            "max_kv_tokens": 35_000,
            "flops_giga": 0.3,
        },
    )

    seen_during_check: list[str] = []

    def _failing_lean_check(
        ws: Path,
        discovered_rel: str = "Axioms/Discovered.lean",
        *,
        timeout_s: int = 60,
    ) -> tuple[bool, str]:
        seen_during_check.append((ws / discovered_rel).read_text(encoding="utf-8"))
        return False, "Axioms/Discovered.lean:18:0: error: type mismatch"

    monkeypatch.setattr(promote, "run_discovered_lean_check", _failing_lean_check)

    res = promote_niche(workspace, niche, namespace_name="BrokenMech")
    assert res.ok is False
    assert res.rolled_back is True
    assert "type mismatch" in res.message
    assert seen_during_check and "namespace Discovered.BrokenMech" in seen_during_check[0]
    assert (workspace / "Axioms" / "Discovered.lean").read_text(encoding="utf-8") == (
        DISCOVERED_TEMPLATE
    )
