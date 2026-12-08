from pathlib import Path

import pytest

from verify import audit_lean_source, compute_axiom_hashes, verify_axiom_integrity


@pytest.mark.parametrize(
    ("code", "expected_label"),
    [
        ("import GCTAxioms\ntheorem t : True := by sorry\n", "sorry"),
        ("import GCTAxioms\ntheorem t : True := by admit\n", "admit"),
        ("import GCTAxioms\naxiom cheat : False\n", "axiom"),
        ("import GCTAxioms\ntheorem t : 1 = 1 := by native_decide\n", "native_decide"),
        ("import GCTAxioms\nunsafe def f : Nat := 0\n", "unsafe"),
        ("import GCTAxioms\n@[implemented_by id] def f (x : Nat) := x\n", "implemented_by"),
    ],
)
def test_audit_rejects_forbidden_constructs(code: str, expected_label: str) -> None:
    ok, msg = audit_lean_source(code)
    assert not ok
    assert expected_label in msg


def test_audit_ignores_forbidden_words_inside_comments() -> None:
    code = """
import GCTAxioms
-- Never use sorry or axiom here
/- Nested /- sorry admit unsafe -/ comment -/
theorem ok : True := trivial
"""
    ok, msg = audit_lean_source(code)
    assert ok, msg


def test_audit_requires_axiom_import() -> None:
    ok, msg = audit_lean_source("theorem standalone : True := trivial\n")
    assert not ok
    assert "import" in msg


def test_axiom_integrity_detects_tampering_and_deletion(tmp_path: Path) -> None:
    (tmp_path / "GCTAxioms.lean").write_text("namespace GCTRobotics\nend GCTRobotics\n")
    (tmp_path / "Axioms").mkdir()
    (tmp_path / "Axioms" / "CoDesign.lean").write_text("namespace CoDesign\nend CoDesign\n")

    hashes = compute_axiom_hashes(tmp_path)
    assert verify_axiom_integrity(tmp_path, hashes) == (True, "")

    (tmp_path / "GCTAxioms.lean").write_text("axiom cheated : False\n")
    ok, msg = verify_axiom_integrity(tmp_path, hashes)
    assert not ok
    assert "modified" in msg

    (tmp_path / "GCTAxioms.lean").write_text("namespace GCTRobotics\nend GCTRobotics\n")
    (tmp_path / "Axioms" / "CoDesign.lean").unlink()
    ok_missing, msg_missing = verify_axiom_integrity(tmp_path, hashes)
    assert not ok_missing
    assert "missing" in msg_missing
