"""Hard verification and anti-cheat gates for Lean 4 candidates and JAX falsification."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from jax_worker import JaxWorkerPool
    from lean_worker import LeanVerifierPool

IMMUTABLE_AXIOM_FILES: tuple[str, ...] = (
    "GCTAxioms.lean",
    "Axioms/CoDesign.lean",
)

OPTIONAL_IMMUTABLE_AXIOM_FILES: tuple[str, ...] = (
    "Axioms/Coupled.lean",
    "Axioms/MultiLink.lean",
    "Axioms/Biped3Link.lean",
    "Axioms/Biped3D.lean",
    "Axioms/Coupled3D.lean",
    "Axioms/Quadruped3D.lean",
    "Axioms/VerifiedShield.lean",
)

FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sorry", re.compile(r"\bsorry\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("axiom", re.compile(r"(?m)^\s*(?:private\s+|protected\s+)?axiom\b")),
    ("native_decide", re.compile(r"\bnative_decide\b")),
    ("unsafe", re.compile(r"\bunsafe\b")),
    ("implemented_by", re.compile(r"@\[[^\]]*\bimplemented_by\b")),
    ("extern", re.compile(r"@\[[^\]]*\bextern\b")),
)

AXIOM_IMPORT_PATTERN = re.compile(r"(?m)^\s*import\s+(?:GCTAxioms|Axioms(?:\.\w+)?)\b")


def strip_lean_comments(source: str) -> str:
    """Remove Lean 4 line comments (`--`) and arbitrarily nested block comments (`/- ... -/`)."""
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_string = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                i += 1
            continue

        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
            elif ch == '"':
                in_string = False
                i += 1
            else:
                i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
        elif ch == "-" and nxt == "-":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
        else:
            out.append(ch)
            i += 1

    return "".join(out)


def audit_lean_source(source: str, *, require_axiom_import: bool = True) -> tuple[bool, str]:
    """Static anti-cheat audit rejecting sorry, custom axioms, and unsafe escape hatches."""
    cleaned = strip_lean_comments(source)

    for label, pattern in FORBIDDEN_PATTERNS:
        if pattern.search(cleaned):
            return False, f"AUDIT_FAIL: forbidden construct '{label}' detected."

    if require_axiom_import and not AXIOM_IMPORT_PATTERN.search(cleaned):
        return False, "AUDIT_FAIL: Candidate must import GCTAxioms or Axioms."

    return True, ""


def compute_axiom_hashes(
    workspace: Path,
    axiom_files: tuple[str, ...] = IMMUTABLE_AXIOM_FILES,
) -> dict[str, str]:
    """Compute SHA-256 digests for read-only axiom files."""
    hashes: dict[str, str] = {}
    for rel in axiom_files:
        path = workspace / rel
        hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    if axiom_files is IMMUTABLE_AXIOM_FILES:
        for rel in OPTIONAL_IMMUTABLE_AXIOM_FILES:
            path = workspace / rel
            if path.exists():
                hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def verify_axiom_integrity(
    workspace: Path,
    expected_hashes: dict[str, str],
) -> tuple[bool, str]:
    """Verify no read-only axiom file has been modified or deleted."""
    for rel, expected in expected_hashes.items():
        path = workspace / rel
        if not path.exists():
            return False, f"AUDIT_FAIL: immutable axiom file '{rel}' is missing."
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            return False, f"AUDIT_FAIL: immutable axiom file '{rel}' was modified."
    return True, ""


def run_lean_check(
    workspace: Path,
    candidate_rel: str = "Candidate.lean",
    *,
    expected_axiom_hashes: dict[str, str] | None = None,
    timeout_s: int = 45,
    lean_pool: LeanVerifierPool | None = None,
) -> tuple[bool, str]:
    """Execute Gate 1 (static audit + axiom integrity) and Gate 2 (warm LSP or direct Lean)."""
    if expected_axiom_hashes is not None:
        ok_axioms, msg_axioms = verify_axiom_integrity(workspace, expected_axiom_hashes)
        if not ok_axioms:
            return False, msg_axioms

    candidate_path = workspace / candidate_rel
    if not candidate_path.exists():
        return False, f"AUDIT_FAIL: '{candidate_rel}' does not exist."

    source = candidate_path.read_text(encoding="utf-8")
    ok_audit, msg_audit = audit_lean_source(source)
    if not ok_audit:
        return False, msg_audit

    if lean_pool is not None:
        return lean_pool.check_source(
            source,
            fallback_path=candidate_path,
            timeout_s=float(timeout_s),
        )

    from lean_worker import run_direct_lean

    ok, diag = run_direct_lean(candidate_path, workspace, timeout_s=float(timeout_s))
    if ok or not diag.startswith("Failed to resolve LEAN_PATH"):
        return ok, diag

    try:
        proc = subprocess.run(
            ["lake", "env", "lean", str(candidate_path)],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"LEAN_TIMEOUT: kernel check exceeded {timeout_s}s."

    diag = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, diag


TRACK_FALSIFIERS: dict[str, str] = {
    "gct": "falsify_gct.py",
    "codesign": "falsify_codesign.py",
    "coupled": "falsify_coupled.py",
    "multilink": "falsify_multilink.py",
    "biped": "falsify_biped_mujoco.py",
    "biped3d": "falsify_biped3d_mujoco.py",
    "coupled3d": "falsify_coupled3d_mujoco.py",
    "quadruped3d": "falsify_quadruped3d_mujoco.py",
    "quadruped_climb": "falsify_quadruped_climb_mujoco.py",
    "quadruped_parkour": "falsify_quadruped_parkour_mujoco.py",
    "verified_shield": "falsify_verified_shield_mujoco.py",
    "biped3d_climb": "falsify_biped3d_climb_mujoco.py",
}


def run_jax_falsifier(
    sim_cfg: dict[str, Any],
    workspace: Path,
    *,
    adversarial: bool = False,
    track: str = "gct",
    red_team: bool = False,
    timeout_s: int = 60,
    jax_pool: JaxWorkerPool | None = None,
) -> dict[str, Any]:
    """Execute Gate 3: warm JAX worker pool or isolated JAX falsification subprocess."""
    if track not in TRACK_FALSIFIERS:
        raise ValueError(
            f"Unsupported track {track!r}; expected one of {sorted(TRACK_FALSIFIERS)}."
        )

    if jax_pool is not None:
        return jax_pool.evaluate(
            sim_cfg,
            track=track,
            adversarial=adversarial,
            red_team=red_team,
            timeout_s=float(timeout_s),
        )

    cmd = [sys.executable, str(workspace / TRACK_FALSIFIERS[track])]
    if red_team and track == "gct":
        cmd.append("--red-team")
    elif adversarial:
        cmd.append("--adversarial")
    cmd.append(json.dumps(sim_cfg))

    proc = subprocess.run(
        cmd,
        cwd=workspace,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"JAX falsifier failed (exit {proc.returncode}): {(proc.stdout + proc.stderr).strip()}"
        )
    return json.loads(proc.stdout.strip())
