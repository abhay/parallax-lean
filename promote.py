"""Meta-Supervisor reporting and verified-mechanism promotion into Axioms/Discovered.lean."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from archive import MAPElitesArchive
from verify import audit_lean_source, strip_lean_comments

DISCOVERED_REL = "Axioms/Discovered.lean"
VALID_NAMESPACE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
LEAN_RESERVED_KEYWORDS: frozenset[str] = frozenset(
    {
        "axiom",
        "by",
        "class",
        "def",
        "else",
        "end",
        "if",
        "import",
        "in",
        "inductive",
        "instance",
        "let",
        "match",
        "namespace",
        "open",
        "section",
        "structure",
        "then",
        "theorem",
        "universe",
        "variable",
        "where",
        "with",
    }
)
OUTER_CANDIDATE_NAMESPACES: frozenset[str] = frozenset(
    {
        "Candidate",
        "CoDesignCandidate",
        "CoupledCandidate",
        "MultiLinkCandidate",
        "BipedCandidate",
        "Biped3DCandidate",
        "Coupled3DCandidate",
        "Quadruped3DCandidate",
        "QuadrupedClimbCandidate",
        "QuadrupedParkourCandidate",
        "VerifiedShieldCandidate",
        "Biped3DClimbCandidate",
    }
)
IMPORT_LINE_RE = re.compile(r"^\s*import\s+[\w.]+\s*$")
LOCATION_PREFIX_RE = re.compile(r"^.*?\.lean:\d+:\d+:\s*")


@dataclass(frozen=True)
class PromotionResult:
    ok: bool
    niche_key: str
    namespace_name: str
    message: str
    lean_block: str = ""
    dry_run: bool = False
    rolled_back: bool = False


def derive_namespace_name(niche_key: str) -> str:
    """Derive a valid PascalCase Lean namespace identifier from a niche_key."""
    tokens = [tok for tok in re.split(r"[^A-Za-z0-9]+", niche_key) if tok]
    if not tokens:
        return "PromotedMechanism"
    candidate = "".join(tok[:1].upper() + tok[1:] for tok in tokens)
    if not candidate[0].isalpha() and candidate[0] != "_":
        candidate = f"M{candidate}"
    if candidate in LEAN_RESERVED_KEYWORDS:
        candidate = f"M{candidate}"
    return candidate


def validate_namespace_name(name: str) -> tuple[bool, str]:
    """Validate that a target sub-namespace name is a safe Lean 4 identifier."""
    if not VALID_NAMESPACE_RE.fullmatch(name):
        return (
            False,
            f"Invalid Lean namespace name {name!r}: must match {VALID_NAMESPACE_RE.pattern}.",
        )
    if name in LEAN_RESERVED_KEYWORDS:
        return False, f"Invalid Lean namespace name {name!r}: reserved Lean keyword."
    return True, ""


def strip_candidate_wrapper(lean_code: str) -> str:
    """Remove top-level import statements and outer Candidate namespace wrapper."""
    lines = [line for line in lean_code.splitlines() if not IMPORT_LINE_RE.match(line)]

    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    first_code_idx = next(
        (
            idx
            for idx, line in enumerate(lines)
            if line.strip() and not line.strip().startswith("--")
        ),
        None,
    )
    last_code_idx = next(
        (
            idx
            for idx in range(len(lines) - 1, -1, -1)
            if lines[idx].strip() and not lines[idx].strip().startswith("--")
        ),
        None,
    )

    if first_code_idx is not None and last_code_idx is not None and first_code_idx < last_code_idx:
        ns_match = re.match(r"^\s*namespace\s+([\w.]+)\s*$", lines[first_code_idx])
        if ns_match:
            outer_ns = ns_match.group(1)
            if re.match(rf"^\s*end\s+{re.escape(outer_ns)}\s*$", lines[last_code_idx]):
                if outer_ns in OUTER_CANDIDATE_NAMESPACES:
                    lines.pop(last_code_idx)
                    lines.pop(first_code_idx)
                elif outer_ns in (
                    "GCTRobotics",
                    "CoDesign",
                    "Coupled",
                    "MultiLink",
                    "Biped3Link",
                    "Biped3D",
                    "Coupled3D",
                    "Quadruped3D",
                ):
                    lines.pop(last_code_idx)
                    lines[first_code_idx] = f"open {outer_ns}"

    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    return "\n".join(lines)


def wrap_for_discovered(
    lean_code: str,
    namespace_name: str,
    *,
    niche_key: str,
    step_id: int,
    score: float,
    hypothesis: str,
) -> str:
    """Strip candidate wrapper and enclose declarations in `namespace Discovered.<Name>`."""
    body = strip_candidate_wrapper(lean_code)
    if not body.strip():
        raise ValueError("Candidate Lean body is empty after stripping imports and wrapper.")
    clean_hyp = " ".join(hypothesis.split())
    return (
        f"-- Promoted from niche {niche_key} (step {step_id}, score={score:.4g}): {clean_hyp}\n"
        f"namespace Discovered.{namespace_name}\n\n"
        f"{body}\n\n"
        f"end Discovered.{namespace_name}"
    )


def namespace_exists_in_discovered(discovered_source: str, namespace_name: str) -> bool:
    """Check whether `Discovered.<namespace_name>` is already declared in Discovered.lean."""
    cleaned = strip_lean_comments(discovered_source)
    pattern = re.compile(rf"(?m)^\s*namespace\s+(?:Discovered\.)?{re.escape(namespace_name)}\b")
    return pattern.search(cleaned) is not None


def run_discovered_lean_check(
    workspace: Path,
    discovered_rel: str = DISCOVERED_REL,
    *,
    timeout_s: int = 60,
) -> tuple[bool, str]:
    """Compile `Axioms/Discovered.lean` using cached direct `lean` (with `lake env` fallback)."""
    discovered_path = workspace / discovered_rel
    from lean_worker import run_direct_lean

    ok, diag = run_direct_lean(discovered_path, workspace, timeout_s=float(timeout_s))
    if ok or not diag.startswith("Failed to resolve LEAN_PATH"):
        return ok, diag

    try:
        proc = subprocess.run(
            ["lake", "env", "lean", str(discovered_path)],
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


def promote_niche(
    workspace: Path,
    niche_key: str,
    *,
    namespace_name: str | None = None,
    dry_run: bool = False,
    discovered_rel: str = DISCOVERED_REL,
    timeout_s: int = 60,
) -> PromotionResult:
    """Promote a verified elite from archive.db into Axioms/Discovered.lean with rollback safety."""
    target_ns = namespace_name or derive_namespace_name(niche_key)
    valid_ns, ns_err = validate_namespace_name(target_ns)
    if not valid_ns:
        return PromotionResult(
            ok=False,
            niche_key=niche_key,
            namespace_name=target_ns,
            message=ns_err,
            dry_run=dry_run,
        )

    db_path = workspace / "archive.db"
    if not db_path.exists():
        return PromotionResult(
            ok=False,
            niche_key=niche_key,
            namespace_name=target_ns,
            message=f"Archive database not found at {db_path}.",
            dry_run=dry_run,
        )

    archive = MAPElitesArchive(db_path)
    elite = archive.get_elite(niche_key)
    if elite is None:
        return PromotionResult(
            ok=False,
            niche_key=niche_key,
            namespace_name=target_ns,
            message=f"Niche {niche_key!r} not found in {db_path.name}.",
            dry_run=dry_run,
        )

    ok_audit, audit_msg = audit_lean_source(elite["lean_code"])
    if not ok_audit:
        return PromotionResult(
            ok=False,
            niche_key=niche_key,
            namespace_name=target_ns,
            message=f"Promotion rejected by static audit: {audit_msg}",
            dry_run=dry_run,
        )

    discovered_path = workspace / discovered_rel
    if not discovered_path.exists():
        return PromotionResult(
            ok=False,
            niche_key=niche_key,
            namespace_name=target_ns,
            message=f"Discovered axioms file not found at {discovered_path}.",
            dry_run=dry_run,
        )

    original_source = discovered_path.read_text(encoding="utf-8")
    if namespace_exists_in_discovered(original_source, target_ns):
        return PromotionResult(
            ok=False,
            niche_key=niche_key,
            namespace_name=target_ns,
            message=(
                f"Namespace Discovered.{target_ns} already exists in {discovered_rel}. "
                "Choose a distinct --name."
            ),
            dry_run=dry_run,
        )

    try:
        lean_block = wrap_for_discovered(
            elite["lean_code"],
            target_ns,
            niche_key=niche_key,
            step_id=int(elite["step_id"]),
            score=float(elite["score"]),
            hypothesis=str(elite["hypothesis"]),
        )
    except ValueError as exc:
        return PromotionResult(
            ok=False,
            niche_key=niche_key,
            namespace_name=target_ns,
            message=str(exc),
            dry_run=dry_run,
        )

    if dry_run:
        return PromotionResult(
            ok=True,
            niche_key=niche_key,
            namespace_name=target_ns,
            message=f"[dry-run] Would promote {niche_key} as Discovered.{target_ns}.",
            lean_block=lean_block,
            dry_run=True,
        )

    if original_source.lstrip().startswith("module"):
        appended_block = f"@[expose] public section\n\n{lean_block}\n\nend"
    else:
        appended_block = lean_block
    updated_source = original_source.rstrip() + "\n\n" + appended_block + "\n"
    discovered_path.write_text(updated_source, encoding="utf-8")
    try:
        lean_ok, diag = run_discovered_lean_check(
            workspace,
            discovered_rel=discovered_rel,
            timeout_s=timeout_s,
        )
    except Exception as exc:
        discovered_path.write_text(original_source, encoding="utf-8")
        return PromotionResult(
            ok=False,
            niche_key=niche_key,
            namespace_name=target_ns,
            message=f"Lean check raised an error; rolled back {discovered_rel}: {exc}",
            lean_block=lean_block,
            rolled_back=True,
        )

    if not lean_ok:
        discovered_path.write_text(original_source, encoding="utf-8")
        return PromotionResult(
            ok=False,
            niche_key=niche_key,
            namespace_name=target_ns,
            message=f"Lean check failed; rolled back {discovered_rel}:\n{diag}",
            lean_block=lean_block,
            rolled_back=True,
        )

    return PromotionResult(
        ok=True,
        niche_key=niche_key,
        namespace_name=target_ns,
        message=f"Promoted {niche_key} into {discovered_rel} as Discovered.{target_ns}.",
        lean_block=lean_block,
    )


def _normalize_lean_error(raw_error: str) -> str:
    lines = [line.strip() for line in raw_error.splitlines() if line.strip()]
    if not lines:
        return "unknown lean error"
    chosen = next((line for line in lines if "error:" in line), lines[0])
    chosen = LOCATION_PREFIX_RE.sub("", chosen)
    return chosen[:140]


def _summarize_falsification(entry: dict[str, Any]) -> str:
    sim = entry.get("sim")
    if not isinstance(sim, dict):
        return str(entry.get("error", "falsified"))[:140]

    reasons: list[str] = []
    track = entry.get("track", "gct")
    if track == "codesign":
        cot = sim.get("cost_of_transport")
        if cot is not None and float(cot) >= 0.8:
            reasons.append("high_cot")
        rec = sim.get("recovery_rate")
        if rec is not None and float(rec) < 0.85:
            reasons.append("low_recovery")
        torque = sim.get("max_torque_ratio")
        if torque is not None and float(torque) > 1.0:
            reasons.append("torque_limit")
        fv = sim.get("friction_violations")
        if fv is not None and int(fv) > 0:
            reasons.append("friction_violation")
    else:
        ate = sim.get("ate_meters")
        if ate is not None and float(ate) >= 1.5:
            reasons.append("ate_exceeded")
        kv = sim.get("max_kv_tokens")
        if kv is not None and int(kv) >= 60_000:
            reasons.append("kv_unbounded")
        worst_case = sim.get("worst_case")
        if worst_case:
            reasons.append(f"worst_case={worst_case}")

    return ", ".join(reasons) if reasons else "falsified_in_sim"


def _load_ledger_entries(ledger_path: Path, track: str | None = None) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for raw_line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict):
            continue
        if track is not None and parsed.get("track", "gct") != track:
            continue
        entries.append(parsed)
    return entries


def generate_report(
    workspace: Path,
    *,
    track: str | None = None,
    top_errors: int = 5,
) -> str:
    """Build a concise Meta-Supervisor review report from archive.db and ledger.jsonl."""
    scope_label = track or "all"
    lines: list[str] = [f"=== Meta-Supervisor Report (track={scope_label}) ==="]

    db_path = workspace / "archive.db"
    if db_path.exists():
        archive = MAPElitesArchive(db_path)
        elites = archive.all_elites(track=track)
        lines.append(f"\nArchive Elites ({len(elites)} occupied niches):")
        if elites:
            lines.append(archive.format_summary(limit=len(elites), track=track))
        else:
            lines.append("  (none)")
    else:
        lines.append("\nArchive Elites: archive.db not found.")

    ledger_entries = _load_ledger_entries(workspace / "ledger.jsonl", track=track)
    lines.append(f"\nLedger Summary ({len(ledger_entries)} entries):")
    if not ledger_entries:
        lines.append("  (no ledger entries)")
        return "\n".join(lines)

    status_counts = Counter(str(e.get("status", "UNKNOWN")) for e in ledger_entries)
    for status, count in status_counts.most_common():
        lines.append(f"  - {status}: {count}")

    lean_errors = Counter(
        _normalize_lean_error(str(e.get("error", "")))
        for e in ledger_entries
        if e.get("status") == "LEAN_FAIL"
    )
    if lean_errors:
        lines.append("\nTop LEAN_FAIL Errors:")
        for err, count in lean_errors.most_common(top_errors):
            lines.append(f"  - ({count}x) {err}")

    sim_failures = Counter(
        _summarize_falsification(e) for e in ledger_entries if e.get("status") == "FALSIFIED_IN_SIM"
    )
    if sim_failures:
        lines.append("\nTop FALSIFIED_IN_SIM Failure Modes:")
        for reason, count in sim_failures.most_common(top_errors):
            lines.append(f"  - ({count}x) {reason}")

    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Meta-Supervisor review report and promotion tool for Axioms/Discovered.lean"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--report",
        action="store_true",
        help="Print summary of archive.db elites and ledger.jsonl failure patterns",
    )
    mode.add_argument(
        "--promote",
        metavar="NICHE_KEY",
        help="Promote a verified elite niche from archive.db into Axioms/Discovered.lean",
    )
    parser.add_argument(
        "--track",
        choices=(
            "gct",
            "codesign",
            "coupled",
            "multilink",
            "biped",
            "biped3d",
            "coupled3d",
            "quadruped3d",
            "quadruped_climb",
        ),
        default=None,
        help="Optional track filter for --report",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Target Lean sub-namespace under Discovered (auto-derived if omitted)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview promoted Lean block without modifying Axioms/Discovered.lean",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    workspace = Path(__file__).resolve().parent
    args = parse_args(argv)

    if args.report:
        print(generate_report(workspace, track=args.track))
        return

    result = promote_niche(
        workspace,
        args.promote,
        namespace_name=args.name,
        dry_run=args.dry_run,
    )
    print(result.message)
    if args.dry_run and result.lean_block:
        print("\n" + result.lean_block)
    if not result.ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
