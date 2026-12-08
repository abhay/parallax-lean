"""Reproducible paper evidence exporter for verified Lean 4 theorems, ablations, and MAP-Elites."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from archive import MAPElitesArchive
from benchmark_gct_attention import format_benchmarks_markdown, run_all_benchmarks
from falsify_gct import run_red_team_search
from verify import audit_lean_source, strip_lean_comments

DEFAULT_WORKSPACE = Path(__file__).resolve().parent

DEFAULT_LEAN_FILES: tuple[str, ...] = (
    "GCTAxioms.lean",
    "Axioms/GCTAudit.lean",
    "Axioms/CoDesign.lean",
    "Axioms/Coupled.lean",
    "Axioms/Discovered.lean",
)

DEFAULT_FULL_FIX_CONFIG: dict[str, Any] = {
    "bounded_memory": True,
    "compact_bank_cap": 144,
    "k_window": 32,
    "use_anchor_refresh": True,
    "anchor_refresh_ratio": 0.375,
    "use_spatial_rope": True,
    "spatial_grid_cell_m": 0.5,
    "min_parallax_ctrl": True,
    "min_parallax_ratio": 0.01,
    "causal_window_align": True,
}

TRACK_ORDER: tuple[str, ...] = ("gct", "codesign", "coupled")

THEOREM_DECL_RE = re.compile(
    r"(?m)^\s*(?:(?:private|protected|noncomputable|unsafe)\s+)*theorem\s+([A-Za-z_][A-Za-z0-9_']*)\b"
)


def _display_path(path: Path, base_dir: Path | None) -> str:
    resolved = path.resolve()
    candidates = [base_dir.resolve()] if base_dir is not None else []
    candidates.append(DEFAULT_WORKSPACE.resolve())
    for root in candidates:
        try:
            return resolved.relative_to(root).as_posix()
        except ValueError:
            continue
    return path.name


def extract_verified_theorems(
    lean_paths: list[Path],
    *,
    base_dir: Path | None = None,
) -> list[dict[str, str]]:
    """Extract Lean 4 `theorem` declarations and verify each file passes static anti-cheat audit."""
    records: list[dict[str, str]] = []
    for path in lean_paths:
        source = path.read_text(encoding="utf-8")
        audit_ok, audit_msg = audit_lean_source(source, require_axiom_import=False)
        status = "PASS" if audit_ok else f"FAIL ({audit_msg})"
        cleaned = strip_lean_comments(source)
        file_label = _display_path(path, base_dir)
        for match in THEOREM_DECL_RE.finditer(cleaned):
            records.append(
                {
                    "file": file_label,
                    "theorem": match.group(1),
                    "audit_status": status,
                }
            )
    return records


def load_full_fix_config(archive_path: Path | None = None) -> dict[str, Any]:
    """Load the best `high:compact:tight` config from `archive.db` when available."""
    db_path = archive_path if archive_path is not None else DEFAULT_WORKSPACE / "archive.db"
    if db_path.exists():
        archive = MAPElitesArchive(db_path)
        elite = archive.get_elite("high:compact:tight")
        if elite is not None and isinstance(elite.get("sim_config"), dict):
            return dict(elite["sim_config"])
    return dict(DEFAULT_FULL_FIX_CONFIG)


def _omit_keys(cfg: dict[str, Any], *keys: str) -> dict[str, Any]:
    return {k: v for k, v in cfg.items() if k not in keys}


def run_gct_ablation_matrix(archive_path: Path | None = None) -> list[dict[str, Any]]:
    """Run the 128-corner JAX Red-Team search across structured GCT mechanism ablations."""
    full_cfg = load_full_fix_config(archive_path)
    ablations: list[tuple[str, str, dict[str, Any]]] = [
        ("baseline_gct", "Baseline GCT (unmodified)", {}),
        (
            "only_bounded_memory",
            "Only bounded compact ring bank",
            {
                "bounded_memory": True,
                "compact_bank_cap": full_cfg.get("compact_bank_cap", 144),
                "k_window": full_cfg.get("k_window", 32),
            },
        ),
        (
            "no_anchor_refresh",
            "Full fix without anchor refresh",
            {**_omit_keys(full_cfg, "anchor_refresh_ratio"), "use_anchor_refresh": False},
        ),
        (
            "no_spatial_rope",
            "Full fix without spatial-grid RoPE",
            {**_omit_keys(full_cfg, "spatial_grid_cell_m"), "use_spatial_rope": False},
        ),
        (
            "no_min_parallax",
            "Full fix without active parallax floor",
            {**_omit_keys(full_cfg, "min_parallax_ratio"), "min_parallax_ctrl": False},
        ),
        (
            "no_causal_align",
            "Full fix without causal window alignment",
            {**_omit_keys(full_cfg, "causal_lag_frames"), "causal_window_align": False},
        ),
        ("full_verified_fix", "Full verified 5-mechanism fix", dict(full_cfg)),
    ]

    results: list[dict[str, Any]] = []
    for name, description, cfg in ablations:
        res = run_red_team_search(cfg)
        results.append(
            {
                "name": name,
                "description": description,
                "config": cfg,
                "ate_meters": res["ate_meters"],
                "max_drift_meters": res["max_drift_meters"],
                "max_kv_tokens": res["max_kv_tokens"],
                "flops_giga": res["flops_giga"],
                "counterexamples_found": res["counterexamples_found"],
                "scenarios_evaluated": res["scenarios_evaluated"],
                "score": res["score"],
                "passed": res["passed"],
                "worst_case": res["worst_case"],
            }
        )
    return results


def collect_archive_summary(archive_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Group verified MAP-Elites archive entries by track without creating missing databases."""
    if not archive_path.exists():
        return {}
    archive = MAPElitesArchive(archive_path)
    elites = archive.all_elites()
    by_track: dict[str, list[dict[str, Any]]] = {}
    for elite in elites:
        track = str(elite.get("track", "gct"))
        by_track.setdefault(track, []).append(
            {
                "niche_key": elite["niche_key"],
                "track": track,
                "step_id": elite["step_id"],
                "score": elite["score"],
                "ate_meters": elite["ate_meters"],
                "max_kv_tokens": elite["max_kv_tokens"],
                "flops_giga": elite["flops_giga"],
                "sim_config": elite["sim_config"],
                "sim_result": elite["sim_result"],
            }
        )

    ordered: dict[str, list[dict[str, Any]]] = {}
    for track in TRACK_ORDER:
        if track in by_track:
            ordered[track] = by_track[track]
    for track, rows in by_track.items():
        if track not in ordered:
            ordered[track] = rows
    return ordered


def build_paper_evidence_payload(
    workspace: Path = DEFAULT_WORKSPACE,
    *,
    include_benchmarks: bool = True,
) -> dict[str, Any]:
    """Collect verified theorems, GCT ablations, archive summary, and JAX tensor benchmarks."""
    lean_paths = [workspace / rel for rel in DEFAULT_LEAN_FILES if (workspace / rel).exists()]
    theorems = extract_verified_theorems(lean_paths, base_dir=workspace)
    ablations = run_gct_ablation_matrix(archive_path=workspace / "archive.db")
    archive_summary = collect_archive_summary(workspace / "archive.db")
    payload: dict[str, Any] = {
        "theorems": theorems,
        "ablations": ablations,
        "archive": archive_summary,
    }
    if include_benchmarks:
        payload["benchmarks"] = run_all_benchmarks()
    return payload


def _format_markdown_from_payload(payload: dict[str, Any]) -> str:
    theorems: list[dict[str, str]] = payload["theorems"]
    ablations: list[dict[str, Any]] = payload["ablations"]
    archive_summary: dict[str, list[dict[str, Any]]] = payload["archive"]

    lines: list[str] = [
        "# Parallax-Lean Reproducible Paper Evidence",
        "",
        "## 1. Verified Lean 4 Theorem Inventory",
        "",
        "| File | Theorem | Zero-Sorry Audit |",
        "| --- | --- | --- |",
    ]
    for row in theorems:
        lines.append(f"| `{row['file']}` | `{row['theorem']}` | {row['audit_status']} |")

    passed_theorems = sum(1 for row in theorems if row["audit_status"] == "PASS")
    lines.extend(
        [
            "",
            f"Verified theorems passing zero-`sorry`/zero-custom-`axiom` static audit: "
            f"**{passed_theorems} / {len(theorems)}**.",
            "",
            "## 2. GCT 4-Bug Red-Team Ablation Matrix",
            "",
            "| Configuration | Worst ATE (m) | Max KV Tokens | GFLOPs "
            "| Red-Team CEX | Score | Status |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in ablations:
        status = "PASS" if row["passed"] else "FAIL"
        cex = f"{row['counterexamples_found']} / {row['scenarios_evaluated']}"
        lines.append(
            f"| `{row['name']}` | {row['ate_meters']:.4f} | {row['max_kv_tokens']:,} "
            f"| {row['flops_giga']:.2f} | {cex} | {row['score']:.4f} | {status} |"
        )

    lines.extend(["", "## 3. MAP-Elites Archive Summary", ""])
    if not archive_summary:
        lines.append("No verified MAP-Elites archive entries found.")
    else:
        for track, elites in archive_summary.items():
            lines.append(f"### Track: `{track}`")
            lines.append("")
            if track == "codesign":
                lines.append("| Niche | Step | Score | CoT | Recovery Rate | Max Torque Ratio |")
                lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
                for elite in elites:
                    sim = elite["sim_result"]
                    cot = sim.get("cost_of_transport", "n/a")
                    rec = sim.get("recovery_rate", "n/a")
                    torque = sim.get("max_torque_ratio", "n/a")
                    lines.append(
                        f"| `{elite['niche_key']}` | {elite['step_id']} | {elite['score']:.4f} "
                        f"| {cot} | {rec} | {torque} |"
                    )
            elif track == "gct":
                lines.append("| Niche | Step | Score | ATE (m) | Max KV Tokens | GFLOPs |")
                lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
                for elite in elites:
                    lines.append(
                        f"| `{elite['niche_key']}` | {elite['step_id']} | {elite['score']:.4f} "
                        f"| {elite['ate_meters']:.4f} | {elite['max_kv_tokens']:,} "
                        f"| {elite['flops_giga']:.2f} |"
                    )
            elif track == "coupled":
                lines.append(
                    "| Niche | Step | Score | ATE (m) | Max KV Tokens | CoT | Recovery Rate |"
                )
                lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
                for elite in elites:
                    sim = elite["sim_result"]
                    cot = sim.get("cost_of_transport", "n/a")
                    rec = sim.get("recovery_rate", "n/a")
                    lines.append(
                        f"| `{elite['niche_key']}` | {elite['step_id']} | {elite['score']:.4f} "
                        f"| {elite['ate_meters']:.4f} | {elite['max_kv_tokens']:,} "
                        f"| {cot} | {rec} |"
                    )
            else:
                lines.append("| Niche | Step | Score | ATE (m) | Max KV Tokens | Metrics |")
                lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
                for elite in elites:
                    sim_summary = json.dumps(elite["sim_result"], sort_keys=True)
                    lines.append(
                        f"| `{elite['niche_key']}` | {elite['step_id']} | {elite['score']:.4f} "
                        f"| {elite['ate_meters']:.4f} | {elite['max_kv_tokens']:,} "
                        f"| `{sim_summary}` |"
                    )
            lines.append("")

    benchmarks = payload.get("benchmarks")
    if benchmarks is not None:
        lines.extend(
            [
                "## 4. Real JAX Q/K/V, RoPE & Gradient Micro-Benchmarks",
                "",
                format_benchmarks_markdown(benchmarks).rstrip(),
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def build_paper_evidence_markdown(
    workspace: Path = DEFAULT_WORKSPACE,
    *,
    include_benchmarks: bool = True,
) -> str:
    """Build a complete Markdown evidence report for the given workspace."""
    payload = build_paper_evidence_payload(workspace, include_benchmarks=include_benchmarks)
    return _format_markdown_from_payload(payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export verified Lean 4 theorems, GCT ablations, and MAP-Elites evidence."
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=DEFAULT_WORKSPACE,
        help="Workspace root directory (defaults to repository root).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write the rendered report (prints to stdout if omitted).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON instead of Markdown.",
    )
    parser.add_argument(
        "--no-benchmarks",
        action="store_true",
        help="Skip real JAX Q/K/V RoPE & gradient micro-benchmarks.",
    )
    args = parser.parse_args(argv)
    include_benchmarks = not args.no_benchmarks

    if args.as_json:
        rendered = (
            json.dumps(
                build_paper_evidence_payload(args.workspace, include_benchmarks=include_benchmarks),
                indent=2,
            )
            + "\n"
        )
    else:
        rendered = build_paper_evidence_markdown(
            args.workspace, include_benchmarks=include_benchmarks
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
