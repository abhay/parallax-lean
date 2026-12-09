from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

from paper_report import (
    build_paper_evidence_markdown,
    extract_verified_theorems,
    main,
    run_gct_ablation_matrix,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_GCT_AUDIT_THEOREMS: set[str] = {
    "bug1_quadratic_cumulative_flops",
    "fix1_constant_bounded_kv",
    "bug2_unbounded_translation_gradient_explosion",
    "fix2_floored_scale_bounds_loss",
    "bug3_train_inference_leakage_gap",
    "fix3_causal_mask_parity",
    "bug4_temporal_rope_loop_oob",
    "fix4_spatial_grid_rope_time_invariant",
}


def test_extract_verified_theorems_finds_gct_audit_suite_and_detects_cheats(
    tmp_path: Path,
) -> None:
    audit_file = REPO_ROOT / "Axioms" / "GCTAudit.lean"
    records = extract_verified_theorems([audit_file], base_dir=REPO_ROOT)

    found_names = {row["theorem"] for row in records}
    assert found_names == EXPECTED_GCT_AUDIT_THEOREMS
    assert len(records) == 8
    assert all(row["file"] == "Axioms/GCTAudit.lean" for row in records)
    assert all(row["audit_status"] == "PASS" for row in records)

    # Commented-out theorems must be ignored and forbidden constructs must fail audit.
    cheated = tmp_path / "Cheated.lean"
    cheated.write_text(
        "-- theorem commented_out : True := trivial\n"
        "/- theorem block_commented : True := trivial -/\n"
        "theorem sneaky_proof : True := by sorry\n",
        encoding="utf-8",
    )
    cheated_records = extract_verified_theorems([cheated], base_dir=tmp_path)
    assert [row["theorem"] for row in cheated_records] == ["sneaky_proof"]
    assert cheated_records[0]["audit_status"].startswith("FAIL")
    assert "sorry" in cheated_records[0]["audit_status"]


def test_gct_ablation_matrix_confirms_baseline_failure_critical_ablations_and_full_fix() -> None:
    rows = run_gct_ablation_matrix()
    by_name = {row["name"]: row for row in rows}

    assert [row["name"] for row in rows] == [
        "baseline_gct",
        "only_bounded_memory",
        "no_anchor_refresh",
        "no_spatial_rope",
        "no_min_parallax",
        "no_causal_align",
        "full_verified_fix",
    ]

    baseline = by_name["baseline_gct"]
    assert baseline["passed"] is False
    assert baseline["scenarios_evaluated"] == 128
    assert baseline["counterexamples_found"] == 128
    assert baseline["score"] == 0.0

    for critical in ("only_bounded_memory", "no_anchor_refresh", "no_spatial_rope"):
        ablated = by_name[critical]
        assert ablated["passed"] is False
        assert ablated["counterexamples_found"] > 0

    full_fix = by_name["full_verified_fix"]
    assert full_fix["passed"] is True
    assert full_fix["counterexamples_found"] == 0
    assert full_fix["scenarios_evaluated"] == 128
    assert full_fix["score"] > 0.0

    # Ablating parallax control or causal alignment strictly degrades worst-case ATE and score.
    for ablated_name in ("no_min_parallax", "no_causal_align"):
        ablated = by_name[ablated_name]
        assert ablated["ate_meters"] > full_fix["ate_meters"]
        assert ablated["score"] < full_fix["score"]


def test_build_paper_evidence_markdown_and_cli_output(tmp_path: Path) -> None:
    markdown = build_paper_evidence_markdown(REPO_ROOT)

    assert "## 1. Verified Lean 4 Theorem Inventory" in markdown
    assert "| File | Theorem | Zero-Sorry Audit |" in markdown
    for thm in EXPECTED_GCT_AUDIT_THEOREMS:
        assert f"`{thm}`" in markdown
    assert "`GCTAxioms.lean`" in markdown
    assert "`Axioms/GCTAudit.lean`" in markdown
    assert "`Axioms/CoDesign.lean`" in markdown
    assert "`Axioms/Discovered.lean`" in markdown

    assert "## 2. GCT 4-Bug Red-Team Ablation Matrix" in markdown
    assert "| `baseline_gct` |" in markdown
    assert "128 / 128" in markdown
    assert "| `full_verified_fix` |" in markdown
    assert "0 / 128" in markdown

    assert "## 3. MAP-Elites Archive Summary" in markdown

    # CLI --json --output writes parseable structured evidence to the requested path.
    out_json = tmp_path / "evidence.json"
    exit_code = main(["--workspace", str(REPO_ROOT), "--json", "--output", str(out_json)])
    assert exit_code == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(payload["ablations"]) == 7
    assert any(t["theorem"] == "bug1_quadratic_cumulative_flops" for t in payload["theorems"])


def test_release_version_and_living_paper_are_synchronized() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lakefile = tomllib.loads((REPO_ROOT / "lakefile.toml").read_text(encoding="utf-8"))
    version = pyproject["project"]["version"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", version), f"Expected semver X.Y.Z, got {version!r}"
    assert lakefile["version"] == version

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert f"**Version {version}**" in readme
    assert f"(v{version})" in readme
    assert f"version = {{{version}}}" in readme

    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    changelog_match = re.search(r"^## \[(\d+\.\d+\.\d+)\]", changelog, re.MULTILINE)
    assert changelog_match is not None
    assert changelog_match.group(1) == version

    paper_tex = (REPO_ROOT / "paper" / "parallax_lean.tex").read_text(encoding="utf-8")
    paper_match = re.search(r"\\newcommand\{\\paperversion\}\{([^}]+)\}", paper_tex)
    assert paper_match is not None
    assert paper_match.group(1) == version

    paper_pdf = REPO_ROOT / "paper" / "parallax_lean.pdf"
    assert paper_pdf.is_file() and paper_pdf.stat().st_size > 0

    citation = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f"version: {version}" in citation
