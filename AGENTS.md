# Contributor & Agent Guide (`parallax-lean`)

This repository contains the hardware-agnostic Lean 4 formal proofs, differentiable JAX/PyTorch streaming 3D perception implementations (including the **Verified-GCT** formal audit and patch of `Robbyant/lingbot-map`), MuJoCo/JAX co-design gym, and technical paper for **parallax-lean**.

## Scope & Boundaries

- Keep `parallax-lean` strictly general and open-science (no proprietary robot bundles, internal deployment configs, or third-party recordings). Downstream robot-specific integrations should consume `parallax-lean` as a Lake and Python dependency rather than adding hardware-specific files here.
- Never commit `.env`, `archive.db*`, `ledger.jsonl`, or temporary LaTeX build artifacts.

## Toolchains & Standard Checks

Run all four checks before opening a PR or cutting a version bump:

```bash
lake build
uv run ruff format --check .
uv run ruff check .
uv run pytest -q
```

- **Lean 4:** Toolchain is pinned in `lean-toolchain` (Lean 4.36.0 + Mathlib4 `v4.36.0`). All library modules use Lean 4.36 `module` headers (`@[expose] public section`).
- **Python:** Manage dependencies exclusively with `uv` (`uv sync`, `uv run ...`). Lint and format with `ruff`.

## Trusted Computing Base (TCB) & Proof Rules

- **Zero `sorry`s, zero custom axioms.** Every theorem in `GCTAxioms.lean` and `Axioms/*.lean` must compile with zero warnings and zero `sorry`/`admit`/`native_decide`/`unsafe`/`extern`/`implemented_by`.
- **Authoritative Lean-to-Sim extraction:** When modifying candidate structures or adding tracks, keep `lean_extract.py` authoritative so simulator configs always reconcile against the Lean-declared constants.
- **Keep `Axioms/Discovered.lean` promotion-gated:** Only promote elites that pass both Lean 4 kernel checks and falsification suites via `promote.py`.

## Versioning & Technical Paper Workflow

The repository version (`lakefile.toml`, `pyproject.toml`), root `CHANGELOG.md`, and technical paper (`paper/parallax_lean.tex` + tracked `paper/parallax_lean.pdf`) move together:

1. Update theorems, benchmarks, and `paper/parallax_lean.tex`.
2. Recompile the tracked PDF with `tectonic paper/parallax_lean.tex` and verify zero layout warnings.
3. Bump `version` in `lakefile.toml`, `pyproject.toml`, and the paper header, and add an entry to `CHANGELOG.md`.
