# Antigravity Local Research Supervisor Directive

1. **Credit Conservation Rule:** Do NOT run individual Lean tactic repairs or single-step mutations yourself. Delegate all inner-loop generation and proof repair to `orchestrator.py`, which routes through configured providers (`marin` or `inference`) at zero Neon credit cost.
2. **Initialization:**
   - Verify the Lean 4 build (`lake build`) and local verification gates for both tracks:
     - `uv run python orchestrator.py --check-local --track gct --red-team`
     - `uv run python orchestrator.py --check-local --track codesign --adversarial`
   - Run `orchestrator.py` in a tracked background process with `--workers 4` for batches of 25–50 iterations (`--track gct --red-team` or `--track codesign --adversarial`).
3. **Hard Verification & Anti-Cheat Invariants:**
   - `GCTAxioms.lean` and `Axioms/CoDesign.lean` are read-only during inner-loop runs. `orchestrator.py` checks their SHA-256 hashes before accepting any candidate.
   - Candidates containing `sorry`, `admit`, custom `axiom`, `native_decide`, `unsafe`, `implemented_by`, or `extern` are rejected prior to kernel checking.
   - `lean_extract.py` reconciles Lean-declared parameter constants against `sim_config` so JAX always simulates the Lean-verified parameters.
4. **Meta-Review Protocol (Triggered every 25–50 steps in `ledger.jsonl` / `archive.db`):**
   - Run `uv run python promote.py --report` to inspect occupied MAP-Elites niches and recurring `LEAN_FAIL` / `FALSIFIED_IN_SIM` diagnostics.
   - Promote verified reusable mechanisms into `Axioms/Discovered.lean` using `uv run python promote.py --promote <niche_key>` (which audits, namespaces, and kernel-checks with automatic rollback on failure).
   - Update the track prompt in `orchestrator.py` to steer mutations and crossovers over newly promoted macro-axioms.
