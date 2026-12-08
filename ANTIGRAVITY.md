# Antigravity Local Research Supervisor Directive

1. **Credit Conservation Rule:** Do NOT run individual Lean tactic repairs or single-step mutations yourself. Delegate all inner-loop generation and proof repair to `orchestrator.py`, which routes through local Marin vLLM/SGLang endpoints at zero Neon credit cost.
2. **Initialization:**
   - Verify the Lean 4 build (`lake build`) and local verification gates (`uv run python orchestrator.py --check-local`).
   - Run `uv run python orchestrator.py --steps 50` (add `--adversarial` for Red-Team boundary stress testing) in a tracked background process.
3. **Hard Verification & Anti-Cheat Invariants:**
   - `GCTAxioms.lean` and `Axioms/CoDesign.lean` are read-only during inner-loop runs. `orchestrator.py` checks their SHA-256 hashes before accepting any candidate.
   - Candidates containing `sorry`, `admit`, custom `axiom`, `native_decide`, `unsafe`, `implemented_by`, or `extern` are rejected prior to kernel checking.
4. **Meta-Review Protocol (Triggered every 25–50 steps in `ledger.jsonl` / `archive.db`):**
   - Inspect `ledger.jsonl` for recurring `LEAN_FAIL` or `FALSIFIED_IN_SIM` patterns and review occupied niches in `archive.db`.
   - When a novel mechanism passes both Lean 4 and JAX (e.g., *Spatial-Grid RoPE*, *Condition-Number Anchor Refresh*, *Active Parallax Gait Coupling*, or *Compliant Morphology Co-Design*), extract its verified Lean definitions and theorems into `Axioms/Discovered.lean` as reusable building blocks.
   - Update `PROPOSER_SYSTEM_PROMPT` in `orchestrator.py` to steer mutations and crossovers over the newly promoted mechanisms.
