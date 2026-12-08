import asyncio
import json
import subprocess
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest

import orchestrator
import verify
from archive import MAPElitesArchive
from orchestrator import (
    CODESIGN_PROPOSER_SYSTEM_PROMPT,
    COUPLED_PROPOSER_SYSTEM_PROMPT,
    OrchestratorConfig,
    build_exploration_directive,
    extract_json_object,
    extract_lean_code,
    load_dotenv,
    parse_args,
    run_loop,
    step_iteration,
)
from providers import ModelSpec, ProviderSpec


def test_extract_lean_code_strips_think_blocks_and_fences() -> None:
    raw = (
        "<think>Let's prove this using omega.</think>\n"
        "```lean4\nimport GCTAxioms\ntheorem ok : True := trivial\n```\n"
    )
    assert extract_lean_code(raw) == "import GCTAxioms\ntheorem ok : True := trivial\n"


def test_extract_json_object_tolerates_think_blocks_and_fences() -> None:
    raw = (
        "<think>Planning mutation...</think>\n"
        "```json\n"
        '{"hypothesis": "bound kv", "lean_code": "import GCTAxioms", "sim_config": {"T": 1000}}\n'
        "```"
    )
    parsed = extract_json_object(raw)
    assert parsed["hypothesis"] == "bound kv"
    assert parsed["sim_config"] == {"T": 1000}


def test_load_dotenv_parses_secrets_without_overwriting_existing(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nMARIN_API_KEY="secret-token"\nexport OTHER_API_KEY=other-token\n'
    )
    env = {"OTHER_API_KEY": "shell-override"}
    load_dotenv(env_file, environ=env)

    assert env["MARIN_API_KEY"] == "secret-token"
    assert env["OTHER_API_KEY"] == "shell-override"


def test_provider_role_splitting_and_fallback() -> None:
    multi = ProviderSpec(
        base_url="https://example.test/v1",
        api_key_env="TEST_KEY",
        models=(ModelSpec(id="arch-pro", tier="pro"), ModelSpec(id="proof-flash", tier="flash")),
    )
    assert multi.resolve_roles() == ("arch-pro", "proof-flash")
    assert multi.resolve_roles(proposer_override="custom-p") == ("custom-p", "proof-flash")

    single = ProviderSpec(
        base_url="https://example.test/v1",
        api_key_env="TEST_KEY",
        models=(ModelSpec(id="only-flash", tier="flash"),),
    )
    assert single.resolve_roles() == ("only-flash", "only-flash")


def _make_workspace(tmp_path: Path) -> Path:
    (tmp_path / "GCTAxioms.lean").write_text("namespace GCTRobotics\nend GCTRobotics\n")
    (tmp_path / "Axioms").mkdir()
    (tmp_path / "Axioms" / "CoDesign.lean").write_text("namespace CoDesign\nend CoDesign\n")
    (tmp_path / "Axioms" / "Coupled.lean").write_text("namespace Coupled\nend Coupled\n")
    (tmp_path / "Candidate.lean").write_text("import GCTAxioms\n-- starter\n")
    (tmp_path / "CoDesignCandidate.lean").write_text("import Axioms.CoDesign\n-- starter\n")
    (tmp_path / "CoupledCandidate.lean").write_text("import Axioms.Coupled\n-- starter\n")
    return tmp_path


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self.choices = [types.SimpleNamespace(message=types.SimpleNamespace(content=content))]


class _FakeCompletions:
    def __init__(self, proposals: list[dict[str, Any]], seen_messages: list[list[dict[str, str]]]):
        self._proposals = proposals
        self._seen_messages = seen_messages
        self._idx = 0

    async def create(self, **kwargs: Any) -> _FakeResponse:
        self._seen_messages.append(kwargs["messages"])
        idx = self._idx
        self._idx += 1
        await asyncio.sleep(0.01)
        return _FakeResponse(json.dumps(self._proposals[idx]))


class _FakeClient:
    def __init__(self, proposals: list[dict[str, Any]]) -> None:
        self.seen_messages: list[list[dict[str, str]]] = []
        self.chat = types.SimpleNamespace(
            completions=_FakeCompletions(proposals, self.seen_messages)
        )
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def test_run_loop_concurrent_workers_isolate_scratch_and_serialize_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = _make_workspace(tmp_path)
    proposals = [
        {
            "hypothesis": f"candidate-{i}",
            "lean_code": f"import GCTAxioms\ndef k_window : Nat := {8 + i}\n",
            "sim_config": {
                "use_spatial_rope": True,
                "bounded_memory": True,
                "use_anchor_refresh": i >= 2,
                "min_parallax_ctrl": i >= 2,
                "causal_window_align": i >= 3,
                "k_window": 4,
            },
        }
        for i in range(4)
    ]
    fake_client = _FakeClient(proposals)
    monkeypatch.setattr(orchestrator, "AsyncOpenAI", lambda **_: fake_client)

    fake_lean_extract = types.ModuleType("lean_extract")

    def _fake_reconcile(
        lean_source: str,
        proposed_config: dict[str, Any],
        track: str = "gct",
    ) -> tuple[dict[str, Any], list[str]]:
        out = dict(proposed_config)
        out["k_window"] = 10
        return out, [f"k_window: proposed={proposed_config.get('k_window')} lean=10 ({track})"]

    fake_lean_extract.reconcile_sim_config = _fake_reconcile  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lean_extract", fake_lean_extract)

    barrier = threading.Barrier(2, timeout=5.0)
    seen_candidates: list[str] = []
    seen_lock = threading.Lock()
    barrier_passed = False

    def _fake_lean_check(
        ws: Path,
        candidate_rel: str = "Candidate.lean",
        *,
        expected_axiom_hashes: dict[str, str] | None = None,
        timeout_s: int = 45,
    ) -> tuple[bool, str]:
        nonlocal barrier_passed
        assert (ws / candidate_rel).exists()
        with seen_lock:
            seen_candidates.append(candidate_rel)
            should_sync = not barrier_passed
        if should_sync:
            try:
                barrier.wait()
                with seen_lock:
                    barrier_passed = True
            except threading.BrokenBarrierError:
                pass
        return True, ""

    def _fake_jax_falsifier(
        sim_cfg: dict[str, Any],
        ws: Path,
        *,
        adversarial: bool = False,
        track: str = "gct",
        red_team: bool = False,
        timeout_s: int = 60,
    ) -> dict[str, Any]:
        assert track == "gct"
        assert red_team is True
        assert sim_cfg["k_window"] == 10
        flags = sum(
            1
            for k in (
                "use_spatial_rope",
                "bounded_memory",
                "use_anchor_refresh",
                "min_parallax_ctrl",
                "causal_window_align",
            )
            if sim_cfg.get(k)
        )
        return {
            "passed": True,
            "score": 10.0 + flags * 3.0,
            "ate_meters": 0.4,
            "max_kv_tokens": 35_000,
            "flops_giga": 0.3,
        }

    monkeypatch.setattr(orchestrator, "run_lean_check", _fake_lean_check)
    monkeypatch.setattr(orchestrator, "run_jax_falsifier", _fake_jax_falsifier)

    cfg = OrchestratorConfig(
        workspace=workspace,
        provider="marin",
        base_url="https://example.test/v1",
        api_key="test-key",
        proposer_model="proposer",
        prover_model="prover",
        steps=4,
        repair_rounds=1,
        workers=2,
        track="gct",
        red_team=True,
    )

    entries = asyncio.run(run_loop(cfg))
    assert fake_client.closed is True
    assert barrier_passed is True
    assert {Path(name).stem.split("_")[-1] for name in seen_candidates} == {"w0", "w1"}
    assert all(name.startswith("Candidate_gct_") for name in seen_candidates)
    assert list(workspace.glob("Candidate_*.lean")) == []

    assert [e["step"] for e in entries] == [1, 2, 3, 4]
    assert all(e["status"] == "VERIFIED" for e in entries)
    assert all(e["sim_config"]["k_window"] == 10 for e in entries)
    assert all(e["param_mismatches"] for e in entries)

    ledger_lines = (workspace / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ledger_lines) == 4
    parsed_ledger = [json.loads(line) for line in ledger_lines]
    assert {row["step"] for row in parsed_ledger} == {1, 2, 3, 4}

    archive = MAPElitesArchive(workspace / "archive.db")
    niches = {e["niche_key"] for e in archive.all_elites(track="gct")}
    assert niches == {"low:compact:tight", "medium:compact:tight", "high:compact:tight"}
    assert "def k_window" in (workspace / "Candidate.lean").read_text(encoding="utf-8")


def test_step_iteration_codesign_track_routes_axioms_and_reconciles_params(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = _make_workspace(tmp_path)
    proposal = {
        "hypothesis": "elastic tendon energy shaping",
        "lean_code": (
            "import Axioms.CoDesign\n"
            "namespace CoDesignCandidate\n"
            "def k_t : Float := 15.0\n"
            "end CoDesignCandidate\n"
        ),
        "sim_config": {"k_t": 0.0, "c_t": 1.2, "kp": 24.0},
    }
    client = _FakeClient([proposal])

    fake_lean_extract = types.ModuleType("lean_extract")

    def _reconcile(
        lean_source: str,
        proposed_config: dict[str, Any],
        track: str = "gct",
    ) -> tuple[dict[str, Any], list[str]]:
        assert track == "codesign"
        merged = dict(proposed_config)
        merged["k_t"] = 15.0
        return merged, ["k_t: proposed=0.0 overridden by lean=15.0"]

    fake_lean_extract.reconcile_sim_config = _reconcile  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lean_extract", fake_lean_extract)

    jax_calls: list[dict[str, Any]] = []

    def _fake_lean_check(
        ws: Path,
        candidate_rel: str = "Candidate.lean",
        *,
        expected_axiom_hashes: dict[str, str] | None = None,
        timeout_s: int = 45,
    ) -> tuple[bool, str]:
        assert candidate_rel.startswith("Candidate_codesign_")
        assert candidate_rel.endswith("_w3.lean")
        return True, ""

    def _fake_jax_falsifier(
        sim_cfg: dict[str, Any],
        ws: Path,
        *,
        adversarial: bool = False,
        track: str = "gct",
        red_team: bool = False,
        timeout_s: int = 60,
    ) -> dict[str, Any]:
        jax_calls.append(
            {
                "sim_cfg": sim_cfg,
                "adversarial": adversarial,
                "track": track,
                "red_team": red_team,
            }
        )
        return {
            "passed": True,
            "score": 55.0,
            "cost_of_transport": 0.34,
            "recovery_rate": 0.96,
            "max_torque_ratio": 0.72,
            "friction_violations": 0,
        }

    monkeypatch.setattr(orchestrator, "run_lean_check", _fake_lean_check)
    monkeypatch.setattr(orchestrator, "run_jax_falsifier", _fake_jax_falsifier)

    cfg = OrchestratorConfig(
        workspace=workspace,
        provider="marin",
        base_url="https://example.test/v1",
        api_key="test-key",
        proposer_model="proposer",
        prover_model="prover",
        steps=1,
        adversarial=True,
        track="codesign",
        workers=1,
    )
    archive = MAPElitesArchive(workspace / "archive.db")
    entry = asyncio.run(
        step_iteration(
            step_id=7,
            cfg=cfg,
            client=client,  # type: ignore[arg-type]
            archive=archive,
            axiom_hashes={},
            worker_id=3,
        )
    )

    assert client.seen_messages[0][0]["content"] == CODESIGN_PROPOSER_SYSTEM_PROMPT
    assert "Axioms/CoDesign.lean" in client.seen_messages[0][1]["content"]
    assert jax_calls == [
        {
            "sim_cfg": {"k_t": 15.0, "c_t": 1.2, "kp": 24.0},
            "adversarial": True,
            "track": "codesign",
            "red_team": False,
        }
    ]
    assert entry["status"] == "VERIFIED"
    assert entry["track"] == "codesign"
    assert entry["niche"] == "codesign:ultra:high:compliant"
    assert entry["param_mismatches"] == ["k_t: proposed=0.0 overridden by lean=15.0"]
    assert "def k_t" in (workspace / "CoDesignCandidate.lean").read_text(encoding="utf-8")
    assert list(workspace.glob("Candidate_codesign_*.lean")) == []


def test_parse_args_and_jax_falsifier_track_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parsed = parse_args(["--workers", "4", "--track", "codesign", "--adversarial"])
    assert parsed.workers == 4
    assert parsed.track == "codesign"
    assert parsed.adversarial is True
    assert parsed.red_team is False

    parsed_coupled = parse_args(["--track", "coupled", "--adversarial"])
    assert parsed_coupled.track == "coupled"
    assert parsed_coupled.adversarial is True

    with pytest.raises(SystemExit):
        parse_args(["--workers", "0"])

    captured_cmds: list[list[str]] = []

    def _fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(cmd)
        return subprocess.CompletedProcess(
            cmd, 0, stdout='{"passed": true, "score": 1.0}', stderr=""
        )

    monkeypatch.setattr(verify.subprocess, "run", _fake_subprocess_run)

    verify.run_jax_falsifier(
        {"k_window": 8}, tmp_path, adversarial=True, track="gct", red_team=True
    )
    verify.run_jax_falsifier(
        {"k_window": 8}, tmp_path, adversarial=True, track="gct", red_team=False
    )
    verify.run_jax_falsifier(
        {"k_t": 10.0}, tmp_path, adversarial=True, track="codesign", red_team=True
    )
    verify.run_jax_falsifier(
        {"k_window": 16, "k_t": 10.0}, tmp_path, adversarial=True, track="coupled", red_team=True
    )

    assert captured_cmds[0][1].endswith("falsify_gct.py")
    assert "--red-team" in captured_cmds[0]
    assert "--adversarial" not in captured_cmds[0]
    assert captured_cmds[1][1].endswith("falsify_gct.py")
    assert "--adversarial" in captured_cmds[1]
    assert "--red-team" not in captured_cmds[1]
    assert captured_cmds[2][1].endswith("falsify_codesign.py")
    assert "--adversarial" in captured_cmds[2]
    assert "--red-team" not in captured_cmds[2]
    assert captured_cmds[3][1].endswith("falsify_coupled.py")
    assert "--adversarial" in captured_cmds[3]
    assert "--red-team" not in captured_cmds[3]


def test_tiered_proposer_scheduling_and_jax_pre_screen_skips_lean(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    multi = ProviderSpec(
        base_url="https://example.test/v1",
        api_key_env="TEST_KEY",
        models=(ModelSpec(id="arch-pro", tier="pro"), ModelSpec(id="proof-flash", tier="flash")),
    )
    selected = [multi.select_proposer_for_step(step, pro_ratio=0.2) for step in range(1, 7)]
    assert selected == [
        ("arch-pro", "proof-flash"),
        ("proof-flash", None),
        ("proof-flash", None),
        ("proof-flash", None),
        ("proof-flash", None),
        ("arch-pro", "proof-flash"),
    ]

    workspace = _make_workspace(tmp_path)
    proposal = {
        "hypothesis": "physically failing candidate",
        "lean_code": "import GCTAxioms\ntheorem t : True := trivial\n",
        "sim_config": {},
    }
    client = _FakeClient([proposal])

    lean_called = False

    def _fail_if_lean_called(*args: Any, **kwargs: Any) -> tuple[bool, str]:
        nonlocal lean_called
        lean_called = True
        return True, ""

    def _failing_jax(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "passed": False,
            "score": 0.0,
            "ate_meters": 50.0,
            "max_kv_tokens": 96_000,
            "flops_giga": 1.0,
        }

    monkeypatch.setattr(orchestrator, "run_lean_check", _fail_if_lean_called)
    monkeypatch.setattr(orchestrator, "run_jax_falsifier", _failing_jax)

    cfg = OrchestratorConfig(
        workspace=workspace,
        provider="marin",
        base_url="https://example.test/v1",
        api_key="test-key",
        proposer_model="proposer",
        prover_model="prover",
        steps=1,
        jax_first=True,
        use_warm_workers=False,
    )
    archive = MAPElitesArchive(workspace / "archive.db")
    entry = asyncio.run(
        step_iteration(
            step_id=1,
            cfg=cfg,
            client=client,  # type: ignore[arg-type]
            archive=archive,
            axiom_hashes={},
        )
    )
    assert lean_called is False
    assert entry["status"] == "FALSIFIED_IN_SIM"
    assert entry["pre_screened"] is True


def test_proposer_timeout_falls_back_to_flash_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = _make_workspace(tmp_path)
    seen_models: list[str] = []

    class _TimeoutThenSuccessCompletions:
        async def create(
            self,
            *,
            model: str,
            messages: list[dict[str, str]],
            response_format: dict[str, str] | None = None,
        ) -> Any:
            seen_models.append(model)
            if len(seen_models) == 1:
                raise TimeoutError("pro model timed out")
            payload = {
                "hypothesis": "fallback flash success",
                "lean_code": "import GCTAxioms\ntheorem ok : True := trivial\n",
                "sim_config": {"bounded_memory": True},
            }
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content=json.dumps(payload))
                    )
                ]
            )

    fake_client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=_TimeoutThenSuccessCompletions())
    )
    monkeypatch.setattr(orchestrator, "run_lean_check", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(
        orchestrator,
        "run_jax_falsifier",
        lambda *a, **kw: {
            "passed": True,
            "score": 15.0,
            "ate_meters": 0.4,
            "max_kv_tokens": 35_000,
            "flops_giga": 0.3,
        },
    )

    cfg = OrchestratorConfig(
        workspace=workspace,
        provider="marin",
        base_url="https://example.test/v1",
        api_key="test-key",
        proposer_model="kimi-k3.1-pro-abliterated",
        prover_model="deepseek-v4.1-flash-1017",
        steps=1,
        pro_ratio=1.0,
        use_warm_workers=False,
    )
    archive = MAPElitesArchive(workspace / "archive.db")
    entry = asyncio.run(
        step_iteration(
            step_id=1,
            cfg=cfg,
            client=fake_client,  # type: ignore[arg-type]
            archive=archive,
            axiom_hashes={},
        )
    )
    assert seen_models == ["kimi-k3.1-pro-abliterated", "deepseek-v4.1-flash-1017"]
    assert entry["status"] == "VERIFIED"
    assert entry["proposer_model"] == "deepseek-v4.1-flash-1017"


def test_build_exploration_directive_switches_between_explore_and_exploit() -> None:
    unoccupied = ["codesign:ultra:high:rigid", "codesign:efficient:medium:compliant"]

    early_explore = build_exploration_directive(
        step_id=2,
        occupied_count=2,
        unoccupied=unoccupied,
        track="codesign",
    )
    assert "EXPLORE" in early_explore
    assert "codesign:efficient:medium:compliant" in early_explore
    assert "mass" in early_explore

    periodic_explore = build_exploration_directive(
        step_id=3,
        occupied_count=5,
        unoccupied=unoccupied,
        track="coupled",
    )
    assert "EXPLORE" in periodic_explore
    assert "codesign:ultra:high:rigid" in periodic_explore
    assert "k_window" in periodic_explore and "k_t" in periodic_explore

    exploit = build_exploration_directive(
        step_id=4,
        occupied_count=5,
        unoccupied=unoccupied,
        track="gct",
    )
    assert "EXPLOIT" in exploit
    assert "codesign:ultra:high:rigid" not in exploit

    saturated = build_exploration_directive(
        step_id=3,
        occupied_count=8,
        unoccupied=[],
        track="codesign",
    )
    assert "EXPLOIT" in saturated


def test_step_iteration_feeds_discovered_axioms_and_routes_coupled_track(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = _make_workspace(tmp_path)
    discovered_path = workspace / "Axioms" / "Discovered.lean"
    discovered_path.write_text(
        "import GCTAxioms\nnamespace Discovered\n\nend Discovered\n",
        encoding="utf-8",
    )

    proposals = [
        {
            "hypothesis": "coupled baseline without promoted macros",
            "lean_code": "import Axioms.Coupled\ntheorem ok1 : True := trivial\n",
            "sim_config": {"use_spatial_rope": True, "bounded_memory": True, "k_t": 12.0},
        },
        {
            "hypothesis": "coupled design composing promoted macros",
            "lean_code": (
                "import Axioms.Coupled\nimport Axioms.Discovered\ntheorem ok2 : True := trivial\n"
            ),
            "sim_config": {"use_spatial_rope": True, "bounded_memory": True, "k_t": 14.0},
        },
    ]
    client = _FakeClient(proposals)

    fake_lean_extract = types.ModuleType("lean_extract")
    reconcile_tracks: list[str] = []

    def _fake_reconcile(
        lean_source: str,
        proposed_config: dict[str, Any],
        track: str = "gct",
    ) -> tuple[dict[str, Any], list[str]]:
        reconcile_tracks.append(track)
        return dict(proposed_config), []

    fake_lean_extract.reconcile_sim_config = _fake_reconcile  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lean_extract", fake_lean_extract)

    monkeypatch.setattr(orchestrator, "run_lean_check", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(
        orchestrator,
        "run_jax_falsifier",
        lambda sim_cfg, ws, **kw: {
            "passed": True,
            "score": 48.0,
            "ate_meters": 0.35,
            "max_kv_tokens": 34_000,
            "flops_giga": 0.3,
            "cost_of_transport": 0.15,
            "recovery_rate": 0.97,
            "max_torque_ratio": 0.70,
            "friction_violations": 0,
        },
    )

    cfg = OrchestratorConfig(
        workspace=workspace,
        provider="marin",
        base_url="https://example.test/v1",
        api_key="test-key",
        proposer_model="proposer",
        prover_model="prover",
        steps=1,
        track="coupled",
        use_warm_workers=False,
    )
    archive = MAPElitesArchive(workspace / "archive.db")

    first = asyncio.run(
        step_iteration(
            step_id=1,
            cfg=cfg,
            client=client,  # type: ignore[arg-type]
            archive=archive,
            axiom_hashes={},
        )
    )
    assert client.seen_messages[0][0]["content"] == COUPLED_PROPOSER_SYSTEM_PROMPT
    assert "Axioms/Coupled.lean" in client.seen_messages[0][1]["content"]
    assert "Promoted Macro-Axioms" not in client.seen_messages[0][1]["content"]
    assert "Mode: EXPLORE" in client.seen_messages[0][1]["content"]
    assert first["mode"] == "explore"
    assert first["niche"] == "coupled:tight:ultra:compact"
    assert "theorem ok1" in (workspace / "CoupledCandidate.lean").read_text(encoding="utf-8")

    discovered_path.write_text(
        "import GCTAxioms\nnamespace Discovered.HighCompactTight\ndef k_window : Nat := 32\n"
        "end Discovered.HighCompactTight\n",
        encoding="utf-8",
    )
    # Fill 4 niches so step_id=2 (not divisible by 3) switches to exploit mode.
    for idx, (ate, cot, kv) in enumerate(
        [
            (0.4, 0.5, 34_000),
            (0.8, 0.15, 34_000),
            (0.8, 0.5, 50_000),
        ],
        start=2,
    ):
        archive.upsert(
            step_id=idx,
            hypothesis=f"seed-{idx}",
            lean_code="import Axioms.Coupled",
            sim_config={},
            sim_result={
                "passed": True,
                "score": 20.0 + idx,
                "ate_meters": ate,
                "max_kv_tokens": kv,
                "flops_giga": 0.3,
                "cost_of_transport": cot,
                "recovery_rate": 0.96 if ate < 0.5 else 0.91,
                "max_torque_ratio": 0.75,
                "friction_violations": 0,
            },
            track="coupled",
        )

    second = asyncio.run(
        step_iteration(
            step_id=2,
            cfg=cfg,
            client=client,  # type: ignore[arg-type]
            archive=archive,
            axiom_hashes={},
        )
    )
    second_prompt = client.seen_messages[1][1]["content"]
    assert "Promoted Macro-Axioms (Axioms/Discovered.lean" in second_prompt
    assert "namespace Discovered.HighCompactTight" in second_prompt
    assert "Mode: EXPLOIT" in second_prompt
    assert second["mode"] == "exploit"

    ledger_rows = [
        json.loads(line)
        for line in (workspace / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["mode"] for row in ledger_rows] == ["explore", "exploit"]
    assert reconcile_tracks and all(t == "coupled" for t in reconcile_tracks)
