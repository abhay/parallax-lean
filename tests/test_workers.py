from pathlib import Path

from jax_worker import JaxWorkerPool
from lean_worker import inject_max_heartbeats


def test_inject_max_heartbeats_inserts_after_module_and_imports_idempotently() -> None:
    src = "module\n\npublic import GCTAxioms\n-- note\nimport Axioms.CoDesign\n\ndef x := 1\n"
    injected = inject_max_heartbeats(src, 200_000)
    lines = injected.splitlines()
    assert lines.index("set_option maxHeartbeats 200000") == lines.index("def x := 1") - 1
    assert inject_max_heartbeats(injected, 200_000) == injected


def test_jax_worker_pool_evaluates_gct_and_codesign_tracks() -> None:
    workspace = Path(__file__).resolve().parent.parent
    gct_cfg = {
        "use_spatial_rope": True,
        "use_anchor_refresh": True,
        "min_parallax_ctrl": True,
        "causal_window_align": True,
        "bounded_memory": True,
    }
    codesign_cfg = {
        "mass": 2.0,
        "length": 0.5,
        "inertia": 0.15,
        "k_t": 7.5,
        "c_t": 1.0,
        "q0": 0.0,
        "tau_max": 12.0,
        "omega_max": 12.0,
        "mu": 0.7,
        "kp": 10.5,
        "kd": 1.0,
        "energy_shaping_gain": 0.3,
    }
    with JaxWorkerPool(workspace, max_workers=1) as pool:
        gct_res = pool.evaluate(gct_cfg, track="gct", red_team=True)
        codesign_res = pool.evaluate(codesign_cfg, track="codesign", adversarial=True)

    assert gct_res["passed"] is True
    assert gct_res["counterexamples_found"] == 0
    assert codesign_res["passed"] is True
    assert codesign_res["friction_violations"] == 0
