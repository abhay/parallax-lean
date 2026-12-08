from pathlib import Path

import pytest

from lean_extract import (
    COUPLED_PARAM_SPECS,
    extract_codesign_params,
    extract_coupled_params,
    extract_gct_params,
    reconcile_sim_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_extract_gct_params_parses_literals_rationals_bools_and_ignores_functions() -> None:
    lean_source = """
    import GCTAxioms

    namespace Candidate

    def k_window : ℕ := 48
    private def compact_bank_cap := 128
    noncomputable def anchor_refresh_ratio : ℝ := (3 : ℝ) / 2
    def spatial_grid_cell_m : Float := 0.75
    protected noncomputable def min_parallax_ratio : Real :=
      (1 : ℝ) / 250
    def causal_window_align : Bool := true
    def bounded_memory := true
    def use_anchor_refresh : Bool := (true : Bool)
    def use_spatial_rope := false
    def min_parallax_ctrl : Bool := Bool.true

    -- Function definitions and non-literal expressions must not be extracted
    def k_window (x : ℕ) : ℕ := x + 1
    def unrelated_const : ℕ := 999
    noncomputable def anchor_refresh_ratio (z : ℝ) : ℝ := z / 2

    end Candidate
    """
    params = extract_gct_params(lean_source)
    assert params == {
        "k_window": 48,
        "compact_bank_cap": 128,
        "anchor_refresh_ratio": pytest.approx(1.5),
        "spatial_grid_cell_m": pytest.approx(0.75),
        "min_parallax_ratio": pytest.approx(0.004),
        "causal_window_align": True,
        "bounded_memory": True,
        "use_anchor_refresh": True,
        "use_spatial_rope": False,
        "min_parallax_ctrl": True,
    }
    assert isinstance(params["k_window"], int) and not isinstance(params["k_window"], bool)
    assert isinstance(params["compact_bank_cap"], int)
    assert isinstance(params["anchor_refresh_ratio"], float)
    assert isinstance(params["causal_window_align"], bool)


def test_extract_codesign_params_parses_track2_definitions_and_negatives() -> None:
    lean_source = """
    import Axioms.CoDesign

    def mass : ℝ := 2.4
    def length : ℝ := (3 : ℝ) / 5
    def inertia : ℝ := 0.085
    def k_t : ℝ := 45.0
    def c_t : ℝ := 1.25
    def q0 : ℝ := -(1 : ℝ) / 4
    def tau_max : ℝ := 35
    def omega_max : ℝ := 12.5
    def mu : ℝ := 0.8
    def kp : ℝ := 120.0
    def kd : ℝ := 6.5
    def energy_shaping_gain : ℝ := 1.5e-1
    """
    params = extract_codesign_params(lean_source)
    assert params == {
        "mass": pytest.approx(2.4),
        "length": pytest.approx(0.6),
        "inertia": pytest.approx(0.085),
        "k_t": pytest.approx(45.0),
        "c_t": pytest.approx(1.25),
        "q0": pytest.approx(-0.25),
        "tau_max": pytest.approx(35.0),
        "omega_max": pytest.approx(12.5),
        "mu": pytest.approx(0.8),
        "kp": pytest.approx(120.0),
        "kd": pytest.approx(6.5),
        "energy_shaping_gain": pytest.approx(0.15),
    }
    assert all(isinstance(v, float) for v in params.values())


def test_extract_ignores_line_and_nested_block_comments() -> None:
    lean_source = """
    -- def k_window : ℕ := 999
    /-
      def bounded_memory : Bool := false
      /- nested comment:
         def anchor_refresh_ratio : ℝ := 99.0
      -/
      def spatial_grid_cell_m : ℝ := 50.0
    -/
    def k_window : ℕ := 32 -- real binding with trailing comment
    def anchor_refresh_ratio : ℝ := (1 : ℝ) / 50 /- inline block -/
    """
    params = extract_gct_params(lean_source)
    assert params == {
        "k_window": 32,
        "anchor_refresh_ratio": pytest.approx(0.02),
    }


def test_reconcile_sim_config_overrides_conflicts_and_honors_float_tolerance() -> None:
    lean_source = """
    def k_window : ℕ := 48
    def anchor_refresh_ratio : ℝ := 1.8
    def min_parallax_ratio : ℝ := (1 : ℝ) / 200
    def bounded_memory : Bool := true
    """
    proposed = {
        "k_window": 64,  # conflict
        "anchor_refresh_ratio": 1.8000004,  # within 1e-6 -> no mismatch
        "min_parallax_ratio": 0.01,  # conflict (> 1e-6)
        "bounded_memory": False,  # conflict
        "use_spatial_rope": True,  # not in Lean -> preserved
    }
    original_copy = dict(proposed)

    effective, mismatches = reconcile_sim_config(lean_source, proposed, track="gct")

    assert proposed == original_copy
    assert effective["k_window"] == 48
    assert effective["anchor_refresh_ratio"] == pytest.approx(1.8)
    assert effective["min_parallax_ratio"] == pytest.approx(0.005)
    assert effective["bounded_memory"] is True
    assert effective["use_spatial_rope"] is True

    assert len(mismatches) == 3
    joined = "\n".join(mismatches)
    assert "k_window" in joined
    assert "min_parallax_ratio" in joined
    assert "bounded_memory" in joined
    assert "anchor_refresh_ratio" not in joined


def test_reconcile_sim_config_supports_codesign_and_rejects_unknown_track() -> None:
    lean_source = """
    def mass : ℝ := 3.0
    def kp : ℝ := 90.0
    """
    effective, mismatches = reconcile_sim_config(
        lean_source,
        {"mass": 5.0, "kd": 4.0},
        track="codesign",
    )
    assert effective == {"mass": 3.0, "kp": 90.0, "kd": 4.0}
    assert len(mismatches) == 1
    assert "mass" in mismatches[0]

    with pytest.raises(ValueError, match="Unsupported track"):
        reconcile_sim_config(lean_source, {}, track="unknown")


def test_extract_and_reconcile_coupled_candidate_params() -> None:
    lean_source = """
    import Axioms.Coupled
    namespace CoupledCandidate
    def k_window : ℕ := 48
    def compact_bank_cap : ℕ := 128
    def anchor_refresh_ratio : ℝ := 1.8
    def spatial_grid_cell_m : ℝ := 0.8
    def min_parallax_ratio : ℝ := 0.005
    def causal_window_align : Bool := true
    def bounded_memory : Bool := true
    def use_anchor_refresh : Bool := true
    def use_spatial_rope : Bool := true
    def min_parallax_ctrl : Bool := true
    def mass : ℝ := 2.0
    def length : ℝ := 0.5
    def inertia : ℝ := 0.15
    def k_t : ℝ := 7.5
    def c_t : ℝ := 1.0
    def q0 : ℝ := 0.0
    def tau_max : ℝ := 12.0
    def omega_max : ℝ := 12.0
    def mu : ℝ := 0.7
    def kp : ℝ := 9.5
    def kd : ℝ := 1.0
    def energy_shaping_gain : ℝ := 0.3
    end CoupledCandidate
    """
    extracted = extract_coupled_params(lean_source)

    assert set(extracted.keys()) == set(COUPLED_PARAM_SPECS.keys())
    assert extracted["k_window"] == 48
    assert extracted["compact_bank_cap"] == 128
    assert extracted["anchor_refresh_ratio"] == pytest.approx(1.8)
    assert extracted["use_anchor_refresh"] is True
    assert extracted["k_t"] == pytest.approx(7.5)
    assert extracted["kp"] == pytest.approx(9.5)

    proposed = {
        "k_window": 64,
        "use_anchor_refresh": False,
        "k_t": 0.0,
        "kp": 20.0,
        "seed": 7,
    }
    effective, mismatches = reconcile_sim_config(lean_source, proposed, track="coupled")

    assert effective["k_window"] == 48
    assert effective["use_anchor_refresh"] is True
    assert effective["k_t"] == pytest.approx(7.5)
    assert effective["kp"] == pytest.approx(9.5)
    assert effective["seed"] == 7
    assert len(mismatches) == 4
    joined = "\n".join(mismatches)
    for key in ("k_window", "use_anchor_refresh", "k_t", "kp"):
        assert key in joined
