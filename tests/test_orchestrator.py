from pathlib import Path

from orchestrator import extract_json_object, extract_lean_code, load_dotenv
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
