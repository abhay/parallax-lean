"""Provider and model configuration (secrets remain in .env)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ModelTier = Literal["pro", "flash"]

MARIN_BASE_URL = "https://fabric.marin.io/v1"
MARIN_API_KEY_ENV = "MARIN_API_KEY"

INFERENCE_BASE_URL = "https://api.inference.net/v1"
INFERENCE_API_KEY_ENV = "INFERENCE_NET_API_KEY"

KIMI_PRO = "kimi-k3.1-pro-abliterated"
DEEPSEEK_FLASH = "deepseek-v4.1-flash-1017"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    tier: ModelTier


@dataclass(frozen=True)
class ProviderSpec:
    base_url: str
    api_key_env: str
    models: tuple[ModelSpec, ...]

    def resolve_roles(
        self,
        *,
        proposer_override: str | None = None,
        prover_override: str | None = None,
    ) -> tuple[str, str]:
        """Split proposer and prover roles across available models on this provider."""
        if not self.models:
            raise ValueError("Provider has no configured models.")

        pro_models = [m.id for m in self.models if m.tier == "pro"]
        flash_models = [m.id for m in self.models if m.tier == "flash"]

        proposer = proposer_override or (pro_models[0] if pro_models else self.models[0].id)
        if prover_override:
            prover = prover_override
        elif flash_models:
            prover = flash_models[0]
        else:
            distinct = [m.id for m in self.models if m.id != proposer]
            prover = distinct[0] if distinct else proposer

        return proposer, prover

    def select_proposer_for_step(
        self,
        step_id: int,
        *,
        pro_ratio: float = 0.2,
        proposer_override: str | None = None,
    ) -> tuple[str, str | None]:
        """Select (primary_model, fallback_flash_model) for tiered Pro/Flash scheduling."""
        pro_models = [m.id for m in self.models if m.tier == "pro"]
        flash_models = [m.id for m in self.models if m.tier == "flash"]
        fallback = flash_models[0] if flash_models else None

        if proposer_override:
            return proposer_override, (fallback if fallback != proposer_override else None)

        if not pro_models or not flash_models:
            primary = pro_models[0] if pro_models else self.models[0].id
            return primary, None

        if pro_ratio <= 0.0:
            return flash_models[0], None
        if pro_ratio >= 1.0:
            return pro_models[0], flash_models[0]

        stride = max(1, round(1.0 / pro_ratio))
        if (max(1, step_id) - 1) % stride == 0:
            return pro_models[0], flash_models[0]
        return flash_models[0], None


DEFAULT_PROVIDER = "marin"

PROVIDERS: dict[str, ProviderSpec] = {
    "marin": ProviderSpec(
        base_url=MARIN_BASE_URL,
        api_key_env=MARIN_API_KEY_ENV,
        models=(
            ModelSpec(id=KIMI_PRO, tier="pro"),
            ModelSpec(id=DEEPSEEK_FLASH, tier="flash"),
        ),
    ),
    "inference": ProviderSpec(
        base_url=INFERENCE_BASE_URL,
        api_key_env=INFERENCE_API_KEY_ENV,
        models=(ModelSpec(id=DEEPSEEK_FLASH, tier="flash"),),
    ),
}
