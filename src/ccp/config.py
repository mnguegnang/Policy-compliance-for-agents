"""Typed configuration (blueprint 1.4, 1.6).

Pydantic V2 is used here deliberately and within scope: this is a config /
data-contract boundary, not a hot path. Secrets come from the environment
(``.env``); everything else comes from ``configs/config.yaml``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ccp.pricing import ModelPrice

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"


class Secrets(BaseSettings):
    """API credentials, loaded from the environment or ``.env``.

    Values are :class:`SecretStr` so they cannot be leaked by an accidental
    ``repr`` of a config object.
    """

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: SecretStr | None = Field(default=None, alias="GROQ_API_KEY")
    cerebras_api_key: SecretStr | None = Field(default=None, alias="CEREBRAS_API_KEY")
    otel_endpoint: str | None = Field(default=None, alias="OTEL_EXPORTER_OTLP_ENDPOINT")

    def available_providers(self) -> set[str]:
        """Providers for which a non-empty key is actually present."""
        out: set[str] = set()
        if self.groq_api_key and self.groq_api_key.get_secret_value().strip():
            out.add("groq")
        if self.cerebras_api_key and self.cerebras_api_key.get_secret_value().strip():
            out.add("cerebras")
        return out


class RetryConfig(BaseModel):
    """Exponential backoff with jitter, applied to 429/5xx (blueprint 4.5)."""

    max_attempts: int = Field(default=5, ge=1)
    initial_backoff_s: float = Field(default=1.0, gt=0)
    max_backoff_s: float = Field(default=60.0, gt=0)
    jitter_s: float = Field(default=1.0, ge=0)


class RouterConfig(BaseModel):
    """Static layer -> provider policy. Never a learned router (blueprint 4.5)."""

    retry: RetryConfig = Field(default_factory=RetryConfig)
    request_timeout_s: float = Field(default=120.0, gt=0)
    chains: dict[str, list[str]]

    @field_validator("chains")
    @classmethod
    def _chains_non_empty(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        for name, models in v.items():
            if not models:
                raise ValueError(f"fallback chain {name!r} is empty")
        return v


class GenerationConfig(BaseModel):
    """Recorded into every result file for reproducibility (blueprint 2.5)."""

    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 42
    # gpt-oss reasoning level. Provider defaults differ, and the model card shows
    # tau-bench retail moving 49.4 -> 67.8 from low to high (DEC-011), so it is pinned.
    reasoning_effort: Literal["low", "medium", "high"] = "medium"

    def tau2_llm_args(self) -> dict[str, Any]:
        """Generation args passed to tau2 for both agent and user simulator."""
        return {
            "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort,
        }


class DryRunConfig(BaseModel):
    """Blueprint STAGE 3: exactly one task, measured before any bulk run.

    ``agent_chain`` / ``user_chain`` name router chains; the dry run uses the
    first deployment of each, because tau2 calls LiteLLM itself.
    """

    domain: str = "telecom"
    task_split_name: str | None = "test"
    num_tasks: int = Field(default=1, ge=1)
    num_trials: int = Field(default=1, ge=1)
    max_steps: int = Field(default=200, ge=1)
    max_retries: int = Field(default=0, ge=0)
    agent_chain: str = "agent"
    user_chain: str = "user_simulator"
    # Extrapolation targets for the cost estimate (blueprint 2.5.3, M0 step 7).
    full_run_tasks: int = Field(default=40, ge=1)
    full_run_trials: int = Field(default=5, ge=1)
    shrink_trigger_tokens_per_trial: int = Field(default=90_000, ge=1)


class BaselineConfig(BaseModel):
    """L0 baseline run on the frozen task set (blueprint M0 steps 6, 8).

    Run in two phases: ``pilot`` (one trial per task) then ``full`` (all k). The
    budget for each phase is derived from measured cost, never typed in by hand.
    """

    task_set: str = "S-24"
    num_trials: int = Field(default=5, ge=1)
    pilot_trials: int = Field(default=1, ge=1)
    save_to: str = "ccp_l0_s24_k5"
    max_concurrency: int = Field(default=1, ge=1)
    max_steps: int = Field(default=200, ge=1)
    agent_chain: str = "agent"
    user_chain: str = "user_simulator"
    # MEAS-001 (n=1). Budget ceilings = remaining trials x per-trial x margin.
    reference_tokens_per_trial: int = Field(default=130_455, ge=1)
    reference_calls_per_trial: int = Field(default=26, ge=1)
    reference_cost_per_trial_usd: float = Field(default=0.0212, ge=0)
    budget_margin: float = Field(default=2.0, ge=1.0)
    # Full phase stops for user review if the pilot mean exceeds ratio x reference.
    pilot_review_ratio: float = Field(default=1.5, ge=1.0)


class BudgetConfig(BaseModel):
    """Enforced runtime ceilings (blueprint 4.6). A breach halts the run."""

    max_llm_calls: int = Field(default=80, ge=1)
    max_tokens_total: int = Field(default=200_000, ge=1)
    max_spend_usd: float = Field(default=1.0, ge=0)


class PathsConfig(BaseModel):
    results_dir: str = "results"
    traces_dir: str = "traces"


class AnalysisConfig(BaseModel):
    """Statistical treatment of results (blueprint v2 5.2)."""

    bootstrap_resamples: int = Field(default=10_000, ge=100)
    ci_level: float = Field(default=0.95, gt=0, lt=1)
    seed: int = 42


class TrackingConfig(BaseModel):
    """MLflow run tracking and tracing (MLflow blueprint 4.1).

    MLflow is an observer: when disabled or unreachable, runs proceed and say so
    in their report. A config without a ``tracking:`` block loads as disabled.
    """

    enabled: bool = False
    tracking_uri: str = "http://127.0.0.1:5000"
    experiments: dict[str, str] = Field(
        default_factory=lambda: {
            "dry_run": "ccp-dry-runs",
            "baseline": "ccp-telecom",
            "calibration": "ccp-airline-calibration",
            "judge": "ccp-judge-validation",
        }
    )
    connect_timeout_s: float = Field(default=2.0, gt=0)
    # Async export drops traces when its queue is full (blueprint R9).
    async_trace_logging: bool = False


class ProviderLimits(BaseModel):
    free_rpm: int
    free_tpm: int
    notes: str = ""


class Config(BaseModel):
    """Root configuration object."""

    project: dict[str, Any] = Field(default_factory=dict)
    router: RouterConfig
    providers: dict[str, ProviderLimits] = Field(default_factory=dict)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    dry_run: DryRunConfig = Field(default_factory=DryRunConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    baseline: BaselineConfig = Field(default_factory=BaselineConfig)
    pricing: dict[str, ModelPrice] = Field(default_factory=dict)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)

    @classmethod
    def load(cls, path: Path | str | None = None) -> "Config":
        """Load and validate ``configs/config.yaml``."""
        cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        with open(cfg_path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        return cls.model_validate(raw)
