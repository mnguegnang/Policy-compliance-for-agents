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

from ccp.pricing import ModelPrice, PriceBook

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
    deepinfra_api_key: SecretStr | None = Field(default=None, alias="DEEPINFRA_API_KEY")
    otel_endpoint: str | None = Field(default=None, alias="OTEL_EXPORTER_OTLP_ENDPOINT")

    def available_providers(self) -> set[str]:
        """Providers for which a non-empty key is actually present."""
        out: set[str] = set()
        if self.groq_api_key and self.groq_api_key.get_secret_value().strip():
            out.add("groq")
        if self.cerebras_api_key and self.cerebras_api_key.get_secret_value().strip():
            out.add("cerebras")
        if self.deepinfra_api_key and self.deepinfra_api_key.get_secret_value().strip():
            out.add("deepinfra")
        return out


class RetryConfig(BaseModel):
    """Exponential backoff with jitter, applied to 429/5xx (blueprint 4.5)."""

    max_attempts: int = Field(default=8, ge=1)
    #: A call without an answer costs a full timeout, so fewer of those are allowed.
    max_timeouts: int = Field(default=3, ge=1)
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

    def tau2_llm_args(self, model: str = "") -> dict[str, Any]:
        """Generation args passed to tau2 for one side (agent or user simulator).

        Our own retry layer must be the only one. ``num_retries`` 0: tau2 fills in 3
        when it is absent (20 attempts instead of 5). LiteLLM also passes it on as
        ``max_retries``, but drops that for DeepInfra unless allowed here, and the
        OpenAI client then retries twice more (15). DeepInfra: LiteLLM 1.82.6 drops
        ``reasoning_effort`` and ``seed`` silently unless they are allowed by name.
        """
        args: dict[str, Any] = {
            "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort,
            "num_retries": 0,
        }
        if model.startswith("deepinfra/"):
            args["allowed_openai_params"] = [
                "reasoning_effort",
                "seed",
                "max_retries",
            ]
        return args


class DryRunConfig(BaseModel):
    """Blueprint STAGE 3: exactly one task, measured before any bulk run.

    ``agent_chain`` / ``user_chain`` name router chains; the dry run uses the
    first deployment of each, because tau2 calls LiteLLM itself.
    """

    domain: str = "telecom"
    #: Dry runs use tasks we are allowed to read, never ``test`` (blueprint 2.5.3).
    task_set: str | None = "T-DEV"
    task_split_name: str | None = "train"
    num_tasks: int = Field(default=1, ge=1)
    #: Named tasks instead of the first ``num_tasks`` of ``task_set``.
    task_ids: list[str] | None = None
    num_trials: int = Field(default=1, ge=1)
    max_steps: int = Field(default=200, ge=1)
    max_retries: int = Field(default=0, ge=0)
    agent_chain: str = "agent"
    user_chain: str = "user_simulator"
    # Extrapolation targets for the cost estimate (blueprint 2.5.3, M0 step 7).
    full_run_tasks: int = Field(default=40, ge=1)
    full_run_trials: int = Field(default=5, ge=1)
    shrink_trigger_tokens_per_trial: int = Field(default=90_000, ge=1)


class ComponentUsage(BaseModel):
    """Mean LLM usage of one component (agent, user, ...) in one trial."""

    calls: float = Field(ge=0)
    prompt_tokens: float = Field(ge=0)
    completion_tokens: float = Field(ge=0)
    #: The part of ``prompt_tokens`` read from the host's cache; 0 assumes no discount.
    cached_tokens: float = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return int(self.prompt_tokens + self.completion_tokens)


class BaselineConfig(BaseModel):
    """L0 baseline run on the frozen task set (blueprint M0 steps 6, 8).

    Run in two phases: ``pilot`` (one trial per task) then ``full`` (all k). The
    budget for each phase is derived from measured cost, never typed in by hand.
    """

    task_set: str = "T-DEV"
    task_split_name: str = "train"
    num_trials: int = Field(default=3, ge=1)
    pilot_trials: int = Field(default=1, ge=1)
    save_to: str = "ccp_l0_tdev_k3"
    #: Name of this arm in reports, traces and MLflow (W14).
    arm: str = "L0"
    #: ``corrected`` is layer L2 (``ccp.manual``).
    manual: Literal["original", "corrected"] = "original"
    max_concurrency: int = Field(default=1, ge=1)
    max_steps: int = Field(default=200, ge=1)
    agent_chain: str = "agent"
    user_chain: str = "user_simulator"
    # MEAS-001 (n=1). Budget ceilings = remaining trials x per-trial x margin. Cost
    # per trial is never typed in: it is these tokens x the current prices.
    reference_usage: dict[str, ComponentUsage] = Field(
        default_factory=lambda: {
            "agent": ComponentUsage(
                calls=11, prompt_tokens=79_651, completion_tokens=2_306
            ),
            "user": ComponentUsage(
                calls=15, prompt_tokens=47_244, completion_tokens=1_254
            ),
        }
    )
    budget_margin: float = Field(default=2.0, ge=1.0)
    # Full phase stops for user review if the pilot mean exceeds ratio x reference.
    pilot_review_ratio: float = Field(default=1.5, ge=1.0)

    @property
    def layers(self) -> list[str]:
        """Compliance layers of this arm, from its settings: they cannot disagree."""
        return ["L2"] if self.manual == "corrected" else []

    @property
    def reference_tokens_per_trial(self) -> int:
        return sum(u.total_tokens for u in self.reference_usage.values())

    @property
    def reference_calls_per_trial(self) -> int:
        return int(sum(u.calls for u in self.reference_usage.values()))


class BudgetConfig(BaseModel):
    """Enforced runtime ceilings (blueprint 4.6). A breach halts the run."""

    max_llm_calls: int = Field(default=80, ge=1)
    max_tokens_total: int = Field(default=200_000, ge=1)
    max_spend_usd: float = Field(default=1.0, ge=0)
    #: Output tokens set aside per call before it starts. A call whose output is
    #: longer can still pass a token or spend ceiling, by the excess only.
    reserve_output_tokens: int = Field(default=0, ge=0)


class PriceSource(BaseModel):
    """Where a provider's prices are read. All are public: no API key is sent."""

    kind: Literal["deepinfra", "cerebras", "openrouter"]
    url: str = Field(pattern=r"^https://")


class ForecastStep(BaseModel):
    """One planned campaign step, for ``python -m ccp.costs --forecast``."""

    name: str
    trials: int = Field(ge=0)
    #: Agent models; empty means the baseline agent. Trials split evenly.
    agents: list[str] = Field(default_factory=list)


class CostConfig(BaseModel):
    """Automatic prices and the project-wide budget (W4, user-approved 2026-12-24)."""

    prices_file: str = "configs/prices.json"
    project_max_usd: float = Field(default=25.0, ge=0)
    max_price_rise: float = Field(default=0.10, ge=0)
    max_age_days: float = Field(default=14, gt=0)
    timeout_s: float = Field(default=15.0, gt=0)
    sources: dict[str, PriceSource] = Field(default_factory=dict)
    forecast: list[ForecastStep] = Field(default_factory=list)


class CandidatesConfig(BaseModel):
    """Models compared at M0b (blueprint 1.5, 3.2). None is selected yet."""

    #: The first is the default: it is taken whenever it is eligible.
    agents: list[str] = Field(default_factory=list)
    user_simulator: str | None = None
    task_set: str = "M0B-20"
    num_trials: int = Field(default=2, ge=1)
    max_spend_usd: float = Field(default=5.0, ge=0)
    # Eligibility, fixed in blueprint 3.2 before any run. Do not move after results.
    min_valid_trials: int = Field(default=38, ge=1)
    min_violation_rate: float = Field(default=0.15, ge=0, le=1)
    save_prefix: str = "ccp_m0b"
    probe_prompt: str = "What is 17 * 23?"
    probe_max_tokens: int = Field(default=4096, ge=1)


class T0Config(BaseModel):
    """T0: is it the manual, or our simulated customer? (blueprint v3.2 3.2a)."""

    agent: str = ""
    #: The first is kept unless the rule replaces it.
    customers: list[str] = Field(default_factory=list)
    task_set: str = "T-DEV"
    num_trials: int = Field(default=2, ge=1)
    max_spend_usd: float = Field(default=2.5, ge=0)
    max_concurrency: int = Field(default=1, ge=1)
    save_prefix: str = "ccp_t0"
    #: How often one command runs trials again that the host or the customer broke.
    max_resumes: int = Field(default=2, ge=0)
    budget_margin: float = Field(default=4.0, ge=1.0)
    # Decision rule, fixed in the blueprint before any run. Do not move after results.
    customer_effect: float = Field(default=0.10, gt=0, le=1)
    wording_drop: float = Field(default=0.10, gt=0, le=1)
    needless_limit: float = Field(default=0.30, ge=0, le=1)
    readings_per_customer: int = Field(default=10, ge=1)
    # Estimate only: measured usage per trial, and the range of trial durations.
    agent_usage: ComponentUsage | None = None
    customer_usage: dict[str, ComponentUsage] = Field(default_factory=dict)
    seconds_per_trial: tuple[float, float] = (113.0, 143.0)


class L0DevConfig(BaseModel):
    """L0-dev: T0's cell with the original manual, one trial more (blueprint 3.3)."""

    num_trials: int = Field(default=3, ge=1)
    max_spend_usd: float = Field(default=0.60, ge=0)
    # Fixed in the blueprint. Do not move after results.
    max_tokens_per_trial: int = Field(default=218_000, ge=1)
    start_check_max: float = Field(default=0.80, le=1)


class LabelsConfig(BaseModel):
    """Conversations the user labels at M1a (blueprint 3.5.2, step 1)."""

    failed: int = Field(default=20, ge=1)
    solved: int = Field(default=10, ge=0)
    corrected: int = Field(default=10, ge=0)
    #: Copies of the first conversations, to see whether the user's standards moved.
    repeats: int = Field(default=5, ge=0)
    seed: int = 42


class PathsConfig(BaseModel):
    results_dir: str = "results"
    traces_dir: str = "traces"


class AnalysisConfig(BaseModel):
    """Statistical treatment of results (blueprint v2 5.2)."""

    bootstrap_resamples: int = Field(default=10_000, ge=100)
    ci_level: float = Field(default=0.95, gt=0, lt=1)
    seed: int = 42
    # Alarms, blueprint v3.2 2.5.2: extra tasks with the event, against the comparator.
    alarm_breach_tasks: int = Field(default=3, ge=1)
    alarm_missed_tasks: int = Field(default=2, ge=1)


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
    #: Filled from ``cost.prices_file``, then replaced by live prices at run start.
    pricing: dict[str, ModelPrice] = Field(default_factory=dict)
    cost: CostConfig = Field(default_factory=CostConfig)
    candidates: CandidatesConfig = Field(default_factory=CandidatesConfig)
    t0: T0Config = Field(default_factory=T0Config)
    l0_dev: L0DevConfig = Field(default_factory=L0DevConfig)
    labels: LabelsConfig = Field(default_factory=LabelsConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)

    @classmethod
    def load(cls, path: Path | str | None = None) -> "Config":
        """Load and validate ``configs/config.yaml``."""
        cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        with open(cfg_path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        if "pricing" in raw:
            raise ValueError(
                "prices are not typed into config.yaml any more: remove `pricing:` "
                "and run `python -m ccp.prices --refresh`"
            )
        cfg = cls.model_validate(raw)
        cfg.pricing = cfg.price_book().table()
        return cfg

    def tau2_llm_args(self, model: str) -> dict[str, Any]:
        """Everything tau2 sends for one side. Without a timeout, LiteLLM waits 600 s."""
        return {
            **self.generation.tau2_llm_args(model),
            "timeout": self.router.request_timeout_s,
        }

    def price_book(self) -> PriceBook:
        """The accepted reference prices on disk (empty if the file is absent)."""
        return PriceBook.load(REPO_ROOT / self.cost.prices_file)
