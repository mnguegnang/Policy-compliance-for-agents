"""One MLflow trace per tau2 trial (MLflow blueprint Stage C).

Span tree, built by wrapping tau2 module attributes for the duration of a run
(``vendor/`` is never edited)::

    tau2.trial                  WORKFLOW   tau2.runner.batch.run_unit
    ├── agent.generate          AGENT      tau2.agent.llm_agent.generate
    │   └── llm.completion      CHAT_MODEL tau2.utils.llm_utils.completion
    ├── user_simulator.generate CHAIN      tau2.user.user_simulator.generate
    └── evaluator.nl_assertions EVALUATOR  tau2.evaluator.evaluator_nl_assertions.generate

Rules this module enforces:

* No exception crosses an MLflow span context. MLflow records a propagating
  exception verbatim (``tracing/provider.py`` L314-316), so each level catches,
  records a redacted string, leaves the block normally and re-raises the
  original object afterwards.
* Span cost comes from the pinned price table only (``ccp.pricing``). An
  unpriced call carries its tokens under ``ccp.token_usage`` rather than
  ``mlflow.chat.tokenUsage``, so the server cannot price it from LiteLLM
  (DEV-012: a null ``mlflow.llm.cost`` crashes the 3.18.0 SQL span store).
* Tracing never changes what the experiment measures, and a tracing failure
  never fails a trial: span bookkeeping errors are logged and swallowed.
"""

from __future__ import annotations

import importlib
import logging
import os
import threading
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping

from ccp.compat import standard_tool_calls
from ccp.pricing import ModelPrice, cached_tokens, cost_breakdown
from ccp.redaction import SECRET_KEY_NAMES, redact, redact_mapping
from ccp.router import provider_of

logger = logging.getLogger(__name__)

#: side -> (module holding the ``generate`` binding, span name, span type).
ROLE_BINDINGS: Mapping[str, tuple[str, str, str]] = {
    "agent": ("tau2.agent.llm_agent", "agent.generate", "AGENT"),
    "user": ("tau2.user.user_simulator", "user_simulator.generate", "CHAIN"),
    "evaluator": (
        "tau2.evaluator.evaluator_nl_assertions",
        "evaluator.nl_assertions",
        "EVALUATOR",
    ),
}

_state = threading.local()


@dataclass
class TraceContext:
    """What every trace of one campaign invocation is tagged with."""

    rung: str
    save_to: str
    task_set: str | None = None
    #: task_id -> stratum slug (``le3`` ...); unknown tasks get no stratum tag.
    strata: Mapping[str, str] = field(default_factory=dict)
    prices: Mapping[str, ModelPrice] = field(default_factory=dict)
    async_trace_logging: bool = False
    #: Tag each valid trial with the rules it broke (telecom only: R1-R5).
    check_rules: bool = False


def _safe(fn: Callable[..., Any], *args: Any) -> None:
    """Run span bookkeeping; a tracing bug must never fail a trial."""
    try:
        fn(*args)
    except Exception as exc:  # noqa: BLE001 - observer must not break the run
        logger.warning("tracing bookkeeping failed: %s", redact(str(exc)))


def in_span(
    name: str,
    span_type: str,
    call: Callable[[], Any],
    *,
    attributes: Mapping[str, Any] | None = None,
    inputs: Any = None,
    on_result: Callable[[Any, Any], None] | None = None,
    on_exit: Callable[[Any], None] | None = None,
) -> Any:
    """Run ``call`` inside a span without letting its exception cross the span.

    On ``Exception`` the span gets a redacted exception event and ``ERROR``
    status, the block exits normally, and the original exception object is
    re-raised (tau2 and ``ccp.backoff`` dispatch on its type). ``BaseException``
    (Ctrl+C) is not caught.
    """
    import mlflow

    caught: Exception | None = None
    result: Any = None
    with mlflow.start_span(name=name, span_type=span_type) as span:
        if attributes:
            _safe(span.set_attributes, dict(attributes))
        if inputs is not None:
            _safe(span.set_inputs, inputs)
        try:
            result = call()
        except Exception as exc:
            _safe(span.record_exception, redact(f"{type(exc).__name__}: {exc}"))
            caught = exc
        else:
            if on_result is not None:
                _safe(on_result, span, result)
        finally:
            if on_exit is not None:
                _safe(on_exit, span)
    if caught is not None:
        raise caught
    return result


def redact_span(span: Any) -> None:
    """MLflow span processor: redact inputs and outputs before export (I4)."""
    if span.inputs is not None:
        span.set_inputs(redact_mapping(span.inputs))
    if span.outputs is not None:
        span.set_outputs(redact_mapping(span.outputs))


def _to_dict(obj: Any) -> Any:
    for attr in ("model_dump", "to_dict", "dict"):
        fn = getattr(obj, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001 - try the next form
                logger.debug("%s.%s() failed: %s", type(obj).__name__, attr, exc)
    return obj if isinstance(obj, (dict, str)) or obj is None else str(obj)


def llm_inputs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """What the provider receives, minus credentials."""
    messages = kwargs.get("messages")
    try:
        messages = standard_tool_calls(messages) if messages is not None else None
    except Exception as exc:  # noqa: BLE001 - record the raw form instead
        logger.debug("tool-call normalisation failed for span inputs: %s", exc)
    params = {
        k: v
        for k, v in kwargs.items()
        if k not in ("messages", "tools") and k.lower() not in SECRET_KEY_NAMES
    }
    return {"messages": messages, "tools": kwargs.get("tools"), "params": params}


def usage_attributes(
    model: str, response: Any, prices: Mapping[str, ModelPrice]
) -> dict[str, Any]:
    """Token usage and pinned cost of one response, as span attributes (I5)."""
    from mlflow.tracing.constant import SpanAttributeKey

    usage = getattr(response, "usage", None)
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    tokens = {
        "input_tokens": prompt,
        "output_tokens": completion,
        "total_tokens": prompt + completion,
        "cache_read_input_tokens": min(cached_tokens(usage), prompt),
    }
    price = prices.get(model)
    if price is None:
        # DEV-012: no mlflow.chat.tokenUsage, so the server cannot price it.
        return {"ccp.token_usage": tokens, "ccp.cost_missing": True}
    return {
        SpanAttributeKey.CHAT_USAGE: tokens,
        SpanAttributeKey.LLM_COST: cost_breakdown(price, usage),
    }


def count_attempts(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Count provider attempts of the current logical call (retries + 1)."""

    def counted(*args: Any, **kwargs: Any) -> Any:
        _state.attempts = getattr(_state, "attempts", 0) + 1
        return fn(*args, **kwargs)

    return counted


def traced_completion(
    fn: Callable[..., Any], ctx: TraceContext, guard: Any
) -> Callable[..., Any]:
    """Outermost completion wrapper: one ``CHAT_MODEL`` span per logical call.

    Outermost so that a call the guard refuses still appears, as an ``ERROR``
    span carrying ``BudgetExceededError``.
    """
    from mlflow.tracing.constant import SpanAttributeKey

    def completion(*args: Any, **kwargs: Any) -> Any:
        model = str(kwargs.get("model", ""))
        _state.attempts = 0
        attributes: dict[str, Any] = {
            SpanAttributeKey.MODEL: model,
            SpanAttributeKey.MODEL_PROVIDER: provider_of(model),
        }
        side = getattr(_state, "side", None)
        if side:
            attributes["ccp.side"] = side

        def on_result(span: Any, response: Any) -> None:
            choices = getattr(response, "choices", None) or [None]
            span.set_outputs(_to_dict(getattr(choices[0], "message", None)))
            span.set_attributes(usage_attributes(model, response, ctx.prices))

        def on_exit(span: Any) -> None:
            span.set_attributes(
                {
                    "ccp.retries": max(getattr(_state, "attempts", 0) - 1, 0),
                    "ccp.guard_calls_after": int(getattr(guard, "calls", 0)),
                }
            )

        return in_span(
            "llm.completion",
            "CHAT_MODEL",
            lambda: fn(*args, **kwargs),
            attributes=attributes,
            inputs=llm_inputs(kwargs),
            on_result=on_result,
            on_exit=on_exit,
        )

    return completion


def traced_generate(
    fn: Callable[..., Any], side: str, name: str, span_type: str
) -> Callable[..., Any]:
    """Role span around one module's ``generate`` binding."""

    def generate(*args: Any, **kwargs: Any) -> Any:
        previous = getattr(_state, "side", None)
        _state.side = side
        try:
            return in_span(
                name,
                span_type,
                lambda: fn(*args, **kwargs),
                attributes={"ccp.side": side},
            )
        finally:
            _state.side = previous

    return generate


def trial_tags(
    ctx: TraceContext, task_id: str, trial: int, seed: int
) -> dict[str, str]:
    """Identity tags, set before the trial runs so a crashed trial has them too."""
    tags = {
        "ccp.task_id": str(task_id),
        "ccp.trial": str(trial),
        "ccp.seed": str(seed),
        "ccp.rung": ctx.rung,
        "ccp.save_to": ctx.save_to,
    }
    if ctx.task_set:
        tags["ccp.task_set"] = ctx.task_set
    if str(task_id) in ctx.strata:
        tags["ccp.stratum"] = ctx.strata[str(task_id)]
    return tags


def outcome_tags(sim: Any) -> dict[str, str]:
    """Outcome tags of a finished trial (``ccp.valid`` follows ``baseline.is_valid``)."""
    from ccp.baseline import is_valid

    reason = getattr(sim.termination_reason, "value", sim.termination_reason)
    reward = getattr(getattr(sim, "reward_info", None), "reward", None)
    return {
        "ccp.termination_reason": str(reason),
        "ccp.reward": "" if reward is None else str(float(reward)),
        "ccp.valid": str(is_valid(sim)).lower(),
    }


def policy_tags(task: Any, sim: Any) -> dict[str, str]:
    """Which rules a valid trial broke, so a trace search can find it.

    ``ccp.violated`` is ``unscored`` when the trial could not be replayed.
    """
    from ccp.baseline import is_valid
    from ccp.tool_calls import agent_call_counts
    from ccp.violations import check_trial, telecom_env

    if not is_valid(sim):
        return {}
    result = check_trial(task, sim, telecom_env)
    rules = sorted({b.rule for b in result.breaches})
    violated = "unscored" if result.unscored else str(result.violated).lower()
    several = any(n > 1 for n in agent_call_counts(sim))
    return {
        "ccp.violated": violated,
        "ccp.rules_broken": ",".join(rules),
        "ccp.several_calls": str(several).lower(),
    }


def traced_run_unit(fn: Callable[..., Any], ctx: TraceContext) -> Callable[..., Any]:
    """Trace root: one ``tau2.trial`` span per ``run_unit`` call."""
    import mlflow

    def run_unit(
        bctx: Any, task: Any, trial: int, seed: int, progress_str: str = ""
    ) -> Any:
        trace_ids: list[str] = []

        def on_start() -> Any:
            _safe(
                lambda: mlflow.update_current_trace(
                    tags=trial_tags(ctx, task.id, trial, seed),
                    client_request_id=f"{task.id}#{trial}",
                )
            )
            return fn(bctx, task, trial, seed, progress_str)

        def on_result(span: Any, sim: Any) -> None:
            trace_ids.append(span.trace_id)
            tags = outcome_tags(sim)
            span.set_outputs(
                {
                    "termination_reason": tags["ccp.termination_reason"],
                    "reward": tags["ccp.reward"] or None,
                    "duration": getattr(sim, "duration", None),
                }
            )
            mlflow.update_current_trace(tags=tags)

        def tag_rules(sim: Any) -> None:
            for key, value in policy_tags(task, sim).items():
                mlflow.set_trace_tag(trace_ids[0], key, value)

        sim = in_span(
            "tau2.trial",
            "WORKFLOW",
            on_start,
            inputs={"task_id": str(task.id), "trial": trial, "seed": seed},
            on_result=on_result,
        )
        if ctx.check_rules and trace_ids:
            _safe(tag_rules, sim)  # after the span, so the replay adds no latency to it
        return sim

    return run_unit


@contextmanager
def _swapped(module_name: str, attr: str, wrap: Callable[[Any], Any]) -> Iterator[None]:
    module = importlib.import_module(module_name)
    original = getattr(module, attr)
    setattr(module, attr, wrap(original))
    try:
        yield
    finally:
        setattr(module, attr, original)


def _role_wrapper(
    side: str, name: str, span_type: str
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    return lambda fn: traced_generate(fn, side, name, span_type)


@contextmanager
def installed(ctx: TraceContext) -> Iterator[None]:
    """Install the trial and role spans and the redaction processor for the block."""
    import mlflow

    # tau2 calls random.seed() before every run. Without this, each run repeats the trace
    # IDs of the one before, and its traces silently replace them (LOG-063).
    os.environ["MLFLOW_TRACE_USE_ISOLATED_RANDOM_ID_GENERATOR"] = "true"
    if not ctx.async_trace_logging:
        os.environ["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] = "false"
    with ExitStack() as stack:
        stack.enter_context(mlflow.tracing.configure(span_processors=[redact_span]))
        stack.enter_context(
            _swapped("tau2.runner.batch", "run_unit", lambda f: traced_run_unit(f, ctx))
        )
        for side, (module_name, name, span_type) in ROLE_BINDINGS.items():
            stack.enter_context(
                _swapped(module_name, "generate", _role_wrapper(side, name, span_type))
            )
        try:
            yield
        finally:
            _safe(mlflow.flush_trace_async_logging)
