"""Read API prices from the hosts (no key needed) and compare with the accepted ones.

Every run calls :func:`resolve` before its first paid call. Live prices are used for
that run and saved in its report. A price more than ``cost.max_price_rise`` above the
accepted one stops the run, so a host cannot quietly make a campaign dearer.

    python -m ccp.prices             # show live prices next to the accepted ones
    python -m ccp.prices --refresh   # accept the live prices

Sources: DeepInfra and Cerebras publish their own. Groq's API needs a key, so its
price comes from OpenRouter's public list, which names the host of every price.
LiteLLM's price map is not used: on 2026-12-24 it listed Qwen3.8-27B on DeepInfra
at 0.40 / 3.00 USD per 1M tokens where DeepInfra itself said 0.15 / 1.875.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

from ccp.config import REPO_ROOT, Config, PriceSource
from ccp.pricing import PER_MILLION, ModelPrice, PriceQuote

MAX_BYTES = 20_000_000
#: USD per 1M tokens. Anything outside is a changed unit or format, not a price.
PLAUSIBLE = (0.0001, 1_000.0)

Fetch = Callable[[str, float], Any]


class PriceFetchError(RuntimeError):
    """The live price could not be read or did not make sense."""


def fetch_json(url: str, timeout_s: float) -> Any:
    """GET a public JSON document over HTTPS. Sends no credentials."""
    if not url.startswith("https://"):
        raise PriceFetchError(f"refusing a non-HTTPS price source: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "ccp-prices"})
    try:
        with urllib.request.urlopen(  # nosec B310 - scheme checked above
            request, timeout=timeout_s
        ) as response:
            return json.loads(response.read(MAX_BYTES))
    except (OSError, ValueError) as exc:
        raise PriceFetchError(f"{url}: {type(exc).__name__}: {exc}") from exc


def _number(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise PriceFetchError(f"{name} is not a number: {value!r}") from None
    if not math.isfinite(number) or not PLAUSIBLE[0] <= number <= PLAUSIBLE[1]:
        raise PriceFetchError(f"{name} is implausible: {number} USD per 1M tokens")
    return number


def _price(inp: Any, out: Any, cached: Any, scale: float) -> ModelPrice:
    def per_million(value: Any) -> Any:
        try:
            return float(value) * scale
        except (TypeError, ValueError):
            return value

    price_in = _number(per_million(inp), "input price")
    # No published cached price means no discount: bill cached tokens in full.
    price_cached = price_in if cached is None else _number(per_million(cached), "cache")
    return ModelPrice(
        input=round(price_in, 6),
        cached_input=round(price_cached, 6),
        output=round(_number(per_million(out), "output price"), 6),
    )


def _entry(document: Any, model_id: str) -> Mapping[str, Any]:
    rows = document.get("data") if isinstance(document, Mapping) else None
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, Mapping) and row.get("id") == model_id:
            return row
    raise PriceFetchError(f"{model_id} is not in the host's list")


def parse(kind: str, document: Any, model_id: str, provider: str) -> ModelPrice:
    """One model's price from one source's document."""
    if kind == "deepinfra":  # USD per 1M tokens
        p = (_entry(document, model_id).get("metadata") or {}).get("pricing") or {}
        return _price(
            p.get("input_tokens"), p.get("output_tokens"), p.get("cache_read_tokens"), 1
        )
    if kind == "cerebras":  # USD per token, as strings
        p = _entry(document, model_id).get("pricing") or {}
        return _price(
            p.get("prompt"),
            p.get("completion"),
            p.get("input_cache_read"),
            PER_MILLION,
        )
    data = document.get("data") if isinstance(document, Mapping) else None
    rows = data.get("endpoints") if isinstance(data, Mapping) else None
    found = [
        _price(
            (row.get("pricing") or {}).get("prompt"),
            (row.get("pricing") or {}).get("completion"),
            (row.get("pricing") or {}).get("input_cache_read"),
            PER_MILLION,
        )
        for row in (rows if isinstance(rows, list) else [])
        if str(row.get("provider_name", "")).lower() == provider
    ]
    if not found:
        raise PriceFetchError(f"no {provider} price listed for {model_id}")
    return max(found, key=lambda price: (price.input, price.output))


def live_quote(
    model: str, sources: Mapping[str, PriceSource], timeout_s: float, fetch: Fetch
) -> PriceQuote:
    """Today's price of one LiteLLM model string (``provider/model-id``)."""
    provider, _, model_id = model.partition("/")
    source = sources.get(provider)
    if source is None:
        raise PriceFetchError(f"no price source configured for {provider}")
    url = source.url.replace("{model}", model_id)
    price = parse(source.kind, fetch(url, timeout_s), model_id, provider)
    return PriceQuote(
        **price.model_dump(), source=url, read_at=datetime.now(timezone.utc)
    )


def rise(new: ModelPrice, old: ModelPrice) -> float:
    """Largest relative increase of any of the three prices (0.10 = 10% dearer)."""
    changes = [
        getattr(new, name) / getattr(old, name) - 1
        for name in ("input", "cached_input", "output")
        if getattr(old, name) > 0
    ]
    return max(changes, default=0.0)


@dataclass
class PriceCheck:
    """Prices for one run, plus everything the user should know about them."""

    quotes: dict[str, PriceQuote] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    #: Reasons the run must not start until the user accepts the new prices.
    blocked: list[str] = field(default_factory=list)

    def table(self) -> dict[str, ModelPrice]:
        return {model: quote.price() for model, quote in self.quotes.items()}

    def as_dict(self) -> dict[str, Any]:
        return {
            "quotes": {m: q.model_dump(mode="json") for m, q in self.quotes.items()},
            "warnings": self.warnings,
            "blocked": self.blocked,
        }


def resolve(
    cfg: Config, models: Sequence[str], fetch: Fetch | None = None
) -> PriceCheck:
    """Live prices for ``models``; the accepted price where a host cannot be read."""
    cached: dict[str, Any] = {}
    read = fetch or fetch_json

    def once(url: str, timeout_s: float) -> Any:
        if url not in cached:
            cached[url] = read(url, timeout_s)
        return cached[url]

    book = cfg.price_book()
    check = PriceCheck()
    for model in dict.fromkeys(models):
        accepted = book.quotes.get(model)
        try:
            live = live_quote(model, cfg.cost.sources, cfg.cost.timeout_s, once)
        except PriceFetchError as exc:
            if accepted is None:
                check.warnings.append(f"{model}: no price at all ({exc})")
                continue
            age = accepted.age_days()
            check.quotes[model] = accepted
            check.warnings.append(
                f"{model}: live price not read ({exc}); using the accepted price "
                f"from {accepted.read_at:%Y-%m-%d}"
                + (
                    f", which is {age:.0f} days old (limit {cfg.cost.max_age_days:g})"
                    if age > cfg.cost.max_age_days
                    else ""
                )
            )
            continue
        check.quotes[model] = live
        if accepted is None:
            check.blocked.append(f"{model}: this price was never accepted")
        elif rise(live, accepted) > cfg.cost.max_price_rise + 1e-9:
            check.blocked.append(
                f"{model}: up {rise(live, accepted):.0%} since "
                f"{accepted.read_at:%Y-%m-%d} "
                f"({accepted.input:g}/{accepted.output:g} -> "
                f"{live.input:g}/{live.output:g} USD per 1M tokens)"
            )
    return check


def configured_models(cfg: Config) -> list[str]:
    """Every model the project may pay for: all chains and the M0b candidates."""
    models = [m for chain in cfg.router.chains.values() for m in chain]
    models += cfg.candidates.agents
    if cfg.candidates.user_simulator:
        models.append(cfg.candidates.user_simulator)
    return list(dict.fromkeys(models))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show or accept live API prices.")
    parser.add_argument(
        "--refresh", action="store_true", help="accept the live prices as reference"
    )
    args = parser.parse_args(argv)

    cfg = Config.load()
    book = cfg.price_book()
    check = resolve(cfg, configured_models(cfg))
    print(f"{'model':<46}{'input':>8}{'cached':>8}{'output':>8}   accepted in/out")
    for model, quote in check.quotes.items():
        old = book.quotes.get(model)
        print(
            f"{model:<46}{quote.input:>8g}{quote.cached_input:>8g}{quote.output:>8g}   "
            + (f"{old.input:g} / {old.output:g}" if old else "none")
        )
    print("USD per 1M tokens.")
    for line in check.warnings:
        print(f"WARNING {line}", file=sys.stderr)
    for line in check.blocked:
        print(f"CHANGED {line}")
    if args.refresh:
        for model, quote in check.quotes.items():
            book.accept(model, quote)
        path = REPO_ROOT / cfg.cost.prices_file
        book.save(path)
        print(f"Accepted {len(check.quotes)} price(s): {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
