"""Live prices: parsing, fallback, and the stop when a price rises. No network."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from ccp import prices
from ccp.config import Config
from ccp.pricing import ModelPrice, PriceBook, PriceQuote

GROQ = "groq/openai/gpt-oss-120b"
DEEPINFRA = "deepinfra/openai/gpt-oss-120b"
CEREBRAS = "cerebras/gpt-oss-120b"


def documents(groq_input: str = "0.00000033") -> dict[str, Any]:
    """The three formats exactly as the hosts returned them on 2026-12-24."""
    return {
        "deepinfra": {
            "data": [
                {"id": "openai/gpt-oss-120b-Turbo", "metadata": {"pricing": {}}},
                {
                    "id": "openai/gpt-oss-120b",
                    "metadata": {
                        "pricing": {
                            "input_tokens": 0.037,
                            "output_tokens": 0.16999999999999998,
                            "cache_read_tokens": 0.0185,
                        }
                    },
                },
            ]
        },
        "cerebras": {
            "data": [
                {
                    "id": "gpt-oss-120b",
                    "pricing": {"prompt": "0.00000035", "completion": "0.00000075"},
                }
            ]
        },
        "openrouter": {
            "data": {
                "endpoints": [
                    {
                        "provider_name": "DeepInfra",
                        "pricing": {"prompt": "0.000000037", "completion": "0.0000001"},
                    },
                    {
                        "provider_name": "Groq",
                        "pricing": {
                            "prompt": groq_input,
                            "completion": "0.00000071",
                            "input_cache_read": "0.00000017",
                        },
                    },
                ]
            }
        },
    }


def fetcher(docs: dict[str, Any], seen: list[str] | None = None) -> Any:
    def fetch(url: str, timeout_s: float) -> Any:
        if seen is not None:
            seen.append(url)
        return docs[next(k for k in docs if k in url)]

    return fetch


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    """Real config with a private price file: Groq 0.33, DeepInfra and Cerebras."""
    c = Config.load()
    path = tmp_path / "prices.json"
    now = datetime.now(timezone.utc)
    book = PriceBook()
    for model, price in {
        GROQ: (0.33, 0.17, 0.71),
        DEEPINFRA: (0.037, 0.0185, 0.17),
        CEREBRAS: (0.35, 0.35, 0.75),
    }.items():
        book.accept(
            model,
            PriceQuote(
                input=price[0],
                cached_input=price[1],
                output=price[2],
                source="t",
                read_at=now,
            ),
        )
    book.save(path)
    c.cost.prices_file = str(path)  # absolute: REPO_ROOT / absolute is absolute
    return c


class TestParsing:
    def test_every_host_format_becomes_usd_per_million(self, cfg: Config) -> None:
        check = prices.resolve(cfg, [GROQ, DEEPINFRA, CEREBRAS], fetcher(documents()))
        assert check.table() == {
            GROQ: ModelPrice(input=0.33, cached_input=0.17, output=0.71),
            DEEPINFRA: ModelPrice(input=0.037, cached_input=0.0185, output=0.17),
            # Cerebras lists no cached price: no discount is assumed.
            CEREBRAS: ModelPrice(input=0.35, cached_input=0.35, output=0.75),
        }
        assert not check.blocked and not check.warnings

    def test_the_model_id_is_put_into_the_openrouter_url(self, cfg: Config) -> None:
        seen: list[str] = []
        prices.resolve(cfg, [GROQ], fetcher(documents(), seen))
        assert seen == [
            "https://openrouter.ai/api/v1/models/openai/gpt-oss-120b/endpoints"
        ]

    @pytest.mark.parametrize("bad", ["0", "-1", "nan", "0.33", None, "free"])
    def test_an_implausible_price_is_refused(self, bad: Any) -> None:
        """0.33 USD per *token* means the unit changed; 0 would disable the ceiling."""
        with pytest.raises(prices.PriceFetchError):
            prices.parse("openrouter", documents(bad)["openrouter"], "m", "groq")

    @pytest.mark.parametrize("document", [None, [], {}, {"data": None}, {"data": {}}])
    @pytest.mark.parametrize("kind", ["deepinfra", "cerebras", "openrouter"])
    def test_a_changed_document_shape_is_an_error_not_a_crash(
        self, kind: str, document: Any
    ) -> None:
        with pytest.raises(prices.PriceFetchError):
            prices.parse(kind, document, "m", "groq")

    def test_plain_http_is_refused(self) -> None:
        with pytest.raises(prices.PriceFetchError, match="HTTPS"):
            REAL_FETCH("http://example.com", 1.0)


REAL_FETCH = prices.fetch_json  # taken before conftest makes it unreachable


class TestAcceptance:
    @pytest.mark.parametrize("new,stops", [(0.363, False), (0.37, True), (0.1, False)])
    def test_only_a_rise_above_ten_percent_stops_the_run(
        self, cfg: Config, new: float, stops: bool
    ) -> None:
        docs = documents(f"{new / 1e6:.12f}")
        check = prices.resolve(cfg, [GROQ], fetcher(docs))
        assert bool(check.blocked) is stops
        assert check.quotes[GROQ].input == pytest.approx(new)  # live price is used

    def test_a_rise_in_output_price_alone_also_counts(self) -> None:
        old = ModelPrice(input=1, cached_input=1, output=1)
        new = ModelPrice(input=0.5, cached_input=0.5, output=1.5)
        assert prices.rise(new, old) == pytest.approx(0.5)

    def test_a_model_never_accepted_stops_the_run(self, cfg: Config) -> None:
        PriceBook().save(Path(cfg.cost.prices_file))
        check = prices.resolve(cfg, [GROQ], fetcher(documents()))
        assert "never accepted" in check.blocked[0]


class TestFallback:
    def test_offline_uses_the_accepted_price_and_says_so(self, cfg: Config) -> None:
        check = prices.resolve(cfg, [GROQ])  # conftest: hosts unreachable
        assert check.quotes[GROQ].input == 0.33 and not check.blocked
        assert "live price not read" in check.warnings[0]
        assert "days old" not in check.warnings[0]

    def test_an_old_fallback_price_is_flagged(self, cfg: Config) -> None:
        book = cfg.price_book()
        book.quotes[GROQ].read_at -= timedelta(days=15)
        book.save(Path(cfg.cost.prices_file))
        assert "15 days old (limit 14)" in prices.resolve(cfg, [GROQ]).warnings[0]

    def test_no_price_anywhere_leaves_the_model_out(self, cfg: Config) -> None:
        check = prices.resolve(cfg, ["groq/unknown"])
        assert check.quotes == {} and "no price at all" in check.warnings[0]


class TestPriceBook:
    def test_replaced_prices_stay_available_for_old_runs(self) -> None:
        def quote(value: float, day: int) -> PriceQuote:
            return PriceQuote(
                input=value,
                cached_input=value,
                output=value,
                source="t",
                read_at=datetime(2026, 12, day, tzinfo=timezone.utc),
            )

        book = PriceBook()
        for value, day in ((1.0, 1), (1.0, 5), (2.0, 10)):
            book.accept("m", quote(value, day))
        assert len(book.history["m"]) == 1  # an unchanged price adds no history
        when = datetime(2026, 12, 7, tzinfo=timezone.utc)
        for day, value in ((20, 2.0), (7, 1.0), (1, 1.0)):
            found = book.as_of("m", when.replace(day=day))
            assert found is not None and found.input == value
        assert book.as_of("other", when) is None

    def test_prices_typed_into_the_config_are_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "c.yaml"
        path.write_text("router: {chains: {a: [m]}}\npricing: {}\n")
        with pytest.raises(ValueError, match="not typed"):
            Config.load(path)

    def test_refresh_accepts_live_prices(
        self, cfg: Config, monkeypatch: pytest.MonkeyPatch, capsys: Any
    ) -> None:
        monkeypatch.setattr(prices.Config, "load", classmethod(lambda c, p=None: cfg))
        monkeypatch.setattr(prices, "configured_models", lambda c: [GROQ])
        monkeypatch.setattr(prices, "fetch_json", fetcher(documents("0.0000005")))
        assert prices.main([]) == 0
        assert cfg.price_book().quotes[GROQ].input == 0.33  # looking changes nothing
        assert prices.main(["--refresh"]) == 0
        saved = json.loads(Path(cfg.cost.prices_file).read_text())
        assert saved["quotes"][GROQ]["input"] == 0.5
        assert saved["history"][GROQ][0]["input"] == 0.33
        assert "CHANGED" in capsys.readouterr().out
