from __future__ import annotations

from typer.testing import CliRunner

from sentinel.cli import app
from sentinel.config import ProviderConfig, VerifyConfig
from sentinel.verify.check import classify_provider_error, run_provider_check
from sentinel.verify.providers import (
    PromptRequest,
    ProviderClient,
    ProviderError,
    ProviderHttpError,
    ProviderRateLimited,
    ProviderTimeout,
)

runner = CliRunner()


class _FakeCheckClient(ProviderClient):
    def __init__(
        self,
        name: str,
        model: str,
        *,
        error: ProviderError | None = None,
        models: list[str] | None = None,
        list_error: ProviderError | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self.timeout_s = 8.0
        self.rpm = 10
        self._error = error
        self._models = models or []
        self._list_error = list_error
        self.ping_calls = 0
        self.list_calls = 0

    def complete(self, request: PromptRequest) -> str:  # pragma: no cover - not used here
        raise AssertionError("provider-check must not send an image")

    def ping_text(self) -> str:
        self.ping_calls += 1
        if self._error is not None:
            raise self._error
        return "OK"

    def list_models(self) -> list[str]:
        self.list_calls += 1
        if self._list_error is not None:
            raise self._list_error
        return list(self._models)


def _verify() -> VerifyConfig:
    return VerifyConfig(
        providers=(
            ProviderConfig(
                name="groq",
                model_env="SENTINEL_GROQ_MODEL",
                api_key_env="GROQ_API_KEY",
                timeout_s=8.0,
                rpm=20,
            ),
            ProviderConfig(
                name="gemini",
                model_env="SENTINEL_GEMINI_MODEL",
                api_key_env="GEMINI_API_KEY",
                timeout_s=8.0,
                rpm=10,
            ),
            ProviderConfig(
                name="ollama",
                model_env="SENTINEL_OLLAMA_MODEL",
                host_env="OLLAMA_HOST",
                timeout_s=8.0,
                rpm=60,
                keep_alive="30m",
            ),
        )
    )


def _rows_by_name(rows: list) -> dict[str, object]:
    return {row.name: row for row in rows}


def test_provider_check_reports_status_classes_hints_and_never_keys() -> None:
    secret = "gsk_secret-value-must-never-print"
    clients = [
        _FakeCheckClient("groq", "m-ok", models=["m-ok", "m-small"]),
        _FakeCheckClient(
            "gemini",
            "m-denied",
            error=ProviderHttpError("gemini: HTTP 403", status_code=403),
        ),
    ]
    skipped = [
        {
            "name": "ollama",
            "reason": "model env SENTINEL_OLLAMA_MODEL is not set",
        }
    ]

    def builder(
        verify: VerifyConfig, env: object
    ) -> tuple[list[ProviderClient], list[dict[str, str]]]:
        del verify, env
        return clients, skipped

    rows = run_provider_check(
        _verify(),
        {"GROQ_API_KEY": secret},
        list_models=True,
        builder=builder,
    )
    by_name = _rows_by_name(rows)
    assert by_name["groq"].status == "ok"
    assert by_name["groq"].models == ("m-ok", "m-small")
    assert by_name["groq"].hint.startswith("ready")
    assert by_name["gemini"].status == "403"
    assert "SENTINEL_GEMINI_MODEL" in by_name["gemini"].hint
    assert by_name["ollama"].status == "not_configured"
    assert "SENTINEL_OLLAMA_MODEL" in by_name["ollama"].hint
    rendered = repr([row.to_dict() for row in rows])
    assert secret not in rendered
    assert clients[0].ping_calls == 1 and clients[0].list_calls == 1
    assert clients[1].ping_calls == 1 and clients[1].list_calls == 0


def test_provider_check_status_classes() -> None:
    config = _verify().providers[0]
    assert classify_provider_error(ProviderTimeout("t"), "groq", config)[0] == "timeout"
    assert classify_provider_error(ProviderRateLimited("r"), "groq", config)[0] == "429"
    assert (
        classify_provider_error(
            ProviderHttpError("groq: HTTP 401", status_code=401), "groq", config
        )[0]
        == "401"
    )
    status_403, hint_403 = classify_provider_error(
        ProviderHttpError("groq: HTTP 403", status_code=403), "groq", config
    )
    assert status_403 == "403"
    assert "GROQ_API_KEY" in hint_403
    assert classify_provider_error(ProviderError("x"), "groq", config)[0] == "error"


def test_provider_check_list_models_failure_is_reported() -> None:
    client = _FakeCheckClient(
        "groq",
        "m",
        error=None,
        list_error=ProviderError("groq: listing models is not supported"),
    )

    def builder(
        verify: VerifyConfig, env: object
    ) -> tuple[list[ProviderClient], list[dict[str, str]]]:
        del verify, env
        return [client], []

    rows = run_provider_check(_verify(), {}, list_models=True, builder=builder)
    assert len(rows) == 1
    assert rows[0].status == "error"
    assert rows[0].models == ()


def test_provider_check_only_filters_providers() -> None:
    seen: list[str] = []

    def builder(
        verify: VerifyConfig, env: object
    ) -> tuple[list[ProviderClient], list[dict[str, str]]]:
        del env
        seen.extend(provider.name for provider in verify.providers)
        return [], [
            {"name": provider.name, "reason": f"{provider.model_env} is not set"}
            for provider in verify.providers
        ]

    rows = run_provider_check(_verify(), {}, only={"gemini"}, builder=builder)
    assert seen == ["gemini"]
    assert [row.name for row in rows] == ["gemini"]


def test_provider_check_cli_help_runs_without_live_calls() -> None:
    result = runner.invoke(app, ["provider-check", "--help"])
    assert result.exit_code == 0, result.output
    assert "--list-models" in result.output
