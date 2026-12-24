import json
from pathlib import Path

import httpx2 as httpx
import pytest

from src.app import api
from src.app.settings import AppSettingsSchema


def test_llm_limits_reach_the_service_config(tmp_path: Path) -> None:
    settings = AppSettingsSchema.model_validate(
        {"model": {"max_completion_tokens": 9000, "reasoning_effort": "high"}}
    )
    agent = settings.to_service_config(
        home=tmp_path, llm_api_key="", weblate_token=""
    ).agent
    assert agent.max_completion_tokens == 9000
    assert agent.reasoning_effort == "high"


async def test_llm_check_sends_the_options_of_a_real_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bodies = []

    def reject(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(400)

    monkeypatch.setattr(
        api,
        "build_llm_http_client",
        lambda _: httpx.AsyncClient(transport=httpx.MockTransport(reject)),
    )
    settings = AppSettingsSchema.model_validate({"model": {"translation_model": "m"}})
    check = await api.check_llm(settings, "sk-secret")
    assert (check.code, check.detail) == ("llm_rejected", "400")
    assert bodies[0]["max_completion_tokens"] == 16384
    assert bodies[0]["reasoning_effort"] == "minimal"
