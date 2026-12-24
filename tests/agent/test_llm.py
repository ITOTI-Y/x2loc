import json
from typing import Any

import httpx2 as httpx
import pytest
from pydantic import SecretStr

from src.agent.config import ConfigSchema
from src.agent.llm import (
    ScoringAgent,
    TranslationAgent,
    build_scorer_llm,
    build_translator_llm,
)
from src.agent.transport import LLMClient, LLMStatusError, build_llm_http_client
from src.jobs.pipeline import error_code

ANSWER = '{"results": [{"id": 1, "result": "译文"}]}'


def completion(*arguments: str) -> dict[str, Any]:
    calls = [
        {
            "id": f"call-{i}",
            "type": "function",
            "function": {"name": "TranslationBatchOutputSchema", "arguments": text},
        }
        for i, text in enumerate(arguments)
    ]
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": None, "tool_calls": calls},
                "finish_reason": "tool_calls",
            }
        ],
    }


class Endpoint:
    """Replays `replies` and records the body of every request."""

    def __init__(self, *replies: httpx.Response | Exception) -> None:
        self._replies = iter(replies)
        self.bodies: list[dict[str, Any]] = []
        self.http = httpx.AsyncClient(transport=httpx.MockTransport(self._handle))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        reply = next(self._replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def translator(
        self, config: ConfigSchema, *, model: str = "test-model"
    ) -> TranslationAgent:
        return build_translator_llm(config, self._client(config), model=model)

    def scorer(self, config: ConfigSchema) -> ScoringAgent:
        return build_scorer_llm(config, self._client(config))

    def _client(self, config: ConfigSchema) -> LLMClient:
        return LLMClient(self.http, base_url=config.base_url, api_key=config.api_key)


async def test_transient_status_is_retried_at_request_level(
    agent_config: ConfigSchema,
) -> None:
    retry = {"retry-after": "0.01"}
    endpoint = Endpoint(
        httpx.Response(520, headers=retry, json={}),
        httpx.Response(429, headers=retry, json={}),
        httpx.Response(200, json=completion(ANSWER)),
    )
    answer = await endpoint.translator(agent_config)("hello")
    assert [(item.id, item.result) for item in answer.results] == [(1, "译文")]
    assert len(endpoint.bodies) == 3


async def test_network_error_is_retried(agent_config: ConfigSchema) -> None:
    endpoint = Endpoint(
        httpx.ReadTimeout("slow"), httpx.Response(200, json=completion(ANSWER))
    )
    answer = await endpoint.translator(agent_config)("hello")
    assert answer.results[0].result == "译文"


async def test_retries_end_with_the_last_status(agent_config: ConfigSchema) -> None:
    endpoint = Endpoint(
        *[httpx.Response(503, headers={"retry-after": "0.01"}) for _ in range(5)]
    )
    with pytest.raises(LLMStatusError) as caught:
        await endpoint.translator(agent_config)("hello")
    assert caught.value.status_code == 503
    assert len(endpoint.bodies) == 5


async def test_rejected_request_fails_at_once_without_leaking_the_key(
    agent_config: ConfigSchema,
) -> None:
    key = "sk-secret"
    config = agent_config.model_copy(update={"api_key": SecretStr(key)})
    endpoint = Endpoint(httpx.Response(401, text=f"bad key {key}"))
    with pytest.raises(LLMStatusError, match=r"401: bad key \*\*\*") as caught:
        await endpoint.translator(config)("hello")
    assert len(endpoint.bodies) == 1
    assert error_code(caught.value) == "llm_failed"


def test_client_uses_configured_timeout() -> None:
    assert build_llm_http_client(180.0).timeout.read == 180.0


async def test_request_forces_one_self_contained_tool(
    agent_config: ConfigSchema,
) -> None:
    endpoint = Endpoint(httpx.Response(200, json=completion('{"results": []}')))
    await endpoint.scorer(agent_config)("hello")

    [body] = endpoint.bodies
    assert body["tool_choice"] == "required"
    assert body["temperature"] == 0.0
    system, user = body["messages"]
    assert system["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert user == {"role": "user", "content": "hello"}
    [tool] = body["tools"]
    assert "$ref" not in json.dumps(tool)
    item = tool["function"]["parameters"]["properties"]["results"]["items"]
    assert item["properties"]["deductions"]["items"]["required"] == [
        "dim",
        "pts",
        "reason",
    ]


@pytest.mark.parametrize(
    ("model", "sent"), [("gpt-5-mini", False), ("gpt-5-chat", True), ("other", True)]
)
async def test_temperature_is_omitted_where_the_model_rejects_it(
    agent_config: ConfigSchema, model: str, sent: bool
) -> None:
    endpoint = Endpoint(httpx.Response(200, json=completion(ANSWER)))
    await endpoint.translator(agent_config, model=model)("hello")
    assert ("temperature" in endpoint.bodies[0]) is sent


async def test_raw_newline_inside_the_answer_is_accepted(
    agent_config: ConfigSchema,
) -> None:
    reply = completion('{"results": [{"id": 1, "result": "一\n二"}]}')
    endpoint = Endpoint(httpx.Response(200, json=reply))
    answer = await endpoint.translator(agent_config)("hello")
    assert answer.results[0].result == "一\n二"


@pytest.mark.parametrize("arguments", [(), ('{"results": [',)])
async def test_incomplete_answer_is_asked_again(
    agent_config: ConfigSchema, arguments: tuple[str, ...]
) -> None:
    endpoint = Endpoint(
        httpx.Response(200, json=completion(*arguments)),
        httpx.Response(200, json=completion(ANSWER)),
    )
    answer = await endpoint.translator(agent_config)("hello")
    assert answer.results[0].result == "译文"
    assert endpoint.bodies[0] == endpoint.bodies[1]


async def test_answers_that_stay_incomplete_raise(agent_config: ConfigSchema) -> None:
    endpoint = Endpoint(*[httpx.Response(200, json=completion()) for _ in range(3)])
    with pytest.raises(ValueError, match="in 3 answers"):
        await endpoint.translator(agent_config)("hello")


@pytest.mark.parametrize(
    "arguments",
    [(ANSWER, ANSWER), ('{"results": [{"id": 1}]}',)],
    ids=["two-calls", "missing-field"],
)
async def test_unusable_answer_raises(
    agent_config: ConfigSchema, arguments: tuple[str, ...]
) -> None:
    endpoint = Endpoint(httpx.Response(200, json=completion(*arguments)))
    with pytest.raises(ValueError):
        await endpoint.translator(agent_config)("hello")


async def test_output_limit_and_reasoning_effort_come_from_the_config(
    agent_config: ConfigSchema,
) -> None:
    config = agent_config.model_copy(
        update={"max_completion_tokens": 9000, "reasoning_effort": "low"}
    )
    endpoint = Endpoint(httpx.Response(200, json=completion(ANSWER)))
    await endpoint.translator(config)("hello")
    assert endpoint.bodies[0]["max_completion_tokens"] == 9000
    assert endpoint.bodies[0]["reasoning_effort"] == "low"


async def test_default_reasoning_effort_is_left_out(
    agent_config: ConfigSchema,
) -> None:
    config = agent_config.model_copy(update={"reasoning_effort": "default"})
    endpoint = Endpoint(httpx.Response(200, json=completion(ANSWER)))
    await endpoint.translator(config)("hello")
    assert "reasoning_effort" not in endpoint.bodies[0]
