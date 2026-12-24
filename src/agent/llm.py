from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any, Final

from loguru import logger
from pydantic import BaseModel

from src.agent.config import ConfigSchema
from src.agent.prompts import (
    scoring_system_blocks,
    tag_fix_system_blocks,
    translation_system_blocks,
)
from src.agent.transport import LLMClient, LLMStatusError
from src.models._share import ReasoningEffort
from src.models.agent import (
    ScoreBatchOutputSchema,
    SystemBlockSchema,
    TranslationBatchOutputSchema,
)

type StructuredAgent[T] = Callable[[str], Awaitable[T]]
type TranslationAgent = StructuredAgent[TranslationBatchOutputSchema]
type ScoringAgent = StructuredAgent[ScoreBatchOutputSchema]

FATAL_LLM_STATUS: Final = frozenset({400, 401, 403, 404})
# Requests spent on one prompt while the model answers without a complete tool
# call, as reasoning models do when they run into `max_completion_tokens`.
MAX_ASKS: Final = 3


def raise_if_fatal_llm_error(exc: BaseException) -> None:
    """Re-raise configuration-class LLM failures instead of degrading them.

    Auth, permission, unknown-model and malformed-request errors fail every
    retry identically, so retrying them only burns quality-gate rounds.
    Timeouts, rate limits and 5xx are retried by the transport first; the
    ones that outlast it become empty results for the quality gate.
    """
    if isinstance(exc, LLMStatusError) and exc.status_code in FATAL_LLM_STATUS:
        raise exc


def build_translator_llm(
    config: ConfigSchema, client: LLMClient, *, model: str
) -> TranslationAgent:
    return _structured_agent(
        config,
        client,
        model=model,
        temperature=config.translation_temperature,
        system=translation_system_blocks(config.target_lang),
        output=TranslationBatchOutputSchema,
    )


def build_tag_validator_llm(
    config: ConfigSchema, client: LLMClient
) -> TranslationAgent:
    return _structured_agent(
        config,
        client,
        model=config.effective_validate_model,
        temperature=config.validate_temperature,
        system=tag_fix_system_blocks(config.target_lang),
        output=TranslationBatchOutputSchema,
    )


def build_scorer_llm(config: ConfigSchema, client: LLMClient) -> ScoringAgent:
    return _structured_agent(
        config,
        client,
        model=config.effective_scoring_model,
        temperature=config.scoring_temperature,
        system=scoring_system_blocks(config.target_lang),
        output=ScoreBatchOutputSchema,
    )


def _structured_agent[T: BaseModel](
    config: ConfigSchema,
    client: LLMClient,
    *,
    model: str,
    temperature: float,
    system: SystemBlockSchema,
    output: type[T],
) -> StructuredAgent[T]:
    """An agent that answers one user prompt by calling `output` as a tool."""
    schema = output.model_json_schema()
    parameters = _inline_refs(schema, schema.get("$defs", {}))
    request: dict[str, Any] = {
        "model": model,
        "tools": [
            {
                "type": "function",
                "function": {"name": output.__name__, "parameters": parameters},
            }
        ],
        "tool_choice": "required",
        **completion_options(config.max_completion_tokens, config.reasoning_effort),
    }
    if _accepts_temperature(model):
        request["temperature"] = temperature

    async def ask(prompt: str) -> T:
        body = {
            **request,
            "messages": [
                {"role": "system", "content": [system]},
                {"role": "user", "content": prompt},
            ],
        }
        for attempt in range(1, MAX_ASKS + 1):
            choice = (await client.complete(body))["choices"][0]
            calls = choice["message"].get("tool_calls") or []
            if len(calls) > 1:
                raise ValueError(f"expected one answer, got {len(calls)}")
            if calls:
                try:
                    # Models put raw newlines inside JSON strings; strict parsing
                    # would reject the whole batch for one.
                    answer = json.loads(calls[0]["function"]["arguments"], strict=False)
                except json.JSONDecodeError:
                    pass
                else:
                    return output.model_validate(answer)
            logger.debug(
                "{} gave no complete {} (finish_reason={}); ask {}/{}",
                model,
                output.__name__,
                choice.get("finish_reason"),
                attempt,
                MAX_ASKS,
            )
        raise ValueError(
            f"no complete {output.__name__} in {MAX_ASKS} answers "
            f"(finish_reason={choice.get('finish_reason')})"
        )

    return ask


def completion_options(
    max_completion_tokens: int, reasoning_effort: ReasoningEffort
) -> dict[str, Any]:
    options: dict[str, Any] = {"max_completion_tokens": max_completion_tokens}
    if reasoning_effort != "default":
        options["reasoning_effort"] = reasoning_effort
    return options


def _accepts_temperature(model: str) -> bool:
    """The gpt-5 reasoning models reject any temperature but their default."""
    name = model.lower()
    return not name.startswith("gpt-5") or "chat" in name


def _inline_refs(node: Any, defs: dict[str, Any]) -> Any:
    """Resolve `$ref`s and drop titles: some OpenAI compatible endpoints
    reject `$defs` in tool parameters."""
    if isinstance(node, list):
        return [_inline_refs(item, defs) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        node = defs[node["$ref"].removeprefix("#/$defs/")] | {
            key: value for key, value in node.items() if key != "$ref"
        }
    return {
        key: _inline_refs(value, defs)
        for key, value in node.items()
        if key != "$defs" and not (key == "title" and isinstance(value, str))
    }
