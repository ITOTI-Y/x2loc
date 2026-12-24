import asyncio
import json
import re

import httpx2 as httpx

from src.agent.config import ConfigSchema
from src.agent.review import HumanReview, ThresholdReview
from src.agent.workflow import build_nodes, translate_component
from src.models.agent import (
    NewAgentStateSchema,
    ReviewDecisionSchema,
    TranslationUnitSchema,
)
from src.models.weblate import WeblateUnitSchema
from src.services.context_index import ContextIndexSource
from src.services.stores import UnitWrite
from src.services.weblate import AsyncWeblateClient


class _RecordingGlossaries:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def units(self, slug: str, language: str) -> list[WeblateUnitSchema]:
        self.calls.append(slug)
        return []

    async def aclose(self) -> None:
        pass


class _FullyTranslatedClient(AsyncWeblateClient):
    async def list_units(
        self, component_slug: str, language: str, q: str = ""
    ) -> list[WeblateUnitSchema]:
        return []

    async def list_component_slugs(self) -> list[str]:
        raise AssertionError("nothing to translate must not build the index")


async def test_fully_translated_component_skips_glossary_load(
    agent_config: ConfigSchema,
) -> None:
    client = _FullyTranslatedClient(agent_config.weblate)
    glossaries = _RecordingGlossaries()
    nodes = build_nodes(
        agent_config,
        review=ThresholdReview(),
        llm_slots=asyncio.Semaphore(1),
        client=client,
        glossaries=glossaries,
        context=ContextIndexSource(client, language="zh_Hans", ttl_seconds=60),
    )
    try:
        final = await translate_component(
            nodes, NewAgentStateSchema(component_slug="done")
        )
    finally:
        await nodes.aclose()
        await client.close()
    assert final.is_end
    assert glossaries.calls == []


class _NoContextClient(AsyncWeblateClient):
    async def list_component_slugs(self) -> list[str]:
        return []


class _MemoryStore:
    def __init__(self, units: list[WeblateUnitSchema]) -> None:
        self._units = units
        self.writes: dict[int, str] = {}

    async def pending(self, slug: str, language: str) -> list[WeblateUnitSchema]:
        return self._units

    async def write(self, item: UnitWrite) -> None:
        self.writes[item.unit_id] = item.target


def _unit(unit_id: int) -> WeblateUnitSchema:
    return WeblateUnitSchema(
        id=unit_id,
        language_code="zh_Hans",
        source=f"Source {unit_id}",
        target="",
        context=f"key-{unit_id}",
    )


def _llm(translation_prompts: list[str]) -> httpx.AsyncClient:
    """Translates every item; scores the first attempt at unit 2 too low."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompt = body["messages"][1]["content"]
        name = body["tools"][0]["function"]["name"]
        ids = [int(i) for i in re.findall(r"## Item (\d+)", prompt)]
        if name == "TranslationBatchOutputSchema":
            translation_prompts.append(prompt)
            word = "重译" if "Previous attempt was rejected" in prompt else "初译"
            results = [{"id": i, "result": f"{word}{i}"} for i in ids]
        else:
            results = [
                {"id": i, "score": 10 if "初译2" in prompt else 100} for i in ids
            ]
        call = {
            "id": "call",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps({"results": results})},
        }
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        choice = {"index": 0, "message": message, "finish_reason": "tool_calls"}
        return httpx.Response(200, json={"id": "c", "choices": [choice]})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_batches_run_to_the_end_and_rejected_units_are_redone(
    agent_config: ConfigSchema,
) -> None:
    config = agent_config.model_copy(update={"batch_size": 2, "units_per_request": 1})
    prompts: list[str] = []
    store = _MemoryStore([_unit(1), _unit(2), _unit(3)])
    glossaries = _RecordingGlossaries()
    async with _NoContextClient(config.weblate) as client, _llm(prompts) as http:
        nodes = build_nodes(
            config,
            review=ThresholdReview(),
            llm_slots=asyncio.Semaphore(4),
            client=client,
            store=store,
            glossaries=glossaries,
            context=ContextIndexSource(client, language="zh_Hans", ttl_seconds=60),
            http_async_client=http,
        )
        final = await translate_component(nodes, NewAgentStateSchema())
        await nodes.aclose()

    assert store.writes == {1: "初译1", 2: "重译2", 3: "初译3"}
    assert final.stats["approved"] == 3
    assert len(prompts) == 4
    assert len(glossaries.calls) == len(set(glossaries.calls))


async def test_human_review_decides_and_feeds_pattern_extraction(
    agent_config: ConfigSchema,
) -> None:
    asked: list[tuple[list[int], int]] = []

    def ask(
        scores: list[TranslationUnitSchema], threshold: int
    ) -> list[ReviewDecisionSchema]:
        asked.append(([unit.id for unit in scores], threshold))
        return [
            ReviewDecisionSchema(unit_id=1, action="modify", translation="人工"),
            ReviewDecisionSchema(unit_id=3, action="skip"),
        ]

    store = _MemoryStore([_unit(1), _unit(3)])
    async with _NoContextClient(agent_config.weblate) as client, _llm([]) as http:
        nodes = build_nodes(
            agent_config,
            review=HumanReview(ask),
            llm_slots=asyncio.Semaphore(4),
            client=client,
            store=store,
            glossaries=_RecordingGlossaries(),
            context=ContextIndexSource(client, language="zh_Hans", ttl_seconds=60),
            http_async_client=http,
        )
        final = await translate_component(nodes, NewAgentStateSchema())
        await nodes.aclose()

    assert asked == [([1, 3], agent_config.auto_approve_threshold)]
    assert store.writes == {1: "人工"}
    assert final.approved_pairs == {"Source 1": "人工"}
