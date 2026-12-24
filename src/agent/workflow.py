from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping

from httpx2 import AsyncClient

from src.agent.config import ConfigSchema
from src.agent.nodes import WorkflowNodes
from src.agent.review import ReviewPolicy
from src.models.agent import NewAgentStateSchema
from src.services.context_index import ContextIndexSource
from src.services.glossary import GlossarySnapshots, GlossarySource
from src.services.stores import UnitStore, WeblateStore
from src.services.weblate import AsyncWeblateClient


def build_nodes(
    config: ConfigSchema,
    *,
    review: ReviewPolicy,
    llm_slots: asyncio.Semaphore,
    client: AsyncWeblateClient | None = None,
    store: UnitStore | None = None,
    glossaries: GlossarySource | None = None,
    context: ContextIndexSource | None = None,
    http_async_client: AsyncClient | None = None,
) -> WorkflowNodes:
    """Assemble the translation steps around one review policy.

    A long-lived service passes `client`, `glossaries` and `context` to
    share one Weblate connection pool, glossary cache and context index
    across jobs, and
    `http_async_client` to share the LLM transport. `llm_slots` caps the
    LLM requests in flight across everything that shares it. The interactive CLI
    passes none; the nodes then own a client, a session-long glossary cache
    and context index, and close them. Translations go to `store`, by
    default straight to Weblate through the client.
    """
    if client is None:
        client = AsyncWeblateClient(config.weblate)
        glossaries = GlossarySnapshots(client, ttl_seconds=math.inf)
        context = ContextIndexSource(
            client, language=config.target_lang, ttl_seconds=math.inf
        )
        owns_client = True
    elif glossaries is None or context is None:
        raise ValueError(
            "a shared Weblate client needs a shared glossary cache and context index"
        )
    else:
        owns_client = False
    return WorkflowNodes(
        client,
        config,
        review=review,
        store=store if store is not None else WeblateStore(client),
        glossaries=glossaries,
        context=context,
        llm_slots=llm_slots,
        owns_client=owns_client,
        http_async_client=http_async_client,
    )


async def translate_component(
    nodes: WorkflowNodes, state: NewAgentStateSchema
) -> NewAgentStateSchema:
    """Translate one component batch by batch and return its final state.

    Glossaries are loaded lazily, on the first batch that needs translating:
    a component Weblate already holds in full ends without paying for three
    full glossary reads and pattern mining. The last uploads may still be in
    flight on return; `nodes.drain_uploads` waits for them.
    """
    while True:
        state = _merge(state, await nodes.fetch_empty(state))
        if state.is_end:
            return state
        if not state.glossaries_loaded:
            state = _merge(state, await nodes.glossary_loader(state))
        state = _merge(state, await nodes.context_collector(state))
        while True:
            state = _merge(state, await nodes.translator(state))
            state = _merge(state, await nodes.tag_validator(state))
            state = _merge(state, await nodes.scorer(state))
            state = _merge(state, await nodes.review(state))
            if not state.retry_pending:
                break
        state = _merge(state, await nodes.uploader(state))
        if nodes.extracts_patterns:
            state = _merge(state, await nodes.pattern_extractor(state))


def _merge(
    state: NewAgentStateSchema, update: Mapping[str, object]
) -> NewAgentStateSchema:
    return state.model_copy(update=dict(update))
