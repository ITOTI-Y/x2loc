import asyncio
from typing import TypedDict

from httpx2 import AsyncClient
from loguru import logger

from src.agent.config import ConfigSchema
from src.agent.llm import (
    build_scorer_llm,
    build_tag_validator_llm,
    build_translator_llm,
)
from src.agent.nodes.fetch_empty import (
    FetchEmptyOutputSchema,
    UnitIterator,
    fetch_empty,
)
from src.agent.nodes.glossary_loader import GlossaryLoaderOutputSchema, load_glossaries
from src.agent.nodes.pattern_extractor import (
    PatternExtractorOutputSchema,
    pattern_extractor,
)
from src.agent.nodes.scorer import ScorerOutputSchema, scorer
from src.agent.nodes.tag_validator import TagValidatorOutputSchema, tag_validator
from src.agent.nodes.translator import TranslateOutputSchema, translator
from src.agent.nodes.uploader import BackgroundUploader, UploaderOutputSchema, uploader
from src.agent.review import ReviewOutputSchema, ReviewPolicy
from src.agent.transport import LLMClient, build_llm_http_client
from src.models.agent import ComponentInfoSchema, NewAgentStateSchema
from src.services.context_index import ContextIndexSource
from src.services.glossary import GlossarySource
from src.services.stores import UnitStore
from src.services.weblate import AsyncWeblateClient


class ContextResultsOutputSchema(TypedDict):
    context_results: dict[int, list[ComponentInfoSchema]]


class WorkflowNodes:
    """Binds client/config/policy (and the once-built LLM agents) to nodes.

    One instance serves an entire job. The LLM agents, the glossary
    snapshot and the Weblate connection pool are built once, not once per
    component — the automatic path translates many components through the
    same instance.
    """

    def __init__(
        self,
        client: AsyncWeblateClient,
        config: ConfigSchema,
        *,
        review: ReviewPolicy,
        store: UnitStore,
        glossaries: GlossarySource,
        context: ContextIndexSource,
        llm_slots: asyncio.Semaphore,
        owns_client: bool = True,
        http_async_client: AsyncClient | None = None,
    ) -> None:
        self._client = client
        self._config = config
        self._review = review
        self._owns_client = owns_client
        self._llm_slots = llm_slots
        self._glossary_snapshots = glossaries
        self._unit_iterator = UnitIterator(store)
        self._owns_llm_http = http_async_client is None
        self._llm_http = http_async_client or build_llm_http_client(
            config.llm_timeout_seconds
        )
        llm_client = LLMClient(
            self._llm_http, base_url=config.base_url, api_key=config.api_key
        )
        self._translator_agent = build_translator_llm(
            config, llm_client, model=config.translation_model_name
        )
        self._retry_translator_agent = (
            self._translator_agent
            if config.effective_retry_translation_model == config.translation_model_name
            else build_translator_llm(
                config,
                llm_client,
                model=config.effective_retry_translation_model,
            )
        )
        self._tag_validator_llm = build_tag_validator_llm(config, llm_client)
        self._scorer_llm = build_scorer_llm(config, llm_client)
        self._glossaries: asyncio.Task[GlossaryLoaderOutputSchema] | None = None
        self._context = context
        self._background_uploader = BackgroundUploader(store)

    @property
    def extracts_patterns(self) -> bool:
        return self._review.extracts_patterns

    async def glossary_loader(
        self, state: NewAgentStateSchema
    ) -> GlossaryLoaderOutputSchema:
        """Single-flight per-job load.

        There is no await between the None check and the task assignment,
        so concurrent components on one event loop share a single load
        instead of each issuing three full Weblate reads.
        """
        if self._glossaries is None:
            self._glossaries = asyncio.create_task(
                load_glossaries(self._glossary_snapshots, self._config)
            )
        return await self._glossaries

    async def fetch_empty(self, state: NewAgentStateSchema) -> FetchEmptyOutputSchema:
        return await fetch_empty(
            state, unit_iterator=self._unit_iterator, agent_config=self._config
        )

    async def context_collector(
        self, state: NewAgentStateSchema
    ) -> ContextResultsOutputSchema:
        index = await self._context.index()
        return {
            "context_results": {
                unit.id: index.lookup(unit.source, exclude_slug=state.component_slug)
                for unit in state.to_translate
            }
        }

    async def translator(self, state: NewAgentStateSchema) -> TranslateOutputSchema:
        # attempts > 0 only on a quality-gate retry round of the same batch.
        agent = (
            self._retry_translator_agent
            if state.attempts > 0
            else self._translator_agent
        )
        return await translator(
            state, agent_config=self._config, llm_slots=self._llm_slots, agent=agent
        )

    async def tag_validator(
        self, state: NewAgentStateSchema
    ) -> TagValidatorOutputSchema:
        return await tag_validator(
            state,
            agent_config=self._config,
            llm_slots=self._llm_slots,
            llm=self._tag_validator_llm,
        )

    async def scorer(self, state: NewAgentStateSchema) -> ScorerOutputSchema:
        return await scorer(
            state,
            agent_config=self._config,
            llm_slots=self._llm_slots,
            llm=self._scorer_llm,
        )

    async def review(self, state: NewAgentStateSchema) -> ReviewOutputSchema:
        return await self._review(state, agent_config=self._config)

    async def uploader(self, state: NewAgentStateSchema) -> UploaderOutputSchema:
        return await uploader(state, background_uploader=self._background_uploader)

    async def pattern_extractor(
        self, state: NewAgentStateSchema
    ) -> PatternExtractorOutputSchema:
        return await asyncio.to_thread(pattern_extractor, state)

    async def drain_uploads(self) -> None:
        await self._background_uploader.drain()
        logger.success("[UPLOAD] Background uploader drained")

    async def aclose(self) -> None:
        if self._glossaries is not None:
            self._glossaries.cancel()
            await asyncio.gather(self._glossaries, return_exceptions=True)
        try:
            await self.drain_uploads()
        except BaseExceptionGroup:
            logger.exception("Background uploads failed during close")
        if self._owns_llm_http:
            await self._llm_http.aclose()
        if self._owns_client:
            await self._context.aclose()
            await self._glossary_snapshots.aclose()
            await self._client.close()
