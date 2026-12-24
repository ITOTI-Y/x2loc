import asyncio
from functools import partial
from pathlib import Path
from typing import Annotated

import typer

from src.agent.config import ConfigSchema, build_agent_config
from src.agent.review import HumanReview
from src.agent.workflow import build_nodes, translate_component
from src.config import ServiceConfigSchema
from src.models._share import DEFAULT_LLM_CONCURRENCY
from src.models.agent import NewAgentStateSchema
from src.models.workshop import TARGET_LANGUAGE

app = typer.Typer(name="agent", help="Glossary translation agent.")


async def _run_async(config: ConfigSchema, auto_accept: bool) -> None:
    # Deferred: only this command prompts, and the prompt toolkit is slow to
    # import.
    from src.ui.user import prompt_user_review

    nodes = build_nodes(
        config,
        review=HumanReview(partial(prompt_user_review, auto_accept=auto_accept)),
        llm_slots=asyncio.Semaphore(config.max_concurrency),
    )
    try:
        await translate_component(
            nodes, NewAgentStateSchema(component_slug=config.mods_glossary_slug)
        )
    finally:
        await nodes.aclose()


@app.command()
def run(
    config_path: Annotated[
        Path, typer.Option("--config", "-c", help="Path to the config file.")
    ],
    batch_size: Annotated[int, typer.Option("--batch-size", "-b", help="Batch size.")],
    auto_accept: Annotated[
        bool, typer.Option("--auto-accept", help="Auto accept.")
    ] = False,
) -> None:
    """Run the glossary translation agent."""
    if batch_size <= 0:
        raise typer.BadParameter("--batch-size must be a positive integer")
    service = ServiceConfigSchema.from_toml(config_path)
    config = build_agent_config(
        service,
        service.agent.model_copy(update={"batch_size": batch_size}),
        target_lang=TARGET_LANGUAGE,
        max_concurrency=DEFAULT_LLM_CONCURRENCY,
    )
    asyncio.run(_run_async(config, auto_accept=auto_accept))
