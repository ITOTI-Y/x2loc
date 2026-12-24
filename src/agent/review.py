from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Protocol, TypedDict

from loguru import logger

from src.agent.config import ConfigSchema
from src.models.agent import (
    NewAgentStateSchema,
    ReviewDecisionSchema,
    TranslationUnitSchema,
)
from src.models.weblate import WeblateUnitSchema


class ReviewOutputSchema(TypedDict):
    decisions: list[ReviewDecisionSchema]
    accepted_decisions: list[ReviewDecisionSchema]
    to_translate: list[WeblateUnitSchema]
    quality_feedback: dict[int, str]
    attempts: int
    retry_pending: bool
    best_candidates: dict[int, tuple[int, str, str]]


class ReviewPolicy(Protocol):
    """Turns scored candidates into accept/skip decisions.

    `extracts_patterns` selects whether the workflow runs `pattern_extractor`
    after upload to add templates from this session's decisions on top of
    the glossary-derived ones. Only human-approved translations may feed
    it, so the automatic policy leaves it out.
    """

    extracts_patterns: bool

    async def __call__(
        self, state: NewAgentStateSchema, *, agent_config: ConfigSchema
    ) -> ReviewOutputSchema: ...


class HumanReview:
    """Hand the scored batch to a human.

    `ask` gets the batch and the accept threshold. It blocks on the terminal,
    so it runs in a thread and uploads of the previous batch continue.
    """

    extracts_patterns = True

    def __init__(
        self,
        ask: Callable[[list[TranslationUnitSchema], int], list[ReviewDecisionSchema]],
    ) -> None:
        self._ask = ask

    async def __call__(
        self, state: NewAgentStateSchema, *, agent_config: ConfigSchema
    ) -> ReviewOutputSchema:
        decisions = await asyncio.to_thread(
            self._ask, state.scores, agent_config.auto_approve_threshold
        )
        return {
            "decisions": decisions,
            "accepted_decisions": [],
            "to_translate": [],
            "quality_feedback": {},
            "attempts": 0,
            "retry_pending": False,
            "best_candidates": {},
        }


class ThresholdReview:
    """Accept on a valid tag set and a score at or above the threshold.

    Failures are fed back into the next translation round. Once
    `max_translation_attempts` rounds are spent, each remaining failure gets
    its highest-scoring tag-valid candidate from any round, written as
    "needs editing" for a human to review; that state also keeps it out of
    the next run's empty-unit fetch. A unit with no tag-valid candidate is
    skipped and stays empty: a broken tag set would fail the overlay check.
    """

    extracts_patterns = False

    async def __call__(
        self, state: NewAgentStateSchema, *, agent_config: ConfigSchema
    ) -> ReviewOutputSchema:
        accepted = list(state.accepted_decisions)
        failed: list[TranslationUnitSchema] = []
        for unit in state.scores:
            score = unit.score_result.score if unit.score_result else 0
            if (
                unit.translated.strip()
                and unit.tag_valid
                and score >= agent_config.auto_approve_threshold
            ):
                accepted.append(
                    ReviewDecisionSchema(
                        unit_id=unit.id, action="approve", translation=unit.translated
                    )
                )
            else:
                failed.append(unit)

        best = dict(state.best_candidates)
        for unit in failed:
            score = unit.score_result.score if unit.score_result else 0
            if unit.translated.strip() and unit.tag_valid:
                previous = best.get(unit.id)
                if previous is None or score > previous[0]:
                    best[unit.id] = (score, unit.translated, _review(unit))

        if not failed:
            return {
                "decisions": accepted,
                "accepted_decisions": [],
                "to_translate": [],
                "quality_feedback": {},
                "attempts": 0,
                "retry_pending": False,
                "best_candidates": {},
            }

        attempts = state.attempts + 1
        if attempts >= agent_config.max_translation_attempts:
            exhausted: list[ReviewDecisionSchema] = []
            for unit in failed:
                score = unit.score_result.score if unit.score_result else 0
                notes = unit.score_result.notes if unit.score_result else ""
                candidate = best.get(unit.id)
                logger.warning(
                    "Quality gate exhausted for unit {} [{}], {}: score={} "
                    "tag_valid={} notes={!r} source={!r} last_translation={!r}",
                    unit.id,
                    unit.key,
                    (
                        f"writing best candidate (score {candidate[0]}) "
                        "as needs editing"
                        if candidate
                        else "leaving it empty"
                    ),
                    score,
                    unit.tag_valid,
                    notes,
                    unit.source[:120],
                    unit.translated[:120],
                )
                exhausted.append(
                    ReviewDecisionSchema(
                        unit_id=unit.id,
                        action="needs_editing",
                        translation=candidate[1],
                        comment=(
                            f"x2loc quality gate: no candidate reached "
                            f"{agent_config.auto_approve_threshold} in {attempts} "
                            f"rounds; this is the best one, score {candidate[0]}.\n\n"
                            f"{candidate[2]}"
                        ),
                    )
                    if candidate
                    else ReviewDecisionSchema(
                        unit_id=unit.id, action="skip", translation=""
                    )
                )
            return {
                "decisions": accepted + exhausted,
                "accepted_decisions": [],
                "to_translate": [],
                "quality_feedback": {},
                "attempts": 0,
                "retry_pending": False,
                "best_candidates": {},
            }

        logger.warning(
            "Quality gate rejected {} units; retry {}/{}",
            len(failed),
            attempts,
            agent_config.max_translation_attempts,
        )
        return {
            "decisions": [],
            "accepted_decisions": accepted,
            "to_translate": [unit.original_unit for unit in failed],
            "quality_feedback": {unit.id: _feedback(unit) for unit in failed},
            "attempts": attempts,
            "retry_pending": True,
            "best_candidates": best,
        }


def _review(unit: TranslationUnitSchema) -> str:
    """The scorer's verdict as Markdown, for the reviewer in Weblate."""
    result = unit.score_result
    if result is None:
        return "No structured score was returned."
    lines = [f"- {item.dim} -{item.pts}: {item.reason}" for item in result.deductions]
    if result.notes:
        lines.append(f"\nScorer notes: {result.notes}")
    if result.suggested_translation:
        lines.append(f"\nScorer suggestion: {result.suggested_translation}")
    return "\n".join(lines) or "The scorer gave no reason."


def _feedback(unit: TranslationUnitSchema) -> str:
    if unit.score_result is None:
        return "No structured score was returned. Produce a complete valid translation."
    deductions = "; ".join(
        f"{item.dim}: -{item.pts} {item.reason}"
        for item in unit.score_result.deductions
    )
    return (
        f"Previous score: {unit.score_result.score}. "
        f"Tag valid: {unit.tag_valid}. Deductions: {deductions}. "
        f"Suggested translation: {unit.score_result.suggested_translation}"
    )
