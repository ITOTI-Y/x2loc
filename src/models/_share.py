from enum import StrEnum
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

DEFAULT_BATCH_SIZE: Final = 10
DEFAULT_LLM_CONCURRENCY: Final = 30
MAX_LLM_CONCURRENCY: Final = 100
DEFAULT_LLM_TIMEOUT_SECONDS: Final = 45.0
DEFAULT_MAX_COMPLETION_TOKENS: Final = 16384

# "default" leaves `reasoning_effort` out of the request, for models that
# reject the parameter.
type ReasoningEffort = Literal["default", "none", "minimal", "low", "medium", "high"]
DEFAULT_REASONING_EFFORT: Final = "minimal"


class BaseSchema(BaseModel):
    model_config = ConfigDict(
        from_attributes=True,
        validate_assignment=True,
        str_strip_whitespace=True,
        populate_by_name=True,
    )


class PlaceholderType(StrEnum):
    XGPARAM = "xgparam"
    ABILITY = "ability"
    BULLET = "bullet"
    HEAL = "heal"
    BR = "br"
    HTML = "html"
    PERCENT = "percent"
    PERCENT_WRAPPED = "percent_wrapped"
    NEWLINE = "newline"
    XML_VAR = "xml_var"
    XML_SELF_CLOSE = "xml_self_close"


class SectionHeaderFormat(StrEnum):
    CLASS_ONLY = "class_only"  # [UIUtilities_Text]
    OBJECT_CLASS = "object_class"  # [BattleScanner X2AbilityTemplate]
    PACKAGE_CLASS = "package_class"  # [XComGame.UIFinalShell]
    ARCHETYPE_CLASS = "archetype_class"  # [Archetypes.ARC_xxx ClassName]
