from __future__ import annotations

import ipaddress
from pathlib import Path
from typing import Any, Self, cast

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

from src.models._share import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    DEFAULT_MAX_COMPLETION_TOKENS,
    DEFAULT_REASONING_EFFORT,
    BaseSchema,
    ReasoningEffort,
)
from src.models.store import (
    DEFAULT_PRIORITY,
    SourceKind,
    StoreMode,
    check_priority,
)
from src.models.weblate import WeblateConfigSchema
from src.models.workshop import SteamConfigSchema, WorkshopLimitsSchema


class GlossaryConfigSchema(BaseSchema):
    base_slug: str = "glossary-bases"
    mods_slug: str = "glossary-mods"
    custom_slug: str = "glossary-custom"


class LocalConfigSchema(BaseSchema):
    """Paths of a local XCOM 2 install, read only by `x2loc local`."""

    workshop_dir: Path
    mods_dir: Path


class AgentDefaultsSchema(BaseSchema):
    """Job LLM defaults from the `[agent]` TOML table.

    A job request may override any of them; empty request fields fall back
    here, so routine submissions carry nothing but the workshop URL.
    """

    api_key: SecretStr = SecretStr("")
    base_url: str = "https://openrouter.ai/api/v1"
    translation_model_name: str = ""
    # Used for quality-gate retries; empty keeps `translation_model_name`.
    retry_translation_model_name: str = ""
    validate_model_name: str = ""
    scoring_model_name: str = ""
    batch_size: int = DEFAULT_BATCH_SIZE
    # Units packed into one translate/validate/score request.
    units_per_request: int = Field(default=1, ge=1)
    auto_approve_threshold: int = 95
    # Per LLM request; flex-tier endpoints queue for minutes and need more.
    llm_timeout_seconds: float = Field(default=DEFAULT_LLM_TIMEOUT_SECONDS, gt=0)
    # Per LLM request, reasoning tokens included.
    max_completion_tokens: int = Field(default=DEFAULT_MAX_COMPLETION_TOKENS, ge=1)
    reasoning_effort: ReasoningEffort = DEFAULT_REASONING_EFFORT


def _default_limits() -> WorkshopLimitsSchema:
    return WorkshopLimitsSchema(
        download_timeout_seconds=1800,
        terminate_grace_seconds=10,
        max_total_bytes=4_000_000_000,
        max_file_count=50_000,
        max_loc_file_bytes=50_000_000,
    )


class ServiceConfigSchema(BaseSettings):
    """Layered service configuration: env > TOML > defaults.

    The TOML source is `configs/weblate.local.toml` — shared by the service
    and the interactive CLI, so one gitignored file holds every credential.
    Top-level keys (`service_token`, `data_root`, `bind_port`) sit above
    the first table; `[weblate]`, `[steam]` and `[glossary]` map to the
    nested models. `X2LOC_`-prefixed environment variables override any
    of it for container or CI deployments, nested via `__`, e.g.
    `X2LOC_WEBLATE__TOKEN` and `X2LOC_STEAM__STEAM_PASSWORD`. The path is
    relative to the working directory: run the service from the repository
    root or override via environment.
    """

    model_config = SettingsConfigDict(
        env_prefix="X2LOC_",
        env_nested_delimiter="__",
        toml_file="configs/weblate.local.toml",
        extra="ignore",
    )

    service_token: SecretStr
    data_root: Path
    glossary_cache_dir: Path = Path("data/cache_glossaries")
    bind_host: str = "127.0.0.1"
    bind_port: int = Field(default=8100, ge=1, le=65535)
    # Containers bind 0.0.0.0 inside their private network namespace and
    # rely on the host-side publish rule for exposure control.
    allow_non_loopback_bind: bool = False

    steam: SteamConfigSchema
    weblate: WeblateConfigSchema
    agent: AgentDefaultsSchema = Field(default_factory=AgentDefaultsSchema)
    limits: WorkshopLimitsSchema = Field(default_factory=_default_limits)
    glossary: GlossaryConfigSchema = Field(default_factory=GlossaryConfigSchema)
    # Absent on service hosts, which have no game install.
    local: LocalConfigSchema | None = None
    # Where translations are written: "auto" writes to Weblate with a token
    # and keeps them on this machine without one.
    store: StoreMode = StoreMode.AUTO
    # Overlay source order, first available wins; the source text is last.
    priority: list[SourceKind] = Field(default_factory=lambda: list(DEFAULT_PRIORITY))
    store_path: Path = Path("data/store.sqlite")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            TomlConfigSettingsSource(settings_cls),
        )

    @classmethod
    def from_toml(cls, toml_file: Path) -> Self:
        """Load with a TOML path other than the default (CLI `--config`)."""
        scoped = cast(
            "type[Self]",
            type(
                cls.__name__,
                (cls,),
                {"model_config": cls.model_config | {"toml_file": toml_file}},
            ),
        )
        return scoped()

    @classmethod
    def from_values(cls, **values: Any) -> ServiceConfigSchema:
        """Build from `values` alone, reading neither TOML nor the environment."""
        return _ValuesOnlyServiceConfig(**values)

    @model_validator(mode="after")
    def validate_priority(self) -> ServiceConfigSchema:
        check_priority(self.priority)
        return self

    @property
    def writes_weblate(self) -> bool:
        """Whether jobs write to Weblate rather than this machine's store."""
        if self.store == StoreMode.AUTO:
            return bool(self.weblate.token.get_secret_value())
        return self.store == StoreMode.WEBLATE

    @model_validator(mode="after")
    def validate_loopback(self) -> ServiceConfigSchema:
        if self.allow_non_loopback_bind:
            return self
        if not ipaddress.ip_address(self.bind_host).is_loopback:
            raise ValueError(
                "service must bind to a loopback IP address; set "
                "allow_non_loopback_bind=true only behind a container publish rule"
            )
        return self

    @property
    def work_root(self) -> Path:
        return self.data_root / "work"

    @property
    def artifact_root(self) -> Path:
        return self.data_root / "artifacts"


class _ValuesOnlyServiceConfig(ServiceConfigSchema):
    model_config = ServiceConfigSchema.model_config | {"toml_file": None}

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)
