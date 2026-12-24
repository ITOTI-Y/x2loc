import threading
from pathlib import Path

from loguru import logger

from src._share import LANG_EXT_MAP
from src.core._share import (
    ARRAY_INDEX_RE,
    COMMENT_PREFIX,
    ENTRY_RE,
    PLACEHOLDER_PATTERNS,
    SECTION_RE,
)
from src.models._share import SectionHeaderFormat
from src.models.entry import EntrySchema, PlaceholderSchema, StructFieldSchema
from src.models.file import LocalizationFile
from src.models.section import SectionHeader, SectionSchema


class LocFileParser:
    """Parse UE3 localization files, correcting the malformations real mods
    ship with.

    Each correction is logged at DEBUG; a file that needed any gets one INFO
    summary instead of a warning per line. The count is per thread, because
    one parser instance may serve concurrent jobs.
    """

    def __init__(self) -> None:
        self._local = threading.local()

    def _corrected(self, message: str) -> None:
        logger.debug(message)
        self._local.corrected = getattr(self._local, "corrected", 0) + 1

    def parse(self, path: Path, lang_override: str | None = None) -> LocalizationFile:
        path = path.resolve()

        if not path.exists():
            raise FileNotFoundError(path)

        self._local.corrected = 0

        encoding = self._infer_encoding(path)

        lang = lang_override or self._infer_lang(path)

        lines = self._read_file(path, encoding)

        sections, header_comments = self._scan_lines(lines, path)
        if self._local.corrected:
            logger.info(
                "{}: auto-corrected {} malformed lines (details at DEBUG level)",
                path.name,
                self._local.corrected,
            )

        return LocalizationFile(
            path=path,
            lang=lang,
            encoding=encoding,
            header_comments=header_comments,
            sections=sections,
        )

    def _infer_encoding(self, path: Path) -> str:
        raw = path.read_bytes()
        head = raw[:4]
        match head:
            case _ if head.startswith(b"\xef\xbb\xbf"):
                return "utf-8-sig"
            case _ if head.startswith(b"\xff\xfe"):
                return "utf-16-le"
            case _ if head.startswith(b"\xfe\xff"):
                return "utf-16-be"
            case _:
                for encoding in ("utf-8", "cp1252"):
                    try:
                        raw.decode(encoding)
                    except UnicodeDecodeError:
                        self._corrected(f"{path.name}: not valid {encoding}")
                    else:
                        return encoding
                return "latin1"

    def _read_file(self, path: Path, encoding: str) -> list[str]:
        with open(path, encoding=encoding, errors="strict") as f:
            content = f.read()

        if content.startswith("\ufeff"):
            content = content[1:]

        # `splitlines` also breaks at characters that occur inside values, such
        # as U+0085 and U+2028, and would cut the text there.
        return content.split("\n")

    def _infer_lang(self, path: Path) -> str:
        ext = path.suffix.lstrip(".").lower()
        lang = LANG_EXT_MAP.get(ext)
        if not lang:
            raise ValueError(f"Unsupported file extension: {ext}")
        return lang

    def _scan_lines(
        self, lines: list[str], path: Path
    ) -> tuple[list[SectionSchema], list[str]]:
        current_section: SectionSchema | None = None
        pending_comments: list[str] = []
        sections: list[SectionSchema] = []
        header_comments: list[str] = []
        seen_first_section = False

        for line_number, raw_line in enumerate(lines, start=1):
            line = raw_line.strip()

            if not line or line == "\ufeff":
                continue

            if line.startswith(COMMENT_PREFIX):
                pending_comments.append(line[1:].strip())
                continue

            m_section = SECTION_RE.match(line)
            if m_section:
                if current_section is not None:
                    sections.append(current_section)

                if not seen_first_section:
                    header_comments = pending_comments
                    seen_first_section = True
                    section_comments = []
                else:
                    section_comments = pending_comments

                header = self._parse_section_header(m_section.group(1))
                current_section = SectionSchema(
                    header=header,
                    comments=section_comments,
                    entries=[],
                )
                pending_comments = []
                continue

            m_entry = ENTRY_RE.match(line)
            if m_entry:
                if current_section is None:
                    # UE3 engine silently discards entries before any section
                    self._corrected(
                        f"{path.name}:{line_number}: "
                        "Entry before any section header (discarded)"
                    )
                    continue
                entry = self._parse_entry(
                    m_entry.groups(),  # type: ignore
                    line_number,
                    pending_comments,
                )

                pending_comments = []
                current_section.entries.append(entry)
                continue

            self._corrected(f"Unrecognized line {line_number}: {line[:80]}")

        if current_section is not None:
            sections.append(current_section)
        return sections, header_comments

    def _parse_section_header(self, content: str) -> SectionHeader:
        """Parse the content inside [] into a SectionHeader.

        Classifies into one of four formats:
            A: class_only       — [UIUtilities_Text]
            B: object_class     — [BattleScanner X2AbilityTemplate]
            C: package_class    — [XComGame.UIFinalShell]
            D: archetype_class  — [Archetypes.ARC_xxx ClassName]
        """
        content = content.strip()
        tokens = content.split(None, 1)

        match tokens:
            case [single] if "." in single:
                # Format C: "XComGame.UIFinalShell"
                package, class_name = single.rsplit(".", 1)
                return SectionHeader(
                    raw=content,
                    format=SectionHeaderFormat.PACKAGE_CLASS,
                    name=content,
                    class_name=class_name,
                    package=package,
                )

            case [single]:
                # Format A: "UIUtilities_Text"
                return SectionHeader(
                    raw=content,
                    format=SectionHeaderFormat.CLASS_ONLY,
                    name=single,
                    class_name=single,
                )

            case [first, rest] if "." in first:
                # Format D: "Archetypes.ARC_xxx ClassName"
                package, object_part = first.rsplit(".", 1)
                return SectionHeader(
                    raw=content,
                    format=SectionHeaderFormat.ARCHETYPE_CLASS,
                    name=object_part,
                    object_name=object_part,
                    class_name=rest.strip(),
                    package=package,
                )

            case [first, rest]:
                # Format B: "BattleScanner X2AbilityTemplate"
                return SectionHeader(
                    raw=content,
                    format=SectionHeaderFormat.OBJECT_CLASS,
                    name=first,
                    object_name=first,
                    class_name=rest.strip(),
                )

            case _:
                # Defensive fallback — should not happen
                self._corrected(
                    f"Could not classify section header '{content}', "
                    "defaulting to CLASS_ONLY"
                )
                return SectionHeader(
                    raw=content,
                    format=SectionHeaderFormat.CLASS_ONLY,
                    name=content,
                )

    def _parse_entry(
        self, groups: tuple[str, str, str], line_number: int, comments: list[str]
    ) -> EntrySchema:
        plus_prefix, key_with_index, raw_value = groups

        is_append = plus_prefix == "+"

        m_array = ARRAY_INDEX_RE.search(key_with_index)
        if m_array:
            is_array = True
            idx_str = m_array.group(1)
            array_index = int(idx_str) if idx_str.isdigit() else None
        else:
            is_array = False
            array_index = None

        key = key_with_index

        # UE3 .int format allows inline `;comment` trailing on the same
        # line as a key=value. Our ENTRY_RE's `(.*)` group grabs
        # everything up to EOL including the comment, so a line like
        #   Key="Value"    ;explanatory text
        # arrives here with raw_value == `"Value"    ;explanatory text`.
        # Strip the comment BEFORE quote-extraction — otherwise the
        # value-parsing logic mis-classifies the whole thing as an
        # unclosed/malformed string and leaks the leading `"` into
        # `value`. Comments are not preserved in EntrySchema because the
        # translation pipeline has no use for them downstream.
        raw_value = _strip_inline_comment(raw_value)

        raw_value_stripped = raw_value.strip()
        if (
            len(raw_value_stripped) >= 2
            and raw_value_stripped.startswith('"')
            and raw_value_stripped.endswith('"')
        ):
            value = raw_value_stripped[1:-1]
            # Malformed nesting cases observed in real mods:
            #   LocFlyOverText=""Cover Me"        (double-open, single-close)
            #   LocHelpText=""Value"              (same)
            #   TacticalText="""                  (three quotes)
            # After the strict outer strip, the remaining `value` still
            # carries a stray leading and/or trailing `"`. Clean those up
            # here, but respect `\"` — a legitimate escape ends with `"`
            # and the preceding `\` must not be mis-stripped.
            if value.startswith('"'):
                self._corrected(
                    f'Extra leading `"` after outer strip at line {line_number}: '
                    f"{raw_value_stripped[:80]}"
                )
                value = value[1:]
            if value.endswith('"') and not value.endswith('\\"'):
                self._corrected(
                    f'Extra trailing `"` after outer strip at line {line_number}: '
                    f"{raw_value_stripped[:80]}"
                )
                value = value[:-1]

            # Middle stray-quote upgrade:
            #   LocLongDescription="A ... single action." 3 turn cooldown."
            # The middle `"` after "single action." is an UNescaped
            # literal quote that UE3's parser would treat as a premature
            # string terminator, truncating "3 turn cooldown." in-game.
            # Our parser reads the full text permissively (because strict
            # outer-strip takes [1:-1]), but leaves the stray middle `"`
            # inside the value. Upgrade those strays to `\"` so:
            #   - Weblate translators see clean text with visible escapes
            #   - Writeback output is syntactically valid and the
            #     translated .chn actually shows BOTH halves in-game
            #     (arguably a better outcome than the broken original .int)
            # Legitimate `\"` escapes are left alone by walking the string
            # with backslash lookahead.
            value, upgrade_count = _upgrade_middle_stray_quotes(value)
            if upgrade_count:
                self._corrected(
                    f'Upgraded {upgrade_count} middle stray `"` to `\\"` '
                    f"at line {line_number}: {raw_value_stripped[:80]}"
                )
        elif raw_value_stripped.startswith('"'):
            # Unclosed string literal: author forgot the closing `"`.
            # Observed in real mods (e.g. RealModFiles/2867288932 T2/T3/T4
            # weapon templates with `AbilityDescName="..."` missing the
            # trailing quote). Strip the leading `"` alone so downstream
            # Weblate upload and glossary extraction see the intended text
            # rather than leaking the stray quote into translator views.
            self._corrected(
                f"Unclosed string literal at line {line_number}: "
                f"{raw_value_stripped[:80]}"
            )
            value = raw_value_stripped[1:]
        elif raw_value_stripped.endswith('"'):
            # Mirror case: trailing `"` without an opening one. Less
            # common but still observed (mods with typos like
            # `Key=value"`). Strip the trailing orphan.
            self._corrected(
                f"Unopened string literal at line {line_number}: "
                f"{raw_value_stripped[:80]}"
            )
            value = raw_value_stripped[:-1]
        else:
            value = raw_value_stripped

        placeholders = self._extract_placeholders(value)

        struct_fields: list[StructFieldSchema] | None = None
        if is_append and value.startswith("(") and value.endswith(")"):
            struct_fields = self._parse_struct_fields(value[1:-1])

        return EntrySchema(
            key=key,
            raw_value=raw_value,
            value=value,
            is_array=is_array,
            array_index=array_index,
            is_append=is_append,
            struct_fields=struct_fields,
            placeholders=placeholders,
            comments=comments,
            line_number=line_number,
        )

    def _extract_placeholders(self, value: str) -> list[PlaceholderSchema]:
        """Extract all placeholder tokens from a value string.

        Iterates PLACEHOLDER_PATTERNS in priority order.
        Deduplicates by span (first matching pattern wins).
        Returns results sorted by span start position.
        """

        occupied_spans: set[tuple[int, int]] = set()
        results: list[PlaceholderSchema] = []
        for pattern, ph_type in PLACEHOLDER_PATTERNS:
            for m in pattern.finditer(value):
                span = (m.start(), m.end())
                if any(
                    span[0] < occ_end and span[1] > occ_start
                    for occ_start, occ_end in occupied_spans
                ):
                    continue

                occupied_spans.add(span)
                results.append(
                    PlaceholderSchema(
                        pattern=m.group(),
                        type=ph_type,
                        span=span,
                    )
                )
        results.sort(key=lambda p: p.span[0])
        return results

    def _parse_struct_fields(self, content: str) -> list[StructFieldSchema]:
        """Parse the inside of (...) struct literal into individual fields.

        Splits at top-level commas only: those inside quoted strings, where
        `\\"` does not end the string, and inside nested `(...)` values belong
        to their field.
        """
        fields_raw: list[str] = []
        start = 0
        depth = 0
        in_quotes = False

        for i, c in enumerate(content):
            if c == '"':
                if not (in_quotes and content[i - 1] == "\\"):
                    in_quotes = not in_quotes
            elif in_quotes:
                continue
            elif c == "(":
                depth += 1
            elif c == ")":
                depth = max(0, depth - 1)
            elif c == "," and depth == 0:
                fields_raw.append(content[start:i].strip())
                start = i + 1

        tail = content[start:].strip()
        if tail:
            fields_raw.append(tail)

        # Parse each "Key=Value" field
        result: list[StructFieldSchema] = []
        for field_str in fields_raw:
            if "=" not in field_str:
                self._corrected(f"Struct field without '=': '{field_str[:60]}'")
                continue

            field_key, field_raw_value = field_str.split("=", 1)
            field_key = field_key.strip()
            field_raw_value = field_raw_value.strip()

            # Strip quotes for the cleaned value
            if (
                len(field_raw_value) >= 2
                and field_raw_value.startswith('"')
                and field_raw_value.endswith('"')
            ):
                field_value = field_raw_value[1:-1]
                field_placeholders = self._extract_placeholders(field_value)
            else:
                field_value = field_raw_value
                field_placeholders = []  # numeric/non-string — no placeholders

            result.append(
                StructFieldSchema(
                    key=field_key,
                    raw_value=field_raw_value,
                    value=field_value,
                    placeholders=field_placeholders,
                )
            )

        return result


def _upgrade_middle_stray_quotes(value: str) -> tuple[str, int]:
    """Upgrade unescaped `"` to `\\"`, returning (new_value, upgrade_count).

    A `"` preceded by `\\` is treated as an existing escape and left alone.
    Caller context (UE3 round-trip rationale) lives at the call site.
    """
    if '"' not in value:
        return value, 0
    result: list[str] = []
    count = 0
    for c in value:
        if c == '"' and (not result or result[-1] != "\\"):
            result.append('\\"')
            count += 1
        else:
            result.append(c)
    return "".join(result), count


def _strip_inline_comment(raw_value: str) -> str:
    """Strip a UE3 inline `;comment` from the value portion of an entry.

    Scans left-to-right tracking whether we're inside a quoted string,
    and cuts at the first `;` encountered OUTSIDE quotes. Preserves
    semicolons inside quoted content (rare but legal, e.g.
    `Key="Stats;foo"`).

    Handles the `\\"` escape sequence properly: when we see a backslash
    followed by `"` while in_quotes, we skip both characters so the
    inner `"` doesn't flip the quoted state.

    Returns the raw_value up to (but not including) the comment
    semicolon, with trailing whitespace stripped. If no comment is
    present, returns the input unchanged.
    """
    in_quotes = False
    i = 0
    while i < len(raw_value):
        c = raw_value[i]
        if in_quotes:
            if c == "\\" and i + 1 < len(raw_value) and raw_value[i + 1] == '"':
                i += 2
                continue
            if c == '"':
                in_quotes = False
        else:
            if c == '"':
                in_quotes = True
            elif c == ";":
                return raw_value[:i].rstrip()
        i += 1
    return raw_value
