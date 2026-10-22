from pathlib import Path

from src.app.catalog import scan_mods
from tests.cli.test_local import LIMITS
from tests.conftest import _write_loc_file


def _write_mod(root: Path, localization: str) -> None:
    root.mkdir(parents=True)
    (root / "TestMod.XComMod").write_text("[mod]\nTitle=Test Mod\n", encoding="utf-8")
    _write_loc_file(root / "Localization" / "Foo.int", localization)


def test_a_mod_whose_files_hold_no_keys_has_nothing_to_translate(
    tmp_path: Path,
) -> None:
    _write_mod(tmp_path / "111", '[S]\nK="V"')
    _write_mod(tmp_path / "222", ";Place localized text in this file")

    entries = {entry.workshop_id: entry for entry in scan_mods(tmp_path, None, LIMITS)}

    assert entries["111"].problem is None
    assert entries["111"].slugs
    assert entries["222"].problem == "no_translatable_units"
