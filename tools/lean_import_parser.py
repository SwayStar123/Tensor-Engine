"""Parse direct Lean import commands."""
from __future__ import annotations

import re
from dataclasses import dataclass


IMPORT_LINE = re.compile(
    r"^(?P<public>public\s+)?(?P<meta>meta\s+)?import\s+(?:all\s+)?(?P<module>\S+)\s*$",
    re.MULTILINE,
)


@dataclass(frozen=True)
class LeanImport:
    module: str
    public: bool


def import_commands(source: str) -> tuple[LeanImport, ...]:
    """Return the one-module import commands in ``source``."""
    return tuple(LeanImport(match["module"], match["public"] is not None)
                 for match in IMPORT_LINE.finditer(source))


def imported_modules(source: str) -> tuple[str, ...]:
    return tuple(command.module for command in import_commands(source))
