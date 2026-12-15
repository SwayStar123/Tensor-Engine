"""Where a recording charges an access: the repository root and, where outside it, the repository's git directory and
common directory (a worktree's `.git` is a file pointing there). A path is named relative to the root, or `@git/...`,
`@common/...` for those directories. An access is charged to the paths the kernel resolved it to (every symbolic link
and `..` as the kernel takes them), and to the directories and links on the way."""
import os
import posixpath
import subprocess
from typing import NamedTuple

from tests import fingerprint
from tests.strace_calls import CONTENT

ROOT = "."
LINK_LIMIT = 40


class Walk(NamedTuple):
    real: str               # where the path ends, its links followed
    steps: list[str]        # the paths on the way (directories, and the links followed), the end not among them
    links: list[str]        # the links followed


def walk(path: str, follow: bool = True) -> Walk:
    """The kernel's resolution of the absolute ``path``: a `..` takes the parent of what the path has resolved to so
    far, a link its target in place; with ``follow`` false a last link is the end."""
    pending, current, nodes, links = path.split("/")[::-1], "", [], []
    while pending:
        part = pending.pop()
        if part in ("", "."):
            continue
        if part == "..":
            current = current.rpartition("/")[0]
            continue
        step = f"{current}/{part}"
        nodes.append(step)
        if (pending or follow) and os.path.islink(step) and len(links) < LINK_LIMIT:
            links.append(step)
            target = os.readlink(step)
            current = "" if target.startswith("/") else current
            pending += target.split("/")[::-1]
        else:
            current = step
    return Walk(current or "/", [node for node in nodes if node != current], links)


class Scope:
    """The directories a recording tracks, as one `named` path space."""

    def __init__(self, root: str):
        self.root = os.path.realpath(root)
        self.anchors: dict[str, str] = {}
        done = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-dir", "--git-common-dir"],
                              cwd=self.root, capture_output=True, text=True)
        outside = [os.path.realpath(line) for line in done.stdout.split("\n")[:2] if done.returncode == 0 and line]
        for name, directory in zip(("@git", "@common"), dict.fromkeys(outside)):
            if not self.within(directory, self.root):
                self.anchors[name] = directory

    @staticmethod
    def within(path: str, directory: str) -> bool:
        return path == directory or path.startswith(directory.rstrip("/") + "/")

    def absolute(self, named: str) -> str:
        """The absolute path of a named one."""
        head, _, rest = named.partition("/")
        if head in self.anchors:
            return posixpath.join(self.anchors[head], rest) if rest else self.anchors[head]
        return self.root if named == ROOT else f"{self.root}/{named}"

    def named(self, absolute: str) -> str | None:
        """The named path of an absolute one, None where it is outside every tracked directory."""
        if self.within(absolute, self.root):
            return absolute[len(self.root) + 1:] or ROOT
        for name, directory in self.anchors.items():
            if self.within(absolute, directory):
                return name + absolute[len(directory):]
        return None

    def trees(self) -> list[tuple[str, str]]:
        """(named path, absolute path) of each tree a recording lists before it starts."""
        return [(ROOT, self.root), *((name, directory) for name, directory in self.anchors.items())]

    def fingerprint(self, key: str) -> str:
        return fingerprint.fingerprint(key[0], self.absolute(key[2:]))


class Found(NamedTuple):
    written: str                # the first named path it is charged to, for messages
    charged: list[str]          # every named path it is charged to
    identities: set[str]        # the named paths whose state it depends on: the kernel's resolutions of it
    steps: list[str]            # the named paths it went through (directories, links followed)
    leaves: bool                # it left the tracked trees through a link inside them (its identities are as written)


class Paths:
    """The named paths of the accesses of a recording, without its own directories and bytecode."""

    def __init__(self, scope: Scope, dropped: set[str]):
        self.scope, self.dropped = scope, dropped
        self.walks: dict[tuple[str, bool], Walk] = {}

    def named(self, absolute: str) -> str | None:
        found = self.scope.named(absolute)
        return None if found is None or any(Scope.within(found, directory) for directory in self.dropped) else found

    def walk(self, path: str, follow: bool = True) -> Walk:
        if (path, follow) not in self.walks:
            self.walks[path, follow] = walk(path, follow)
        return self.walks[path, follow]

    def of(self, access) -> Found | None:
        """What an access charges, bytecode being its source's (the rest of a `__pycache__` charges nothing)."""
        parts, real = access.path.split("/"), access.real
        if fingerprint.PYCACHE in parts:
            pyc = parts[-2:-1] == [fingerprint.PYCACHE] and parts[-1].endswith(".pyc")
            if access.kind != CONTENT or not pyc:
                return None
            parts, real = [*parts[:-2], parts[-1].split(".")[0] + ".py"], None
        path = "/".join(parts)
        followed = self.walk(path)
        identities = {found for found in map(self.named, (real or followed.real, self.walk(path, False).real)) if found}
        plain = "/" + "/".join(part for part in parts if part not in ("", "."))
        lexical = self.named(plain) if ".." not in parts else None
        charged = sorted(identities)
        steps = [found for found in map(self.named, followed.steps) if found and found != ROOT]
        exits = [found for found in map(self.named, followed.links) if found]
        leaves = not identities and bool(exits)
        if leaves:
            identities = {lexical or exits[-1]}
            charged = sorted(identities)
        return Found(lexical or (charged or steps)[0], charged, identities, steps, leaves) if charged else None
