"""Who wrote what during a recording, and which paths are volatile.

Before the first test file starts the controller lists every path of the tracked trees (`tests.scope`: its `lstat`; the
git directories included). A path written during the recording, or that differs at its end from its start, is volatile.
One that did not exist at the start and was written is created by the run: a test file that created it and read it
alone keeps its reads, with the fingerprint of the path as it was at the start (absent, so a leftover is seen); one that
read it present and did not create it, or shares its creation, is uncovered (its result depended on scheduling). One
that existed (a directory: its type, mode and entries) is raced; so is one that appeared with no writer: their readers
are uncovered. A path reached through a link that leaves the tracked trees (named as written) has no start: it is
raced only if a test file wrote it."""
import os
import stat
from collections import defaultdict

from tests import fingerprint
from tests.scope import ROOT, Paths, Scope
from tests.strace_calls import LISTING, WRITE

STABLE, CREATED, RACED, APPEARED = "stable", "created", "raced", "appeared"
LISTED, PATH = "listing", "path"       # what a read sees of a path: its entries, itself


def describe(status: os.stat_result) -> tuple:
    """What differs between two looks at a path: its type and mode, and but for a directory its size, modification time
    and inode."""
    mode = stat.S_IMODE(status.st_mode)
    if stat.S_ISDIR(status.st_mode):
        return "d", mode
    return fingerprint.type_of(status.st_mode), mode, status.st_size, status.st_mtime_ns, status.st_ino


def snapshot(scope: Scope, skipped: set[str]) -> dict[str, tuple]:
    """{named path: (`describe`, a directory's entries)} of every path in the tracked trees, bytecode directories and
    ``skipped`` apart."""
    found = {}
    for top, base in scope.trees():
        stops = {directory for directory in scope.anchors.values() if directory != base}
        pending = [top]
        while pending:
            path = pending.pop()
            full = scope.absolute(path)
            try:
                with os.scandir(full) as scanned:
                    entries = list(scanned)
                found[path] = describe(os.lstat(full)), fingerprint.named(entries)
            except OSError:
                continue
            for entry in entries:
                child = entry.name if path == ROOT else f"{path}/{entry.name}"
                if entry.name == fingerprint.PYCACHE or child in skipped or entry.path in stops:
                    continue
                try:
                    status = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if stat.S_ISDIR(status.st_mode):
                    pending.append(child)
                else:
                    found[child] = describe(status), None
    return found


def view(state, level: str):
    """The part of a path's state (None, an errno, or (`describe`, entries)) a read of ``level`` sees."""
    return state[0] if isinstance(state, tuple) and level == PATH else state


class Ledger:
    """The reads and writes of a recording's test files, and what they leave of each test file's record."""

    def __init__(self, scope: Scope, start: dict[str, tuple], paths: Paths):
        self.scope, self.start, self.paths = scope, start, paths
        self.writers, self.entries = defaultdict(set), defaultdict(set)
        self.states: dict[tuple[str, str], str] = {}
        self.kept: dict[str, set[str]] = {}
        self.initial: set[str] = set()
        self.why: dict[str, str] = {}

    def now(self, identity: str, level: str):
        full = self.scope.absolute(identity)
        status = fingerprint.status(full, False)
        if not isinstance(status, os.stat_result):
            return status
        return describe(status), fingerprint.listing(full) if level == LISTED and stat.S_ISDIR(status.st_mode) else None

    def state(self, identity: str, level: str, outside: bool) -> str:
        """Whether a path is stable, created by the run, raced or appeared, as a read of ``level`` sees it; ``outside``:
        it is reached through a link that leaves the tracked trees (the listing does not see it at the start: it is
        stable unless a test file wrote it)."""
        if (identity, level) not in self.states:
            now, start = self.now(identity, level), self.start.get(identity)
            if outside:
                found = RACED if self.writers.get(identity) else STABLE
            elif start is None:
                found = CREATED if self.writers.get(identity) else APPEARED if now is not None else STABLE
            else:
                found = RACED if self.writers.get(identity) or view(start, level) != view(now, level) else STABLE
            self.states[identity, level] = found
        return self.states[identity, level]

    def combine(self, traces: dict, reasons: dict[str, str | None]) -> tuple:
        """({test file: its keys}, {test file: why it is uncovered}, the keys whose fingerprint is the start's). A test
        file's keys are those of its process tree's accesses that were stable or created by it alone; ``traces`` are
        each test file's accesses (or why its trace cannot be read), ``reasons`` why its own run leaves it uncovered."""
        reads = {}
        for file, trace in traces.items():
            reads[file] = []
            if reason := (trace if isinstance(trace, str) else reasons[file]):
                self.why[file] = reason
            for access in () if isinstance(trace, str) else sorted(trace, key=repr):
                if (found := self.paths.of(access)) is None:
                    continue
                if access.kind == WRITE:
                    for identity in found.identities:
                        self.writers[identity].add(file)
                        self.entries[identity.rpartition("/")[0] or ROOT].add(file)
                else:
                    reads[file].append((access, found))
        for file, made in reads.items():
            self.kept[file], above = set(), set()
            for access, found in made:
                self.read(file, LISTED if access.kind == LISTING else PATH, {f"{access.kind[0]}:{path}" for path in
                                                                              found.charged}, found, access.present)
                for step in set(found.steps) - above:
                    above.add(step)
                    self.read(file, PATH, {f"a:{step}"}, found._replace(written=step, charged=[step],
                                                                         identities={step}, leaves=False), True)
        return self.kept, dict(sorted(self.why.items())), self.initial

    def read(self, file: str, level: str, keys: set[str], found, present: bool) -> None:
        """Keep ``keys`` of a read when every identity it depends on is stable, or created by ``file`` alone (then with
        the start's fingerprint) or not seen present."""
        path = found.written
        states = {identity: self.state(identity, level, found.leaves) for identity in found.identities}
        made = set().union(*(self.writers[identity] | (self.entries[identity] if level == LISTED else set())
                             for identity, state in states.items() if state == CREATED))
        if RACED in states.values():
            self.why.setdefault(file, f"reads {path}, which changed while the recording ran")
        elif APPEARED in states.values():
            self.why.setdefault(file, f"reads {path}, which appeared while the recording ran and nothing wrote it")
        elif present and made - {file}:
            self.why.setdefault(file, f"reads {path}, which {sorted(made - {file})[0]} created while the recording ran")
        else:
            self.kept[file] |= keys
            self.initial |= keys if CREATED in states.values() else set()
