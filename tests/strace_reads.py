"""The file accesses of a process tree, from the single `strace -f -y` trace of a run (`-o FILE`): what every system
call that names a path or lists a directory did, which is every access, whatever the program making it. A trace the
parser cannot account for exactly (an unparsable line, a call it cannot resolve, one it has no model of) is refused with
a `ValueError`."""
import os
import posixpath
import re
from pathlib import Path
from typing import NamedTuple

from tests.strace_calls import (CONTENT, LISTING, PROBE, TRACED, WRITE, Access, accesses_of,  # noqa: F401 (re-exported)
                                annotation, descriptor, held, location, split_arguments)

LINE = re.compile(r"(\d+) +(.*)", re.DOTALL)
RESUMED = re.compile(r"<\.\.\. (\w+) resumed>(.*)", re.DOTALL)
CALL = re.compile(r"(\w+)\((.*)\)\s+= (-?\d+|\?)(.*)", re.DOTALL)
UNFINISHED = "<unfinished ...>"
COMMAND = ("strace", "-f", "--seccomp-bpf", "-y", "-s", "65535", "-e", f"trace={TRACED}")
SPAWNS = frozenset({"clone", "clone3", "fork", "vfork"})
# a path the kernel reads off the process: `/proc/<pid or self>/fd/N`, `cwd`, `root`, `exe`; `/dev/fd/N`, `/dev/stdin`
PROC = re.compile(r"/proc/(self|thread-self|\d+)/(fd/\d+|cwd|root|exe)(/.*)?")
DEV = re.compile(r"/dev/(fd/\d+|stdin|stdout|stderr)(/.*)?")
STANDARD = {"stdin": "fd/0", "stdout": "fd/1", "stderr": "fd/2"}
UNSHARED = frozenset({"CLONE_FS", "CLONE_FILES"})


class Cwd:
    """A working directory, shared by the processes whose `fs` is shared (threads, `CLONE_FS`)."""

    def __init__(self, path: str):
        self.path = path


class Fds:
    """The files a process's descriptors hold, as the trace's `-y` annotations showed them last; shared by the
    processes whose descriptors are (threads, `CLONE_FILES`)."""

    def __init__(self, paths: dict[int, str]):
        self.paths = paths


class Spawn(NamedTuple):
    """What a spawned child shares with its parent."""
    fs: bool
    files: bool
    thread: bool


def spawn_of(text: str) -> Spawn:
    if "CLONE_NEW" in text:
        raise ValueError(f"a spawn into a new namespace: {text.strip()[:120]!r}")
    thread = "CLONE_THREAD" in text
    return Spawn("CLONE_FS" in text or thread, "CLONE_FILES" in text or thread, thread)


class Process:
    def __init__(self, cwd: Cwd, fds: Fds, tgid: int):
        self.cwd, self.fds, self.tgid = cwd, fds, tgid
        self.pending: str | None = None     # the unfinished call's text so far
        self.spawning: Spawn | None = None  # an unfinished spawn
        self.child: int | None = None       # the pid already seen running as the unfinished spawn's child

    def outcome(self) -> tuple:
        """What the child of the unfinished spawn starts with (equal for two spawns whose children cannot differ)."""
        spawn = self.spawning
        return (id(self.cwd) if spawn.fs else self.cwd.path,
                id(self.fds) if spawn.files else tuple(sorted(self.fds.paths.items())),
                self.tgid if spawn.thread else None)

    def offspring(self, pid: int) -> "Process":
        spawn = self.spawning
        return Process(self.cwd if spawn.fs else Cwd(self.cwd.path),
                       self.fds if spawn.files else Fds(dict(self.fds.paths)), self.tgid if spawn.thread else pid)


class Trace:
    """The processes of a trace, in the order of its lines: each one's working directory, descriptors and unfinished
    call."""

    def __init__(self, cwd: str):
        self.processes: dict[int, Process] = {}
        self.cwd, self.root, self.exited = cwd, None, False
        self.programs: dict[int, str] = {}      # the executable each process (thread group) runs
        self.found: set[Access] = set()

    def known(self, pid: int) -> Process:
        """The process a line is of; the child of the one spawn that is running when it is first seen, else the
        trace's first process."""
        if pid in self.processes:
            return self.processes[pid]
        if self.root is None:
            self.root = pid
            self.processes[pid] = Process(Cwd(self.cwd), Fds({}), pid)
            return self.processes[pid]
        parents = [process for process in self.processes.values() if process.spawning is not None
                   and process.child is None]
        if len({parent.outcome() for parent in parents}) != 1:
            raise ValueError(f"process {pid} appears with {len(parents)} spawns in progress")
        parents[0].child = pid
        self.processes[pid] = parents[0].offspring(pid)
        return self.processes[pid]

    def spawned(self, process: Process, child: int) -> None:
        """A spawn returned ``child``: a process this trace has not shown yet starts as its parent's child."""
        if process.child is None:
            if child in self.processes:
                raise ValueError(f"a spawn returned {child}, which is still running")
            self.processes[child] = process.offspring(child)
        elif process.child != child:
            raise ValueError(f"a spawn returned {child}, but process {process.child} ran as its child")
        process.spawning = process.child = None

    def resolve(self, process: Process, path: str, link: bool) -> str | None:
        """``path`` with the files the kernel reads off a process in it (None: not a file)."""
        found, rest = PROC.fullmatch(path), ""
        if found:
            who, what, rest = found.group(1), found.group(2), found.group(3) or ""
        elif found := DEV.fullmatch(path):
            who, what, rest = "self", STANDARD.get(found.group(1), found.group(1)), found.group(2) or ""
        else:
            return path
        target = process if who in ("self", "thread-self") else self.processes.get(int(who))
        if target is None:
            raise ValueError(f"{path}: the trace shows no process {who}")
        if what == "cwd":
            base = target.cwd.path
        elif what == "root":
            base = "/"
        elif what == "exe":
            base = self.programs.get(target.tgid)
        else:
            base = target.fds.paths.get(int(what[3:]))
        if base is None:
            raise ValueError(f"{path}: the trace shows no such descriptor or program")
        if link and not rest or not base.startswith("/"):
            return None     # (reading the link reveals the path, not the file; a pipe or socket is no file)
        return posixpath.join(base, rest[1:]) if rest else base

    def remember(self, process: Process, name: str, arguments: list[str], result: str, rest: str) -> None:
        """What a call's descriptors show of the process: its files, and its working directory."""
        for argument in arguments:
            if found := descriptor(argument):
                if found[0] is None:
                    process.cwd.path = found[1] if found[1].startswith("/") else process.cwd.path
                else:
                    process.fds.paths[found[0]] = found[1]
        if result.isdigit() and (path := annotation(rest)) is not None:
            process.fds.paths[int(result)] = path
        if name == "close" and result == "0" and (closed := descriptor(arguments[0])):
            process.fds.paths.pop(closed[0], None)
        elif name == "close_range":
            low, high = int(arguments[0]), int(arguments[1]) if arguments[1].isdigit() else 1 << 32
            process.fds.paths = {fd: path for fd, path in process.fds.paths.items() if not low <= fd <= high}

    def call(self, process: Process, text: str) -> None:
        match = CALL.fullmatch(text)
        if match is None:
            raise ValueError(f"cannot read the call {text.strip()[:200]!r}")
        name, inner, result, rest = match.groups()
        if name in SPAWNS:
            process.spawning = spawn_of(text) if process.spawning is None else process.spawning
            if result.isdigit() and int(result) > 0:
                self.spawned(process, int(result))
            else:
                process.spawning = process.child = None
            return
        if result == "?":
            return      # (a call that did not return: the process ended or was interrupted)
        arguments = split_arguments(inner)
        succeeded = not result.startswith("-")
        self.remember(process, name, arguments, result, rest)
        if name == "fchdir":
            process.cwd.path = held(arguments[0], name) if succeeded else process.cwd.path
            return
        if name == "unshare" and succeeded:
            self.unshare(process, inner)
        found = accesses_of(name, arguments, result, rest, process.cwd.path,
                            lambda path: self.resolve(process, path, name.startswith("readlink")))
        self.found.update(found)
        if name == "chdir" and succeeded and (path := location(name, arguments, None, 0, process.cwd.path,
                                                                lambda path: self.resolve(process, path, False))):
            process.cwd.path = os.path.realpath(path)
        if name.startswith("exec") and succeeded:
            process.fds.paths.clear()       # (which descriptors survive is not shown)
            self.programs[process.tgid] = os.path.realpath([access.path for access in found
                                                             if access.kind == CONTENT][-1])

    @staticmethod
    def unshare(process: Process, flags: str) -> None:
        """What `unshare` gives the process of its own."""
        named = set(flags.split("|"))
        if named - UNSHARED:
            raise ValueError(f"unshare({flags}) changes more than the working directory and descriptors")
        if "CLONE_FS" in named:
            process.cwd = Cwd(process.cwd.path)
        if "CLONE_FILES" in named:
            process.fds = Fds(dict(process.fds.paths))

    def line(self, line: str) -> None:
        match = LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"cannot read the line {line.strip()[:200]!r}")
        pid, body = int(match.group(1)), match.group(2)
        if body.startswith("+++"):
            self.processes.pop(pid, None)
            self.exited |= pid == self.root
            return
        if body.startswith("---"):
            return      # (a signal)
        if "<pid changed to" in body:
            raise ValueError(f"process {pid} executed a program from a thread other than its process's first")
        process = self.known(pid)
        if resumed := RESUMED.fullmatch(body):
            if process.pending is None:
                raise ValueError(f"process {pid} resumed a call it had not started")
            text, process.pending = process.pending + resumed.group(2), None
        elif body.endswith(UNFINISHED):
            process.pending = body[:-len(UNFINISHED)]
            if process.pending.partition("(")[0] in SPAWNS:
                process.spawning = spawn_of(process.pending)
            return
        else:
            text = body
        self.call(process, text)


def accesses(trace: Path, cwd: str) -> set[Access]:
    """The accesses of the run traced to ``trace`` (`strace -f -y -o`), whose first process started in ``cwd``."""
    if not trace.exists():
        raise ValueError("no trace was written")
    run = Trace(cwd)
    text = trace.read_text(encoding="utf-8", errors="surrogateescape")
    if not text.endswith("\n"):
        raise ValueError("the trace ends before its first process did")
    for line in text.split("\n")[:-1]:
        run.line(line)
    if not run.exited:
        raise ValueError("the trace ends before its first process did")
    return run.found
