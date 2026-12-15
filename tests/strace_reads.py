"""The file accesses of a process tree, from the single `strace -f -y` trace of a run (`-o FILE`): what every system
call that names a path or lists a directory did, which is every access, whatever the program making it. A trace the
parser cannot account for exactly (an unparsable line, a call it cannot resolve, one it has no model of) is refused with
a `ValueError`."""
import os
import posixpath
import re
from pathlib import Path
from typing import NamedTuple

CONTENT, LISTING, PROBE, WRITE = "content", "listing", "probe", "write"
# strace's `-e trace=`: the calls that name a path, change the working directory or the process tree, list a directory,
# or reach files by a means this parser has no model of (those are refused)
TRACED = "%file,%process,getdents64,getdents,fchdir,unshare,io_uring_setup,open_by_handle_at,open_tree,chroot"
REFUSED = frozenset({"io_uring_setup", "open_by_handle_at", "name_to_handle_at", "fanotify_mark", "open_tree",
                     "chroot"})
LINE = re.compile(r"(\d+) +(.*)", re.DOTALL)
RESUMED = re.compile(r"<\.\.\. (\w+) resumed>(.*)", re.DOTALL)
CALL = re.compile(r"(\w+)\((.*)\)\s+= (-?\d+|\?)(.*)", re.DOTALL)
UNFINISHED = "<unfinished ...>"
DESCRIPTOR = re.compile(r"(?:AT_FDCWD|\d+)<(.*)>", re.DOTALL)
ESCAPE = re.compile(rb"\\(x[0-9a-fA-F]{2}|[0-7]{1,3}|.)", re.DOTALL)
CONTROL = {b"n": b"\n", b"t": b"\t", b"r": b"\r", b"a": b"\a", b"b": b"\b", b"f": b"\f", b"v": b"\v"}
SPAWNS = frozenset({"clone", "clone3", "fork", "vfork"})
# roles of a path: opened, executed or read as a link, probed, modified (it must exist), created
OPEN, READ, STAT, MODIFY, CREATE = "open", "read", "stat", "modify", "create"
# system call -> (role, index of its directory descriptor or None, index of its path) per path it names; a call not
# here is taken to probe every string it is given (and is refused when it takes a directory descriptor: its name ends
# in "at" or "at2")
CALLS = {
    "open": ((OPEN, None, 0),), "openat": ((OPEN, 0, 1),), "openat2": ((OPEN, 0, 1),), "creat": ((CREATE, None, 0),),
    "execve": ((READ, None, 0),), "execveat": ((READ, 0, 1),),
    "readlink": ((READ, None, 0),), "readlinkat": ((READ, 0, 1),),
    **{name: ((STAT, None, 0),) for name in (
        "stat", "lstat", "stat64", "lstat64", "oldstat", "oldlstat", "access", "statfs", "statfs64", "chdir",
        "getxattr", "lgetxattr", "listxattr", "llistxattr")},
    **{name: ((STAT, 0, 1),) for name in ("newfstatat", "fstatat64", "statx", "faccessat", "faccessat2")},
    **{name: ((CREATE, None, 0),) for name in ("mkdir", "mknod")},
    **{name: ((CREATE, 0, 1),) for name in ("mkdirat", "mknodat")},
    "symlink": ((CREATE, None, 1),), "symlinkat": ((CREATE, 1, 2),),
    "link": ((MODIFY, None, 0), (CREATE, None, 1)), "linkat": ((MODIFY, 0, 1), (CREATE, 2, 3)),
    "rename": ((MODIFY, None, 0), (CREATE, None, 1)),
    "renameat": ((MODIFY, 0, 1), (CREATE, 2, 3)), "renameat2": ((MODIFY, 0, 1), (CREATE, 2, 3)),
    **{name: ((MODIFY, None, 0),) for name in (
        "unlink", "rmdir", "truncate", "truncate64", "chmod", "chown", "lchown", "utime", "utimes", "setxattr",
        "lsetxattr", "removexattr", "lremovexattr")},
    **{name: ((MODIFY, 0, 1),) for name in ("unlinkat", "fchmodat", "fchmodat2", "fchownat", "utimensat", "futimesat")},
}
LISTINGS = frozenset({"getdents64", "getdents"})


class Access(NamedTuple):
    kind: str
    path: str       # absolute, as the process wrote it (not normalised)


class Cwd:
    """A working directory, shared by the processes whose `fs` is shared (threads, `CLONE_FS`)."""

    def __init__(self, path: str):
        self.path = path


class Process:
    def __init__(self, cwd: Cwd):
        self.cwd = cwd
        self.pending: str | None = None     # the unfinished call's text so far
        self.spawning: bool | None = None   # an unfinished spawn: whether its child shares the working directory
        self.child: int | None = None       # the pid already seen running as the unfinished spawn's child


def split_arguments(text: str) -> list[str]:
    """The top-level arguments of a call (a descriptor's path, a string, a struct or an array each whole)."""
    arguments, start, depth, at = [], 0, 0, 0
    while at < len(text):
        char = text[at]
        if char == '"':
            at += 1
            while text[at] != '"':
                at += 2 if text[at] == "\\" else 1
        elif char == "<" and depth == 0:
            at = text.find(">", at)
            while at + 1 < len(text) and text[at + 1] != ",":
                at = text.find(">", at + 1)
        elif char in "{[(":
            depth += 1
        elif char in "}])":
            depth -= 1
        elif char == "," and depth == 0:
            arguments.append(text[start:at].strip())
            start = at + 1
        at += 1
    return [*arguments, text[start:].strip()]


def decode(text: str) -> str:
    """A string as strace escapes it (string arguments and descriptor paths)."""
    def unescape(match):
        code = match.group(1)
        if code[:1] == b"x":
            return bytes([int(code[1:], 16)])
        return bytes([int(code, 8)]) if code[:1].isdigit() else CONTROL.get(code, code)
    return os.fsdecode(ESCAPE.sub(unescape, text.encode("utf-8", "surrogateescape")))


def unquote(token: str) -> str:
    return decode(token[1:token.rindex('"')])


def held(argument: str, name: str) -> str:
    """The path a descriptor argument (`3</r/a>`, `AT_FDCWD</r>`) holds."""
    found = DESCRIPTOR.fullmatch(argument)
    path = decode(found.group(1)) if found else ""
    if not path.startswith("/"):
        raise ValueError(f"{name}: the descriptor {argument[:80]!r} holds no path")
    return path


def location(name: str, arguments: list[str], descriptor: int | None, index: int, cwd: str) -> str | None:
    """The absolute path of a call's path argument (None: not a string); an empty one is its descriptor's own file."""
    if index >= len(arguments) or not arguments[index].startswith('"'):
        return None
    path = unquote(arguments[index])
    if path.startswith("/"):
        return path
    if descriptor is None:
        return posixpath.join(cwd, path)
    base = held(arguments[descriptor], name)
    return posixpath.join(base, path) if path else base


def failure(result: str, rest: str) -> str | None:
    """The error name of a failed call, else None."""
    return rest.split()[0] if result.startswith("-") and rest.split() else None


def opened(arguments: list[str], error: str | None, path: str) -> list[Access]:
    flags = next((argument for argument in arguments if argument.startswith(("O_", "{flags="))), "O_RDWR|O_CREAT")
    names = set(re.split(r"[|,}= ]", flags.removeprefix("{flags=")))
    found = [Access(PROBE, path)]       # (an open that succeeded found the path)
    if error or "O_TMPFILE" in names:
        return found
    if names & {"O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC"}:
        found.append(Access(WRITE, path))
    if not names & {"O_DIRECTORY", "O_PATH", "O_WRONLY"}:
        found.append(Access(CONTENT, path))
    return found


def interpreters(path: str, cwd: str) -> list[Access]:
    """The interpreters the kernel opened, unseen, to execute the script at ``path`` (its shebang, and theirs)."""
    found = []
    for _ in range(5):
        try:
            with open(path, "rb") as script:
                first = script.readline(256)
        except OSError:
            break
        words = first[2:].split() if first.startswith(b"#!") else []
        if not words:
            break
        path = posixpath.join(cwd, os.fsdecode(words[0]))
        found.append(Access(CONTENT, path))
    return found


def accesses_of(name: str, arguments: list[str], result: str, rest: str, cwd: str) -> list[Access]:
    """The accesses one completed call made."""
    if name in REFUSED:
        raise ValueError(f"{name} reaches files in a way this parser has no model of")
    error = failure(result, rest)
    if name in LISTINGS:
        return [] if error else [Access(LISTING, held(arguments[0], name))]
    if name not in CALLS and name.endswith(("at", "at2")):
        raise ValueError(f"{name} is not resolved against its directory descriptor")
    paths = CALLS.get(name) or tuple((STAT, None, at) for at, argument in enumerate(arguments)
                                     if argument.startswith('"'))
    found = []
    for role, descriptor, index in paths:
        if (path := location(name, arguments, descriptor, index, cwd)) is None:
            continue
        if role == OPEN:
            found += opened(arguments, error, path)
            continue
        if error or role in (STAT, MODIFY):
            found.append(Access(PROBE, path))
        if not error and role != STAT:
            found.append(Access(CONTENT if role == READ else WRITE, path))
        if not error and name.startswith("exec"):
            found += interpreters(path, cwd)
    return found


def shares(text: str) -> bool:
    """Whether a spawn's flags give the child its parent's working directory (threads and `CLONE_FS`)."""
    return "CLONE_FS" in text or "CLONE_THREAD" in text


class Trace:
    """The processes of a trace, in the order of its lines: each one's working directory and its unfinished call."""

    def __init__(self, cwd: str):
        self.processes: dict[int, Process] = {}
        self.cwd, self.root, self.exited = cwd, None, False
        self.found: set[Access] = set()

    def known(self, pid: int) -> Process:
        """The process a line is of; the child of the one spawn that is running when it is first seen, else the
        trace's first process."""
        if pid in self.processes:
            return self.processes[pid]
        if self.root is None:
            self.root = pid
            self.processes[pid] = Process(Cwd(self.cwd))
            return self.processes[pid]
        parents = [process for process in self.processes.values() if process.spawning is not None
                   and process.child is None]
        outcomes = {(id(parent.cwd), None) if parent.spawning else (None, parent.cwd.path) for parent in parents}
        if len(outcomes) != 1:
            raise ValueError(f"process {pid} appears with {len(parents)} spawns in progress")
        parent = parents[0]
        parent.child = pid
        self.processes[pid] = Process(parent.cwd if parent.spawning else Cwd(parent.cwd.path))
        return self.processes[pid]

    def spawned(self, process: Process, child: int) -> None:
        """A spawn returned ``child``: a process this trace has not shown yet starts in its parent's directory."""
        if process.child is None:
            self.processes[child] = Process(process.cwd if process.spawning else Cwd(process.cwd.path))
        elif process.child != child:
            raise ValueError(f"a spawn returned {child}, but process {process.child} ran as its child")
        process.spawning = process.child = None

    def call(self, process: Process, text: str) -> None:
        match = CALL.fullmatch(text)
        if match is None:
            raise ValueError(f"cannot read the call {text.strip()[:200]!r}")
        name, inner, result, rest = match.groups()
        if name in SPAWNS:
            process.spawning = shares(text) if process.spawning is None else process.spawning
            if result.isdigit() and int(result) > 0:
                self.spawned(process, int(result))
            else:
                process.spawning = process.child = None
            return
        if result == "?":
            return      # (a call that did not return: the process ended or was interrupted)
        arguments = split_arguments(inner)
        succeeded = not result.startswith("-")
        if name == "fchdir":
            process.cwd.path = held(arguments[0], name) if succeeded else process.cwd.path
            return
        if name == "unshare" and succeeded and "CLONE_FS" in inner:
            process.cwd = Cwd(process.cwd.path)
        self.found.update(accesses_of(name, arguments, result, rest, process.cwd.path))
        if name == "chdir" and succeeded:
            process.cwd.path = location(name, arguments, None, 0, process.cwd.path)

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
        process = self.known(pid)
        if resumed := RESUMED.fullmatch(body):
            if process.pending is None:
                raise ValueError(f"process {pid} resumed a call it had not started")
            text, process.pending = process.pending + resumed.group(2), None
        elif body.endswith(UNFINISHED):
            process.pending = body[:-len(UNFINISHED)]
            if process.pending.partition("(")[0] in SPAWNS:
                process.spawning = shares(process.pending)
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
    for line in text.splitlines():
        run.line(line)
    if not run.exited or not text.endswith("\n"):
        raise ValueError("the trace ends before its first process did")
    return run.found
