"""The file accesses of a process tree, from the `strace -f -ff -y` traces of a run (a file `<prefix>.<pid>` per
process): what every system call that names a path or lists a directory did, which is every access, whatever the program
making it."""
import os
import posixpath
import re
from pathlib import Path
from typing import NamedTuple

CONTENT, LISTING, PROBE, WRITE = "content", "listing", "probe", "write"
# what a probe saw: the path absent, a directory, anything else, or present (its type not seen)
ABSENT, DIR, FILE, PRESENT = "absent", "dir", "file", "present"
TRACED = "%file,%process,getdents64,fchdir"      # strace's `-e trace=`
CALL = re.compile(r"(\w+)\((.*)\)\s+= (-?\d+|\?)(.*)")
DESCRIPTOR = re.compile(r"(?:AT_FDCWD|\d+)<(.*)>")
MODE = re.compile(r"mode=S_IF(\w+)")
ESCAPE = re.compile(rb"\\(x[0-9a-fA-F]{2}|[0-7]{1,3}|.)", re.DOTALL)
CONTROL = {b"n": b"\n", b"t": b"\t", b"r": b"\r", b"a": b"\a", b"b": b"\b", b"f": b"\f", b"v": b"\v"}
SPAWNS = frozenset({"clone", "clone3", "fork", "vfork"})
SPAWNED = re.compile(r"^(?:clone3?|fork|vfork)\(.*\) += (\d+)$", re.MULTILINE)
# roles of a path: opened, executed or read as a link, probed, modified (it must exist), created
OPEN, READ, STAT, MODIFY, CREATE = "open", "read", "stat", "modify", "create"
# system call -> (role, index of its directory descriptor or None, index of its path) per path it names; a call not
# here is taken to probe every string it is given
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
ABSENCES = ("ENOENT", "ENOTDIR")


class Access(NamedTuple):
    kind: str
    path: str       # absolute, as the process wrote it (not normalised)
    state: str      # a probe's outcome; "" for the other kinds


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


def unquote(token: str) -> str:
    body = token[1:token.rindex('"')].encode("utf-8", "surrogateescape")

    def decode(match):
        code = match.group(1)
        if code[:1] == b"x":
            return bytes([int(code[1:], 16)])
        return bytes([int(code, 8)]) if code[:1].isdigit() else CONTROL.get(code, code)
    return os.fsdecode(ESCAPE.sub(decode, body))


def location(arguments: list[str], descriptor: int | None, index: int, cwd: str) -> str | None:
    """The absolute path of a call's path argument (None: not a string, or empty: a descriptor's own file)."""
    if index >= len(arguments) or not arguments[index].startswith('"'):
        return None
    path = unquote(arguments[index])
    if not path or path.startswith("/"):
        return path or None
    held = DESCRIPTOR.fullmatch(arguments[descriptor]) if descriptor is not None else None
    return posixpath.join(held.group(1) if held and held.group(1).startswith("/") else cwd, path)


def failure(result: str, rest: str) -> str | None:
    """The error name of a failed call, else None."""
    return rest.split()[0] if result.startswith("-") and rest.split() else None


def opened(arguments: list[str], error: str | None, path: str) -> list[Access]:
    flags = next((argument for argument in arguments if argument.startswith(("O_", "{flags="))), "O_RDWR|O_CREAT")
    names = set(re.split(r"[|,}= ]", flags.removeprefix("{flags=")))
    writing = bool(names & {"O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND", "O_TMPFILE"})
    if error:
        return [Access(PROBE, path, ABSENT if error in ABSENCES else PRESENT)]
    found = [Access(WRITE, path, "")] if writing else []
    if names & {"O_DIRECTORY", "O_PATH"}:
        found.append(Access(PROBE, path, PRESENT))
    elif "O_WRONLY" not in names:
        found.append(Access(CONTENT, path, ""))
    if {"O_CREAT", "O_EXCL"} <= names:
        found.append(Access(PROBE, path, ABSENT))
    return found


def seen(arguments: list[str], error: str | None, path: str) -> Access:
    """The probe a call made: absent where it failed so, else what its stat structure shows."""
    if error:
        return Access(PROBE, path, ABSENT if error in ABSENCES else PRESENT)
    mode = next((found.group(1) for found in map(MODE.search, arguments) if found), None)
    return Access(PROBE, path, PRESENT if mode is None else DIR if mode == "DIR" else FILE)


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
        found.append(Access(CONTENT, path, ""))
    return found


def accesses_of(name: str, arguments: list[str], result: str, rest: str, cwd: str) -> list[Access]:
    """The accesses one completed call made."""
    error = failure(result, rest)
    if name in LISTINGS:
        held = DESCRIPTOR.fullmatch(arguments[0])
        return [Access(LISTING, held.group(1), "")] if held and not error else []
    paths = CALLS.get(name) or tuple((STAT, None, at) for at, argument in enumerate(arguments)
                                     if argument.startswith('"'))
    found = []
    for role, descriptor, index in paths:
        if (path := location(arguments, descriptor, index, cwd)) is None:
            continue
        if role == OPEN:
            found += opened(arguments, error, path)
            continue
        if error or role in (STAT, MODIFY):
            found.append(seen(arguments, error, path))
        if not error and role != STAT:
            found.append(Access(CONTENT if role == READ else WRITE, path, ""))
        if not error and role == READ and name.startswith("exec"):
            found += interpreters(path, cwd)
    return found


def walk(prefix: str, pid: int, cwd: str, found: set[Access]) -> None:
    """The accesses of the process ``pid`` (traced to ``<prefix>.<pid>``, started in ``cwd``) and of the processes it
    started, in order, into ``found``."""
    trace = Path(f"{prefix}.{pid}")
    if not trace.exists():
        return      # (a process that made no traced call)
    with trace.open(encoding="utf-8", errors="surrogateescape") as lines:
        for line in lines:
            call = CALL.fullmatch(line.rstrip("\n"))
            if call is None:
                if line[:1].isalnum() or "<unfinished" in line:
                    raise ValueError(f"{trace.name}: cannot read the line {line.strip()[:200]!r}")
                continue        # (a signal, an exit)
            name, text, result, rest = call.groups()
            if name in SPAWNS:
                if result.isdigit() and int(result) > 0:
                    walk(prefix, int(result), cwd, found)
                continue
            arguments = split_arguments(text)
            if arguments[0].startswith("AT_FDCWD<"):
                cwd = DESCRIPTOR.fullmatch(arguments[0]).group(1)
            if name == "fchdir":
                held = DESCRIPTOR.fullmatch(arguments[0])
                cwd = held.group(1) if held and result == "0" else cwd
                continue
            found.update(accesses_of(name, arguments, result, rest, cwd))
            if name == "chdir" and result == "0" and (target := location(arguments, None, 0, cwd)):
                cwd = target


def accesses(prefix: str, cwd: str) -> set[Access]:
    """The accesses of the run traced under ``prefix``, whose first process started in ``cwd``."""
    traces = {int(path.suffix[1:]): path for path in Path(prefix).parent.glob(f"{Path(prefix).name}.*")}
    started = {int(pid) for trace in traces.values()
               for pid in SPAWNED.findall(trace.read_text(encoding="utf-8", errors="surrogateescape"))}
    found: set[Access] = set()
    for pid in traces.keys() - started:
        walk(prefix, pid, cwd, found)
    return found
