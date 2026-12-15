"""What one completed system call of an `strace -y` trace did to files: the model of the calls that name a path, take a
descriptor or list a directory (`strace_reads` reads the trace and keeps the processes' state)."""
import os
import posixpath
import re
from collections.abc import Callable
from typing import NamedTuple

CONTENT, LISTING, PROBE, WRITE = "content", "listing", "probe", "write"
# strace's `-e trace=`: the calls that name a path, change the working directory, the descriptors or the process tree,
# list a directory, write through a descriptor, or reach files by a means this parser has no model of (refused)
TRACED = ("%file,%process,getdents64,getdents,fchdir,close,close_range,dup,dup2,dup3,fcntl,fchmod,fchown,ftruncate,"
          "fsetxattr,fremovexattr,fallocate,unshare,setns,io_uring_setup,open_by_handle_at,open_tree,move_mount,chroot")
# a call that succeeded is refused: it reaches files in a way this parser has no model of
REFUSED = frozenset({"io_uring_setup", "open_by_handle_at", "name_to_handle_at", "fanotify_mark", "open_tree",
                     "move_mount", "chroot", "mount", "umount2", "pivot_root", "setns"})
DESCRIPTOR = re.compile(r"(\d+)<(.*)>(\(deleted\))?", re.DOTALL)
ESCAPE = re.compile(rb"\\(x[0-9a-fA-F]{2}|[0-7]{1,3}|.)", re.DOTALL)
CONTROL = {b"n": b"\n", b"t": b"\t", b"r": b"\r", b"a": b"\a", b"b": b"\b", b"f": b"\f", b"v": b"\v"}
DELETED = " (deleted)"
GONE = "(deleted)"        # (strace puts it after the descriptor's `>`)
ABSENT = frozenset({"ENOENT", "ENOTDIR"})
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
# calls that write the file a descriptor holds (index of the descriptor); `utimensat` with no path does too
FD_WRITES = {"fchmod": 0, "fchown": 0, "ftruncate": 0, "fsetxattr": 0, "fremovexattr": 0, "fallocate": 0}
SHEBANGS = 5
ProcPath = Callable[[str], str | None]


class Access(NamedTuple):
    kind: str
    path: str                   # absolute, as the process wrote it (not normalised)
    real: str | None = None     # where the kernel says a descriptor it returned is (the `-y` annotation)
    present: bool = True        # for a probe: whether it can have found the path (it did not fail as absent)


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
            at = text.find(">", at + 1)
            while at >= 0 and (after := text[at + 1:].lstrip()) and after[0] != "," and not after.startswith(GONE):
                at = text.find(">", at + 1)
            if at < 0:
                raise ValueError(f"an unterminated descriptor in {text[:80]!r}")
            at += len(GONE) if text.startswith(GONE, at + 1) else 0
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


def descriptor(argument: str) -> tuple[int | None, str] | None:
    """(descriptor number or None for AT_FDCWD, what it holds) of a descriptor argument (`3</r/a>`), else None."""
    found = DESCRIPTOR.fullmatch(argument)
    if found:
        return int(found.group(1)), decode(found.group(2)) + (DELETED if found.group(3) else "")
    if argument.startswith("AT_FDCWD<") and argument.endswith(">"):
        return None, decode(argument[len("AT_FDCWD<"):-1])
    return None


def held(argument: str, name: str) -> str:
    """The path a descriptor argument holds."""
    found = descriptor(argument)
    path = found[1] if found else ""
    if not path.startswith("/"):
        raise ValueError(f"{name}: the descriptor {argument[:80]!r} holds no path")
    if path.endswith(DELETED):
        raise ValueError(f"{name}: the descriptor {argument[:80]!r} holds a deleted file")
    return path


def location(name: str, arguments: list[str], where: int | None, index: int, cwd: str, proc: ProcPath) -> str | None:
    """The absolute path of a call's path argument (None: not a string, or not a file); an empty one is its
    descriptor's own file."""
    if index >= len(arguments) or not arguments[index].startswith('"'):
        return None
    path = unquote(arguments[index])
    if where is not None and not path.startswith("/"):
        base = held(arguments[where], name)
        path = posixpath.join(base, path) if path else base
    elif not path.startswith("/"):
        path = posixpath.join(cwd, path)
    return proc(path)


def failure(result: str, rest: str) -> str | None:
    """The error name of a failed call, else None."""
    return rest.split()[0] if result.startswith("-") and rest.split() else None


def opened(arguments: list[str], error: str | None, path: str, real: str | None) -> list[Access]:
    flags = next((argument for argument in arguments if argument.startswith(("O_", "{flags="))), "O_RDWR|O_CREAT")
    names = set(re.split(r"[|,}= ]", flags.removeprefix("{flags=")))
    found = [Access(PROBE, path, real, error not in ABSENT)]       # (an open that succeeded found the path)
    if error or "O_TMPFILE" in names:
        return found
    if names & {"O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC"}:
        found.append(Access(WRITE, path, real))
    if not names & {"O_DIRECTORY", "O_PATH", "O_WRONLY"}:
        found.append(Access(CONTENT, path, real))
    return found


def interpreters(path: str, cwd: str) -> list[str]:
    """The interpreters the kernel opened, unseen, to execute the script at ``path`` (its shebang, and theirs)."""
    found = []
    for _ in range(SHEBANGS):
        try:
            with open(path, "rb") as script:
                first = script.readline(256)
        except OSError:
            break
        words = first[2:].split() if first.startswith(b"#!") else []
        if not words:
            break
        path = posixpath.join(cwd, os.fsdecode(words[0]))
        found.append(path)
    return found


def annotation(rest: str) -> str | None:
    """What the descriptor a call returned holds (`= 3</r/a>`, `= 3<pipe:[1]>`), None where it returned none."""
    text = rest.strip()
    gone = DELETED if text.endswith(GONE) else ""
    text = text.removesuffix(GONE)
    return decode(text[1:-1]) + gone if text.startswith("<") and text.endswith(">") else None


def returned(rest: str) -> str | None:
    """The file a call's returned descriptor holds, None for none or for a deleted or no file."""
    path = annotation(rest) or ""
    return path if path.startswith("/") and not path.endswith(DELETED) else None


def fd_path(argument: str, name: str) -> str | None:
    """The file a descriptor holds, None for one that is no file (a pipe, a socket)."""
    found = descriptor(argument)
    if found and not found[1].startswith("/") and ":" in found[1]:
        return None
    return held(argument, name)


def accesses_of(name: str, arguments: list[str], result: str, rest: str, cwd: str, proc: ProcPath) -> list[Access]:
    """The accesses one completed call made. ``proc`` resolves a path through `/proc/self/fd`, `/dev/fd` and the
    like."""
    error = failure(result, rest)
    if name in REFUSED:
        if not error:
            raise ValueError(f"{name} reaches files in a way this parser has no model of")
        return []
    if name in LISTINGS:
        return [] if error else [Access(LISTING, held(arguments[0], name), None)]
    if name in FD_WRITES or (name == "utimensat" and arguments[1] == "NULL"):
        path = None if error else fd_path(arguments[FD_WRITES.get(name, 0)], name)
        return [] if path is None else [Access(WRITE, path)]
    if name not in CALLS and name.endswith(("at", "at2")):
        raise ValueError(f"{name} is not resolved against its directory descriptor")
    real = returned(rest)
    paths = CALLS.get(name) or tuple((STAT, None, at) for at, argument in enumerate(arguments)
                                     if argument.startswith('"'))
    found = []
    for role, where, index in paths:
        if (path := location(name, arguments, where, index, cwd, proc)) is None:
            continue
        if role == OPEN:
            found += opened(arguments, error, path, real)
            continue
        if error or role in (STAT, MODIFY):
            found.append(Access(PROBE, path, None, error not in ABSENT))
        if not error and role != STAT:
            found.append(Access(CONTENT if role == READ else WRITE, path))
        if not error and name.startswith("exec"):
            found.append(Access(PROBE, path))
            found += [Access(kind, program) for program in interpreters(path, cwd) for kind in (CONTENT, PROBE)]
    return found
