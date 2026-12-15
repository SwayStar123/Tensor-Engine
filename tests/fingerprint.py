"""What a kind of access of a path revealed, as a digest of the disk: what the recording stores and
`tools/affected.py` recomputes. `c` content (type, size, SHA-1 of the bytes, the target of a link; the mode is the
probe's, which every read and exec makes too), `p` probe (`lstat`: type and link target; `stat`: existence, type, mode,
size of a file), `l` listing (the entry names and types, bytecode's directory left out), `a` ancestor (type and link
target)."""
import hashlib
import os
import stat

PYCACHE = "__pycache__"
CONTENT, PROBE, LISTING, ANCESTOR = "c", "p", "l", "a"


def type_of(mode: int) -> str:
    return "d" if stat.S_ISDIR(mode) else "l" if stat.S_ISLNK(mode) else "f" if stat.S_ISREG(mode) else "o"


def entry_type(entry: os.DirEntry) -> str:
    return "l" if entry.is_symlink() else "d" if entry.is_dir(follow_symlinks=False) else (
        "f" if entry.is_file(follow_symlinks=False) else "o")


def status(path: str, follow: bool):
    """The `stat` of ``path``: None where it does not exist, the errno where it cannot be read."""
    try:
        return (os.stat if follow else os.lstat)(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as error:
        return error.errno


def named(entries) -> list[tuple[str, str]]:
    """The sorted (name, type) of directory entries, bytecode's `__pycache__` excepted."""
    return sorted((entry.name, entry_type(entry)) for entry in entries if entry.name != PYCACHE)


def listing(path: str):
    """The entries of directory ``path`` as `named` has them; None where it is not one, the errno where it cannot be
    read."""
    try:
        with os.scandir(path) as entries:
            return named(entries)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as error:
        return error.errno


def target(path: str):
    try:
        return os.readlink(path)
    except OSError:
        return None


def sha1(path: str):
    digest = hashlib.sha1()
    try:
        with open(path, "rb") as file:
            while block := file.read(1 << 20):
                digest.update(block)
    except OSError as error:
        return error.errno
    return digest.hexdigest()


def shown(found):
    """A `status` as its type letter (None and an errno stay)."""
    return type_of(found.st_mode) if isinstance(found, os.stat_result) else found


def facts(kind: str, path: str) -> tuple:
    """What an access of ``kind`` to the absolute ``path`` sees (a directory's size is the file system's, not shown)."""
    if kind == LISTING:
        return (listing(path),)
    link, followed = status(path, False), status(path, True)
    if kind == ANCESTOR:
        return shown(link), target(path)
    if not isinstance(followed, os.stat_result):
        return shown(link), followed
    mode, size = stat.S_IMODE(followed.st_mode), None if stat.S_ISDIR(followed.st_mode) else followed.st_size
    if kind == PROBE:
        return shown(link), target(path), shown(followed), mode, size
    return shown(followed), size, sha1(path) if stat.S_ISREG(followed.st_mode) else None, target(path)


def digest(found: tuple) -> str:
    return hashlib.sha1(repr(found).encode("utf-8", "surrogateescape")).hexdigest()[:16]


def fingerprint(kind: str, path: str) -> str:
    return digest(facts(kind, path))


def absent(kind: str) -> str:
    """The fingerprint of a path that does not exist."""
    return digest((None,) if kind == LISTING else (None, None))
