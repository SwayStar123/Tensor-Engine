"""What a running test depends on, recorded while it runs (`tests.result_cache` reuses a pass only if all of it is
unchanged).

A record is a set of pieces (`tests.source_index`), each with its content hash:
  * every unit whose code ran (``sys.monitoring``; a location is disabled after its first hit and re-armed when a frame
    opens), the module-level names it can look up, followed through imports, and every touched module's import-time
    part whole (all its bindings and unbound statements, its packages' too);
  * files read, stat'ed or listed in the repository, environment variables read (an audit hook; os.stat and
    os.environ wrapped);
  * what other frames left behind and this one read, as that frame's pieces: a module's import, a fixture's setup, the
    configure and collection hooks, an `functools.lru_cache` entry or `functools.cached_property` it read, a module
    global or fixture value (`_fingerprint`, four levels deep) changed in an earlier frame, a file or variable an
    earlier frame wrote.
What cannot be recorded makes the test untrackable (a flag): a subprocess (unless declared, `declared`), the network,
the clock or a file time read by repository code, an unseeded random source, a file outside the repository and the
installed system that no frame of this process wrote. A frame's flags reach every frame that reads what it left.
"""
import _posixsubprocess
import atexit
import collections
import contextlib
import decimal
import dis
import enum
import fractions
import functools
import hashlib
import importlib
import importlib.util
import hmac
import itertools
import os
import random
import site
import sys
import threading
import time
import weakref
from pathlib import Path
import types
from types import ModuleType

from tests import source_index

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("RESULT_CACHE_ROOT") or HERE.parent).resolve()     # another root: the plugin's own tests
PREFIX = str(REPO) + os.sep
SKIP_PARTS = ("__pycache__", ".pytest_cache", ".git")
OWN_FILES = frozenset(str(HERE / name) for name in ("result_blob.py", "result_cache.py", "result_record.py", "source_index.py"))
OWN = frozenset(Path(path).relative_to(REPO).as_posix() for path in OWN_FILES
                if Path(path).is_relative_to(REPO))     # keyed as the environment, never as a piece
EARLY = frozenset({"tests/__init__.py"})    # imported before recording can begin (it imports pytest only)
TOOL = 3
EVENTS = sys.monitoring.events
DISABLE = sys.monitoring.DISABLE
SIZED = 4096
IMMUTABLE = (str, bytes, int, float, complex, bool, type(None), range, fractions.Fraction, decimal.Decimal, type(...),
             enum.Enum)
DEPTH = 4
NODES = 20000      # values one fingerprint visits
ARRAY_BYTES = 1 << 20
CONTAINERS = (bytearray, dict, list, set, collections.deque, weakref.WeakKeyDictionary, weakref.WeakValueDictionary)
SPAWNS = {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
          "pty.spawn"}
NETWORK = {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.sendmsg"}
WATCHED = {"os.listdir", "os.scandir", "os.rename", "import", *SPAWNS, *NETWORK}
UNTRACKED_ENVIRONMENT = ("PYTEST_", "PY_COLORS", "RESULT_CACHE_")    # set per worker and test by pytest, xdist, this
SHELL_VARIABLES = {"_", "OLDPWD", "PWD", "SHLVL"}         # the shell's bookkeeping (the working directory is a setting)
DIGEST_KEY = os.environ.get("R2_SECRET_ACCESS_KEY", "result cache").encode()    # whoever reads the store has it
CLOCKS = ("time", "time_ns", "perf_counter", "perf_counter_ns", "monotonic", "monotonic_ns")
LOCAL_CLOCKS = {"localtime": 0, "gmtime": 0, "ctime": 0, "asctime": 0, "strftime": 1}   # read the clock without a time
SYSTEM = tuple({os.path.join(root, "") for root in (sys.prefix, sys.base_prefix, sys.exec_prefix, *site.getsitepackages(),
                                                    site.getusersitepackages())} | {"/usr/", "/proc/", "/sys/", "/dev/",
                                                                                  "/etc/", "/lib/", "/lib64/"})
WRITE = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def relative(path) -> str | None:
    """The repository-relative POSIX path of ``path``, None outside it (or in a cache directory)."""
    try:
        text = os.fsdecode(path)
    except TypeError:
        return None
    if not os.path.isabs(text):
        return _relative(text)
    if text not in _RELATIVE:
        _RELATIVE[text] = _relative(text)
    return _RELATIVE[text]


_RELATIVE: dict[str, str | None] = {}     # absolute paths only: a relative one depends on the working directory


def _relative(text: str) -> str | None:
    text = os.path.abspath(text)
    if not text.startswith(PREFIX):
        return None
    rel = text[len(PREFIX):].replace(os.sep, "/")
    return None if any(part in SKIP_PARTS for part in rel.split("/")) else rel


def file_digest(rel: str) -> str:
    path = REPO / rel
    try:
        found = os.stat(path)
    except OSError:
        return "absent"
    if not os.path.isfile(path):
        return "dir"
    key = (rel, found.st_mtime_ns, found.st_size)
    if key not in _FILES:
        try:
            _FILES[key] = hashlib.sha256(path.read_bytes()).hexdigest()[:20]
        except OSError:
            return "absent"
    return _FILES[key]


_FILES: dict[tuple, str] = {}     # (file, mtime, size) -> its hash


def stat_digest(rel: str) -> str:
    try:
        found = os.stat(REPO / rel)
    except OSError:
        return "absent"
    return "dir" if os.path.isdir(REPO / rel) else f"file {found.st_mode:o} {file_digest(rel)}"   # content: caches


def listing_digest(rel: str) -> str:
    try:
        names = sorted(n for n in os.listdir(REPO / rel) if n not in SKIP_PARTS)  # test-select: hashed, not loaded
    except OSError:
        return "absent"
    return source_index.digest("\0".join(names))


def environment_digest(name: str) -> str:
    """The keyed hash of environment variable ``name`` ("*": the whole environment but the run's own and the shell's
    variables). Keyed (`DIGEST_KEY`), so a stored digest of a credential cannot be checked against guesses."""
    if name == "*":
        return source_index.digest(repr(sorted((k, environment_digest(k)) for k in os.environ
                                               if tracked_variable(k))))
    value = os.environ.get(name)
    return "absent" if value is None else hmac.new(DIGEST_KEY, value.encode(), "sha256").hexdigest()[:20]


def tracked_variable(name) -> bool:
    return isinstance(name, str) and not name.startswith(UNTRACKED_ENVIRONMENT) and name not in SHELL_VARIABLES


INPUTS = {"f": file_digest, "s": stat_digest, "d": listing_digest, "v": environment_digest}  # read, not run


def module_file(name: str) -> str | None:
    """The repository file of module ``name``, None outside the repository."""
    base = REPO.joinpath(*name.split("."))
    for path in (base.with_suffix(".py"), base / "__init__.py"):
        if path.is_file() and relative(path):
            return relative(path)
    return None


class Record:
    """What one frame (a test, a fixture's setup, a module's import, a collection) ran, read and linked to."""
    __slots__ = ("codes", "reads", "environment", "flags", "links", "fills", "watching", "closure",
                 "__weakref__")

    def __init__(self):
        self.codes = set()
        self.reads = {}         # ("f" | "s" | "d", relative path) -> its hash when first read, stat'ed or listed
        self.environment = {}   # environment variable read -> its hash when read (None: a frame wrote it)
        self.flags = set()
        self.links = set()      # records it depends on, flags included (fixtures, imports, collections, module state)
        self.fills = set()      # cache fills and hand-offs it read (`Fills`): their records' pieces and flags
        self.watching = set()   # the fixtures whose values it read (changes earlier frames made to them)
        self.closure = None     # (bits, flags) once closed


class Pieces:
    """The process's numbering of pieces, each with its hash when first seen, and their static closures."""

    def __init__(self):
        self.ids: dict[tuple, int] = {}
        self.keys: list[tuple] = []
        self.hashes: list[str] = []
        self.indexes: dict[str, source_index.Index | None] = {}
        self.modules: dict[str, str | None] = {}
        self.touch_bits: dict[int, str] = {}    # bit of a module's ("e", file) piece -> the file
        self.touch_mask = 0
        self.static: dict[tuple, int] = {}
        self.steps: dict[tuple, set[tuple]] = {}

    def index(self, rel: str):
        if rel not in self.indexes:
            try:
                self.indexes[rel] = source_index.index(REPO / rel, REPO)
            except (OSError, SyntaxError, ValueError):
                self.indexes[rel] = None
        return self.indexes[rel]

    def file_of(self, module: str):
        if module not in self.modules:
            self.modules[module] = module_file(module)
        return self.modules[module]

    def bit(self, key: tuple) -> int:
        found = self.ids.get(key)
        if found is None:
            found = self.ids[key] = len(self.keys)
            self.keys.append(key)
            self.hashes.append(key[2] if key[0] in INPUTS else self.current(key))  # an input: as it was read
            if key[0] == "e":
                self.touch_bits[found] = key[1]
                self.touch_mask |= 1 << found
        return found

    def current(self, key: tuple) -> str:
        """The piece's hash in the working tree now ("absent" when it is gone)."""
        kind, rel = key[0], key[1]
        if kind in INPUTS:
            return INPUTS[kind](rel)
        found = self.index(rel)
        if found is None:
            return "absent"
        piece = (found.effects if kind == "e" else found.units.get(key[2]) if kind == "u"
                 else found.bindings.get(key[2]))
        return piece.hash if piece is not None else "absent"

    def successors(self, key: tuple) -> set[tuple]:
        """The pieces a piece can reach in one step: its module's effects, its enclosing statement, the names it uses."""
        if key not in self.steps:
            self.steps[key] = self._successors(key)
        return self.steps[key]

    def _successors(self, key: tuple) -> set[tuple]:
        kind, rel = key[0], key[1]
        found = self.index(rel) if kind in "ube" else None
        if found is None:
            return set()
        out = {("e", rel)}
        if kind == "u":
            piece = found.units.get(key[2])
            out |= {("b", rel, name) for name in found.enclosing.get(key[2], ())}
            for target in found.local_imports.get(key[2], ()) if piece is not None else ():   # imports inside it
                self._follow(target, piece.names, out, set())
        elif kind == "e":       # a touched module: its whole import-time part, and its packages' (they ran first)
            piece = found.effects
            out |= {("b", rel, name) for name in found.bindings}
            parts = rel.split("/")[:-1] if not rel.endswith("__init__.py") else rel.split("/")[:-2]
            out |= {("e", init) for depth in range(1, len(parts) + 1)
                    if (init := "/".join(parts[:depth]) + "/__init__.py") != rel and (REPO / init).is_file()}
        else:
            piece = found.bindings.get(key[2])
        if piece is not None:
            self._resolve(rel, found, piece.names, out, set())
        return out

    def _resolve(self, rel, found, names, out, seen):
        """Add to ``out`` the pieces ``names`` reach in module ``rel``: its bindings of them, followed through imports."""
        if rel in seen:
            return
        seen.add(rel)
        out.add(("e", rel))
        if "__getattr__" in found.bindings:
            out.add(("b", rel, "__getattr__"))
        for name in names & found.bindings.keys():
            out.add(("b", rel, name))
            for target in found.imports.get(name, ()):
                self._follow(target, names, out, seen)
        for base in found.star:
            self._follow(("module", base), names, out, seen)
        package = found.module
        for name in names:      # a submodule reached as an attribute of its package
            sub = self.file_of(f"{package}.{name}") if rel.endswith("__init__.py") else None
            if sub:
                self._follow(("module", f"{package}.{name}"), names, out, seen)

    def _follow(self, target, names, out, seen):
        module = target[1] if target[0] == "module" else f"{target[1]}.{target[2]}"
        rel = self.file_of(module)
        if rel is None and target[0] == "from":
            rel = self.file_of(target[1])
            names = names | {target[2]}
        if rel is not None and (found := self.index(rel)) is not None:
            self._resolve(rel, found, names, out, seen)

    def closure(self, roots) -> int:
        """The bits of every piece the ``roots`` reach (memoised per root: Tarjan's components over the static graph)."""
        bits = 0
        for root in roots:
            if root not in self.static:
                self._components(root)
            bits |= self.static[root]
        return bits

    def _components(self, root):
        index, low, stack, on_stack, work = {}, {}, [], set(), [(root, None)]
        successors = {}
        while work:
            node, parent = work[-1]
            if node not in index:
                index[node] = low[node] = len(index)
                stack.append(node)
                on_stack.add(node)
                successors[node] = iter(self.successors(node))
            advanced = False
            for nxt in successors[node]:
                if nxt in self.static:
                    continue
                if nxt not in index:
                    work.append((nxt, node))
                    advanced = True
                    break
                if nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
            if advanced:
                continue
            work.pop()
            if parent is not None:
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                members = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    members.append(member)
                    if member == node:
                        break
                bits = 0
                for member in members:
                    bits |= 1 << self.bit(member)
                    for nxt in self.successors(member):
                        if nxt in self.static:
                            bits |= self.static[nxt]
                for member in members:
                    self.static[member] = bits


class Recorder:
    """Records the frames of this process (installed once, before any repository module is imported)."""

    def __init__(self):
        self.pieces = Pieces()
        self.stack: list[Record] = []
        self.importing: list[tuple[dict, Record]] = []     # (module globals, record) of the imports in progress
        self.imports: dict[str, Record] = {}            # module file -> the record of its import
        self.property_fills: dict[tuple[int, str], Fills] = {}
        self.state: dict[tuple[str, str], tuple[int, int]] = {}    # (module file, global) -> (id, size)
        self.owners: dict[int, set[str]] = {}       # id of a tracked object -> the modules (or fixtures) holding it
        self.watched: dict[str, object] = {}        # a higher-scope fixture -> its value
        self.folded: dict[int, list] = {}   # id of a fillers group -> [count folded, bits, flags, the group, folding]
        self.module_fills: dict[str, dict[int, Record]] = {}     # module file -> the frames that changed its state
        self.namespaces: dict[str, dict] = {}
        self.module_count = 0
        self.declared = 0
        self.reaching: set[str] = set()     # modules code that ran since the last settle can reach
        self.held: dict[str, tuple[int, set[str]]] = {}
        self.settled = False    # no repository code has run since the last frame closed (events re-armed then)
        self.local = threading.local()      # per thread: its quiet (recorder's own) work
        self.stopped = False
        self.base: Record | None = None     # the first frame below the tests: configure and collection hooks
        self.written: dict[str, Record] = {}    # a file outside the repository -> the frame that wrote it
        self.env_writers: dict[str, Record] = {}    # an environment variable -> the frame that last wrote it
        self.preloaded = {rel for m in list(sys.modules.values())
                          if (rel := relative(getattr(m, "__file__", None) or ""))}

    def install(self):
        if self.preloaded - OWN - EARLY:
            raise RuntimeError(f"repository modules imported before the recorder: {sorted(self.preloaded - OWN)}")
        sys.monitoring.use_tool_id(TOOL, "result_cache")
        sys.monitoring.register_callback(TOOL, EVENTS.PY_START, self._started)
        sys.monitoring.register_callback(TOOL, EVENTS.PY_RESUME, self._started)
        sys.monitoring.set_events(TOOL, EVENTS.PY_START | EVENTS.PY_RESUME)
        sys.addaudithook(self._audit)
        atexit.register(self.stop)      # the interpreter's shutdown clears the globals the hooks read
        os.stat, os.lstat = self._statting(os.stat), self._statting(os.lstat)
        os.access = self._statting(os.access, timed=False)
        real_lru = functools.lru_cache

        def lru_cache(maxsize=128, typed=False):
            if callable(maxsize) and isinstance(typed, bool):
                return self._tracked_cache(maxsize, real_lru(128, typed))
            return lambda function: self._tracked_cache(function, real_lru(maxsize, typed))
        functools.lru_cache = lru_cache
        functools.cached_property = _tracked_property(self)
        for name in CLOCKS:
            setattr(time, name, self._clock(getattr(time, name)))
        for name, position in LOCAL_CLOCKS.items():
            setattr(time, name, self._clock(getattr(time, name), position))
        os.urandom = self._unseeded(os.urandom)
        self._track_environment()
        _posixsubprocess.fork_exec = self._spawning(_posixsubprocess.fork_exec)     # multiprocessing's spawn
        importlib.import_module = self._importing(importlib.import_module)
        for name in ("getmtime", "getatime", "getctime"):
            setattr(os.path, name, self._clock(getattr(os.path, name)))

    @property
    def busy(self) -> bool:
        return self.stopped or getattr(self.local, "busy", False)

    def stop(self):
        """Record nothing more (the interpreter's shutdown clears the globals the hooks read)."""
        self.stopped = True
        sys.monitoring.set_events(TOOL, 0)

    @contextlib.contextmanager
    def quiet(self):
        """The recorder's own work: nothing in it is recorded."""
        outer, self.local.busy = getattr(self.local, "busy", False), True
        try:
            yield
        finally:
            self.local.busy = outer

    # ---- frames
    def push(self, record: Record) -> Record:
        """Open a frame: it sees every code object it runs. Re-arming only here (not when a frame closes) is enough:
        a frame links every frame opened inside it (fixture, import, collection), so it reaches what they ran."""
        with self.quiet():
            self._end_imports()
            self._settle()
            self.stack.append(record)
            sys.monitoring.restart_events()
        return record

    def begin_test(self, record: Record) -> Record:
        """Open a test's frame. The frame below the tests (configure, collection, the time between tests) is closed
        and renewed first (a running frame is re-read by every closure that reaches it, so none may grow for a whole
        run); one settle serves all three steps, as nothing runs between them."""
        with self.quiet():
            self._end_imports()
            if not self.settled:       # repository code ran since the last test ended
                self._settle()
            if len(self.stack) == 1:
                bottom = self.stack.pop()
                self.close(bottom)
                self.base = self.base or bottom
                self.stack.append(Record())
            self.stack.append(record)
            sys.monitoring.restart_events()
        return record

    def pop(self, record: Record) -> Record:
        with self.quiet():
            self._end_imports(above=record)
            self._settle()
            if self.stack.pop() is not record:
                raise RuntimeError("result cache: frames closed out of order")
            self.settled = True
            sys.monitoring.restart_events()     # so that repository code running next unsettles it
        return record

    def _settle(self, namespaces=None):
        """Charge the module-state changes since the last settle to the frame running now: in the modules code that ran
        since then can reach (its own, the ones it imports, also inside functions, and the modules those hold,
        transitively; an object shared with another module charges that module's readers too). At an import's end only
        its module's state is taken (``namespaces``): what its import changed elsewhere is charged at the next frame
        boundary to the frame then running, which links the import (settling at every import was quadratic)."""
        top = self.stack[-1] if self.stack else None
        if len(sys.modules) != self.module_count:
            self.module_count = len(sys.modules)
            self.namespaces = {rel: vars(m) for m in list(sys.modules.values())
                               if (rel := relative(getattr(m, "__file__", None) or "")) and rel not in OWN}
        if namespaces is None:
            names, pending = set(), self.reaching - OWN
            while pending:
                names |= pending
                pending = set().union(*(self._held_modules(rel) for rel in pending)) - names - OWN
            namespaces = {rel: self.namespaces[rel] for rel in names if rel in self.namespaces}
            self.reaching = set()
            watched = list(self.watched.items())
        else:
            watched = []
        memo = {}       # nothing runs while settling: an object reached again has the same fingerprint
        for rel, namespace in list(namespaces.items()):
            for name, value in list(namespace.items()):
                # the import system's (a submodule bound to its package, __loader__, __spec__, ...) is no state
                if type(value) is not ModuleType and not (name.startswith("__") and name.endswith("__")):
                    self._compare(top, rel, name, value, memo)
        for owner, (value, foreign) in watched:
            self._compare(top, owner, "", value, memo if not foreign else {}, foreign)

    def watch(self, owner: str, value, foreign=False):
        """Track a higher-scope fixture's value from now (its first user's changes to it count)."""
        self.watched[owner] = value, foreign
        with self.quiet():
            self._compare(None, owner, "", value, {}, foreign)

    def _compare(self, top, owner, name, value, memo, foreign=False):
        """Charge ``top`` with a change of ``owner``'s global ``name`` (or watched value) since the last look."""
        try:
            # a hash: kept fingerprints would burden the collector
            now = id(value), hash(_public(value, memo) if foreign else _fingerprint(value, memo))
        except (RuntimeError, TypeError):       # resized while read (another thread), or not iterable after all
            now = id(value), next(_TOKENS)
        owners = {owner} if isinstance(value, IMMUTABLE) else self.owners.setdefault(id(value), set())
        owners.add(owner)       # an immutable changes only by rebinding: its id shared with other modules is no link
        seen = self.state.get((owner, name))
        if seen is not None and seen != now and top is not None:
            for reader in owners:       # every module (or fixture) holding the object reads the change
                self.module_fills.setdefault(reader, {})[id(top)] = top
        self.state[owner, name] = now

    def _held_modules(self, rel: str) -> set[str]:
        """The repository modules module ``rel`` binds as globals (re-read when its globals grow)."""
        namespace = self.namespaces.get(rel, {})
        known = self.held.get(rel)
        if known is None or known[0] != len(namespace):
            known = self.held[rel] = len(namespace), {
                r for value in list(namespace.values()) if type(value) is ModuleType
                and (r := relative(getattr(value, "__file__", None) or ""))}
        return known[1]

    # ---- imports
    def _end_imports(self, above=None):
        """Close the imports that finished (all those above ``above``, the frame being closed)."""
        while self.importing and self.stack[-1] is not above and (
                above is not None or not _initializing(self.importing[-1][0])):
            namespace, record = self.importing.pop()
            self._settle({next(code[1] for code in record.codes if isinstance(code, tuple)): namespace})
            if self.stack.pop() is not record:
                raise RuntimeError("result cache: an import closed out of order")
            self.close(record)
            if self.stack:
                self.stack[-1].links.add(record)

    # ---- events
    def _started(self, code, offset):
        if self.busy or not code.co_filename.startswith(PREFIX) or code.co_filename in OWN_FILES:
            return DISABLE
        self.settled = False
        with self.quiet():
            if self.importing and not _initializing(self.importing[-1][0]):
                self._end_imports()
            rel = relative(code.co_filename)
            if rel is None or rel in OWN:
                return DISABLE
            self.reaching.add(rel)
            self.reaching |= _imported_by(code, rel)
            namespace = sys._getframe(1).f_globals
            if code.co_name == "<module>" and _initializing(namespace) and rel not in self.imports:
                record = Record()
                record.codes.add(("<module>", rel))
                self.stack.append(record)
                self.importing.append((namespace, record))
                self.imports[rel] = record
                sys.monitoring.restart_events()
            elif self.stack:    # a module run without the import system (reload, runpy, exec): its frame's code
                self.stack[-1].codes.add(("<module>", rel) if code.co_name == "<module>" else code)
        return DISABLE

    def _audit(self, event, args):
        if self.busy or not self.stack or not (event == "open" or event in WATCHED) or not _caused_by_repo():
            return
        if event == "open":
            path, mode, flags = args
            if not isinstance(path, (str, bytes, os.PathLike)):
                return
            rel = relative(path)
            writing = (mode and any(c in mode for c in "wax+")) or (mode is None and flags & WRITE)
            if rel is None:
                full = os.path.abspath(os.fsdecode(path))
                if not (full.startswith(PREFIX) and "__pycache__" in full):     # bytecode of a tracked source
                    self._handed(full, writing)
                return
            if writing:
                self.flag(f"writes {rel}")
            elif not (rel.endswith((".py", ".pyc")) and sys._getframe(1).f_code.co_filename.startswith(
                    "<frozen importlib")):     # the import system reading a module (not pkgutil.get_data)
                self.read_input("f", rel)
        elif event in ("os.listdir", "os.scandir"):
            if (rel := relative(args[0] if args[0] is not None else ".")) is not None:
                self.read_input("d", rel)
        elif event == "import":     # a module not yet imported: where it is found (or not) is a package's listing
            name = args[0] if isinstance(args[0], str) else ""
            package = sys.modules.get(name.rpartition(".")[0]) if "." in name else None
            for folder in getattr(package, "__path__", None) or ():
                if (rel := _directory(folder)) is not None:
                    self.read_input("d", rel)
        elif event == "os.rename":
            source, target = (os.path.abspath(os.fsdecode(p)) for p in args[:2])
            if source in self.written:
                self.written[target] = self.written.pop(source)
        elif event in SPAWNS:
            if not self.declared:
                self.flag("runs a subprocess")
        else:
            self.flag("uses the network")

    def read_input(self, kind: str, rel: str):
        """Note a file read, stat'ed or listed, with its hash now (a later change in the run is not what it read)."""
        reads = self.stack[-1].reads
        if (kind, rel) not in reads:
            with self.quiet():
                reads[kind, rel] = INPUTS[kind](rel)

    def read_layout(self, folder: Path):
        """What finds a test's code without its running any: the repository folders on ``sys.path`` (a new module
        there shadows or satisfies an import) and each ``conftest.py`` from the repository down to ``folder``."""
        for entry in list(sys.path):
            if (rel := _directory(entry or ".")) is not None:
                self.read_input("d", rel)
        for parent in (folder, *folder.parents):
            if (rel := relative(parent / "conftest.py")) is not None:   # test-select: stat'ed, not loaded
                self.read_input("s", rel)

    def _handed(self, path: str, writing: bool):
        """A file outside the repository and the installed system: a write makes the frame its writer and a read
        depends on the writer; a file no frame of this process wrote (another process's, a cache's, the user's) is an
        input the record cannot hash, so reading it is a flag (unless a declared child reads it)."""
        if path.startswith(SYSTEM):
            return
        top = self.stack[-1]
        if writing:
            self.written[path] = top
        elif (writer := self.written.get(path)) is not None:
            if writer is not top:
                top.fills.add(_handed_by(writer))
        elif not self.declared:
            self.flag("reads a file outside the repository")

    def _track_environment(self):
        """Record the environment variables read while repository code runs: one no frame of this process wrote is an
        input (its value as read); one a frame wrote links that writer. Repository code iterating the whole environment
        (to start a child, mostly) makes the frame untrackable unless the child is declared."""
        recorder, environ = self, type(os.environ)
        getitem, setitem, delitem, iterate, size = environ.__getitem__, environ.__setitem__, environ.__delitem__, \
            environ.__iter__, environ.__len__

        def tracked(env, key) -> bool:      # os.environb holds the same variables, by bytes
            return (env is os.environ or env is os.environb) and recorder.stack and not recorder.busy \
                and tracked_variable(os.fsdecode(key))

        def read(env, key):
            # a read by an iteration (items(), values(), copy()) is part of the whole read: `every` decides
            if (tracked(env, key) and (name := os.fsdecode(key)) not in recorder.stack[-1].environment
                    and sys._getframe(1).f_code.co_name not in ("__iter__", "copy")
                    and _caused_by_repo()):
                top = recorder.stack[-1]
                if (writer := recorder.env_writers.get(name)) is not None:
                    top.environment[name] = None
                    if writer is not top:
                        top.fills.add(_handed_by(writer))
                else:
                    with recorder.quiet():
                        top.environment[name] = environment_digest(name)
            return getitem(env, key)

        def written(change):
            def write(env, key, *value):
                if tracked(env, key) and _caused_by_repo():
                    recorder.env_writers[os.fsdecode(key)] = recorder.stack[-1]
                return change(env, key, *value)
            return write

        def whole(read_all):
            def every(env):
                caller = sys._getframe(1)
                while caller.f_code.co_filename in ("<frozen os>", "<frozen _collections_abc>"):   # copy(), items()
                    caller = caller.f_back
                # a copy for a declared child is its input; a library scanning for its own prefix is not seen
                if ((env is os.environ or env is os.environb) and recorder.stack and not recorder.busy
                        and not recorder.declared and _called_from_repo(caller)):
                    recorder.flag("reads the whole environment")
                return read_all(env)
            return every
        environ.__getitem__, environ.__iter__, environ.__len__ = read, whole(iterate), whole(size)
        environ.__setitem__, environ.__delitem__ = written(setitem), written(delitem)

    def _spawning(self, spawn):
        """``spawn`` (a process start no audit event reports), flagged unless the child is declared."""
        @functools.wraps(spawn)
        def spawned(*args, **kwargs):
            if self.stack and not self.busy and not self.declared and _caused_by_repo():
                self.flag("runs a subprocess")
            return spawn(*args, **kwargs)
        return spawned

    def _importing(self, import_module):
        """``import_module``: a repository module imported by name is reached (its import and import-time part)."""
        @functools.wraps(import_module)
        def imported(*args, **kwargs):
            module = import_module(*args, **kwargs)     # test-select: the caller's own import
            if self.stack and not self.busy and (rel := relative(getattr(module, "__file__", None) or "")):
                self.stack[-1].codes.add(("<module>", rel))
                self.reaching.add(rel)
            return module
        return imported

    def _unseeded(self, source, anywhere=False):
        """``source`` (a source of fresh randomness), flagged when repository code calls it directly (``anywhere``: when
        it is on the stack)."""
        @functools.wraps(source)
        def drawn(*args, **kwargs):
            if self.stack and not self.busy and (_caused_by_repo() if anywhere else _called_from_repo(sys._getframe(1))):
                self.flag("draws unseeded randomness")
            return source(*args, **kwargs)
        return drawn

    def _statting(self, stat, timed=True):
        """``stat`` (or ``os.access``): a repository path's stat is an input; its result's times are flagged when read."""
        @functools.wraps(stat)
        def recorded(path, *args, **kwargs):
            result = stat(path, *args, **kwargs)
            if (self.stack and not self.busy and isinstance(path, (str, bytes, os.PathLike))
                    and (rel := relative(path)) is not None and _caused_by_repo()):
                if ("s", rel) not in self.stack[-1].reads:
                    self.read_input("s", rel)
                return _Timed(result, self) if timed else result
            return result
        return recorded

    def _clock(self, clock, position=None):
        """``clock``, flagged when repository code calls it directly (not a library's timeout); with ``position``,
        only when the time argument at that position is not given (then it reads the clock)."""
        @functools.wraps(clock)
        def read(*args):
            if (self.stack and not self.busy and (position is None or len(args) <= position)
                    and _called_from_repo(sys._getframe(1))):
                self.flag("reads the clock")
            return clock(*args)
        return read

    def _tracked_cache(self, function, decorate):
        """``decorate(function)`` (an lru_cache), wrapped so that a call links the frames that computed its entries
        (dependencies only) and adds the flags raised while computing one: not every flag of those frames."""
        code = getattr(function, "__code__", None)
        if code is None or not code.co_filename.startswith(PREFIX) or code.co_filename in OWN_FILES:
            return decorate(function)
        recorder, fills = self, [Fills()]

        @functools.wraps(function)
        def compute(*args, **kwargs):
            return recorder.computing(fills[0], function, args, kwargs)
        cached = decorate(compute)

        @functools.wraps(function)
        def call(*args, **kwargs):
            if recorder.stack and not recorder.busy:
                recorder.read(fills[0])
            return cached(*args, **kwargs)

        def cache_clear():
            fills[0] = Fills()      # frames that read the old entries keep their link
            cached.cache_clear()
        call.cache_info, call.cache_clear, call.cache_parameters = cached.cache_info, cache_clear, cached.cache_parameters
        return call

    def computing(self, fills, function, args, kwargs):
        """``function(*args, **kwargs)`` computing a cache entry: the frame running is its filler."""
        if self.stack:
            fills.records.append(self.stack[-1])
        return function(*args, **kwargs)

    def read(self, fills):
        self.stack[-1].fills.add(fills)

    def flag(self, text):
        self.stack[-1].flags.add(text)

    # ---- closure
    def close(self, record: Record):
        """``record``'s (bits of every piece it reaches, flags): frozen once the frame has ended; the groups of
        fillers it deferred (a frame still running) are folded here, at the end."""
        with self.quiet():
            bits, flags, deferred = self._close(record)
            groups = [self.folded[group][3] for group in deferred]
            bits, flags, still = self._fold(groups, record, (bits, set(flags), frozenset()))
            still = set(still)
            seen = set()
            while still - seen:     # a frame still running (the one below the tests): read as it is now
                group = next(iter(still - seen))
                seen.add(group)
                total = self.folded[group]
                fillers = list(total[3].records if isinstance(total[3], Fills) else total[3].values())
                for other in fillers[total[0]:]:
                    if other is not record and other.closure is not CLOSING:
                        other_bits, other_flags, other_deferred = self._close(other)
                        bits, flags, still = bits | other_bits, flags | other_flags, still | other_deferred
            return bits, frozenset(flags)

    def _fold(self, groups, record, found):
        """Add to ``found`` (bits, flags, deferred groups) the closures of the frames in ``groups`` (`Fills`, or a
        module's fillers by id), each group's closed ones folded once into its running total (a run's later tests read
        the same fillers again and again). A group with a frame still running (or being closed) is deferred: whoever
        reads this closure later folds the group again, once that frame has closed."""
        bits, flags, deferred = found
        for group in groups:
            fillers = list(group.records if isinstance(group, Fills) else group.values())
            total = self.folded.setdefault(id(group), [0, 0, frozenset(), group, False, frozenset()])
            if not total[4]:        # not already folding it further up this closure
                total[4] = True
                try:
                    while total[0] < len(fillers) and fillers[total[0]] is not record and fillers[total[0]].closure \
                            is not CLOSING and not any(frame is fillers[total[0]] for frame in self.stack):
                        other = self._close(fillers[total[0]])
                        total[1] |= other[0]
                        total[2] |= other[1]
                        total[5] |= other[2]       # what that filler deferred, every reader of the group folds
                        total[0] += 1
                finally:
                    total[4] = False
            bits, flags, deferred = bits | total[1], flags | total[2], deferred | total[5]
            if any(other is not record for other in fillers[total[0]:]):
                deferred = deferred | {id(group)}
        return bits, flags, deferred

    def _close(self, record: Record):
        """(bits, flags, deferred groups) of ``record`` (`close`)."""
        if record.closure is not None:
            return record.closure
        running = any(frame is record for frame in self.stack)
        record.closure = CLOSING        # a cycle through itself adds nothing here; it is never folded in this state
        roots = {(kind, rel, value) for (kind, rel), value in record.reads.items()}
        roots |= {("v", name, value) for name, value in record.environment.items() if value}
        for code in list(record.codes):
            if isinstance(code, tuple):
                roots.add(("e", code[1]))
            elif (rel := relative(code.co_filename)) is not None and (found := self.pieces.index(rel)) is not None:
                at = found.locate(code.co_firstlineno)
                if at is None:
                    roots.add(("e", rel))
                elif at[0] == "u":
                    roots.add(("u", rel, at[1]))
                else:
                    roots |= {("b", rel, name) for name in at[1]} or {("e", rel)}
        # every link, cache entry and hand-off (module state, fixture values, files, variables) brings its frames' flags
        found = self.pieces.closure(roots), set(record.flags), frozenset()
        found = self._fold([self.module_fills.setdefault(owner, {}) for owner in record.watching], record, found)
        found = self._fold(list(record.fills), record, found)
        linked, touched, refolded = list(record.links), 0, set()
        while True:
            for other in linked:
                # a frame still running (an import in progress) is reached again, closed, by every later reader of
                # these bits (its module's bit leads back to it)
                if other is not record and not any(frame is other for frame in self.stack):
                    other = self._close(other)
                    found = found[0] | other[0], found[1] | other[1], found[2] | other[2]
            linked = []
            while new := found[0] & self.pieces.touch_mask & ~touched:
                touched |= new
                while new:
                    low = new & -new
                    new ^= low
                    rel = self.pieces.touch_bits[low.bit_length() - 1]
                    if rel in EARLY:
                        found = found[0] | 1 << self.pieces.bit(("f", rel, file_digest(rel))), found[1], found[2]
                    if rel in self.imports and self.imports[rel] is not record:
                        linked.append(self.imports[rel])
                    found = self._fold([self.module_fills.setdefault(rel, {})], record, found)
            fresh = found[2] - refolded     # deferred by linked closures: fold them (still deferred if still running)
            refolded |= fresh
            again = [self.folded[group][3] for group in fresh]
            if again:
                kept = found[2] - fresh
                found = self._fold(again, record, (found[0], found[1], frozenset()))
                found = found[0], found[1], found[2] | kept
            if not linked and not again:
                break
        closure = found[0], frozenset(found[1]), found[2]
        if running:
            record.closure = None
            return closure
        record.closure = closure
        record.codes = record.reads = record.environment = None
        return closure


RECORDER: Recorder | None = None     # this process's, once `tests.result_cache` installed it


def declared(sources):
    """Context: the child processes it spawns read exactly ``sources`` (files): they are read, no spawn is a flag."""
    return _Declared(RECORDER, sources) if RECORDER is not None else contextlib.nullcontext()


CLOSING = (0, frozenset(), frozenset())     # a record's closure while it is being computed


class Fills:
    """The frames that computed a cache's entries, or the frame that handed a file or a variable on."""
    __slots__ = ("records",)

    def __init__(self):
        self.records: list[Record] = []


class _Timed:
    """A repository file's stat result: its times, read by repository code, are not a recorded input (they differ per
    checkout), so reading one is a flag."""
    __slots__ = ("result", "recorder")
    TIMES = (7, 8, 9)

    def __init__(self, result, recorder):
        self.result, self.recorder = result, recorder

    def __getattr__(self, name):
        if name.startswith(("st_atime", "st_mtime", "st_ctime", "st_birthtime")):
            self._read_time()
        return getattr(self.result, name)

    def __getitem__(self, index):
        if index in self.TIMES or isinstance(index, slice):
            self._read_time()
        return self.result[index]

    def __iter__(self):
        self._read_time()
        return iter(self.result)

    def __len__(self):
        return len(self.result)

    def __repr__(self):
        return repr(self.result)

    def _read_time(self):
        if self.recorder.stack and not self.recorder.busy and _called_from_repo(sys._getframe(2)):
            self.recorder.flag("reads a file time")


def _imported_by(code, rel: str) -> set[str]:
    """The repository modules ``code`` (of module file ``rel``) can reach by name: its import statements' (a local
    import too) and any module a string constant of it names (``__import__``, ``import_module``, ``sys.modules``)."""
    return {file for module in _import_names(code, rel)
            if (file := relative(getattr(sys.modules.get(module), "__file__", None) or "")) is not None}


@functools.cache
def _import_names(code, rel: str) -> tuple[str, ...]:
    """The module names ``code``'s import statements (``from a import b``: ``a`` and ``a.b``) and constants name."""
    dotted = rel.removesuffix(".py").replace("/", ".")
    package = dotted.removesuffix(".__init__") if dotted.endswith(".__init__") else dotted.rpartition(".")[0]
    found, constants = [constant for constant in code.co_consts if isinstance(constant, str)], []
    for instruction in dis.get_instructions(code):
        if instruction.opname == "LOAD_CONST":
            constants = [*constants[-1:], instruction.argval]
        elif instruction.opname == "IMPORT_NAME" and len(constants) == 2:
            level, names = constants
            try:
                name = importlib.util.resolve_name("." * level + instruction.argval, package) if level else \
                    instruction.argval
            except (ImportError, ValueError):
                continue
            found += [name, *(f"{name}.{part}" for part in names or ())]
    return tuple(found)


def _directory(path) -> str | None:
    """The repository-relative name of folder ``path`` ("." for the repository), None outside it."""
    if os.path.abspath(path) == str(REPO):
        return "."
    return relative(path) if os.path.isdir(path) else None


def _handed_by(writer: Record) -> Fills:
    handed = Fills()
    handed.records.append(writer)
    return handed


class _Declared:
    def __init__(self, recorder, sources):
        self.recorder, self.sources = recorder, sources

    def __enter__(self):
        recorder = self.recorder
        if recorder.stack:
            for path in self.sources:
                if (rel := relative(path)) is not None:
                    recorder.read_input("f", rel)
        recorder.declared += 1

    def __exit__(self, *exc):
        self.recorder.declared -= 1


def _caused_by_repo() -> bool:
    """Whether repository code (not the recorder's) is on the call stack: what pytest, xdist or the import machinery
    do by themselves is not a test's dependency."""
    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_code.co_filename
        if name.startswith(PREFIX) and name not in OWN_FILES:
            return True
        frame = frame.f_back
    return False


def _called_from_repo(frame) -> bool:
    name = frame.f_code.co_filename
    return name.startswith(PREFIX) and name not in OWN_FILES


def _initializing(namespace) -> bool:
    return bool(getattr(namespace.get("__spec__"), "_initializing", False))


def _fingerprint(value, memo, depth=DEPTH, budget=None):
    """What a change of a module global (or a fixture's value) changes, besides its identity, ``DEPTH`` levels deep:
    an immutable's value, an object's type, a container's or tuple's items (keys too), an object's or slots'
    attributes, a repository class's attributes but its methods, a function's closure cells, a tensor's in-place
    version, an array's bytes. Past ``DEPTH`` levels or ``NODES`` values an object counts by identity; a container of
    more than ``SIZED`` items by its items' identities; a larger array is a new token each look (every frame that may
    have changed it is charged). C types without attributes (descriptors, patterns, locks), classes from outside the
    repository and the recorder's own functions and classes (its cache wrappers: their entries are fills) count as
    values."""
    if isinstance(value, IMMUTABLE):    # by value: a freed object's id is reused
        return type(value), value
    kind = _kind(type(value))
    if kind == "value" or _opaque(value) or memo.get(FOREIGN) and kind in ("object", "slots") \
            and not isinstance(value, type) and _outside(type(value)):
        return type(value), id(value)
    if (frozen := _FROZEN.get(id(value))) is not None and frozen[0] is value:
        return frozen[1]
    key = id(value), depth
    if key not in memo:
        memo[key] = found = _fingerprint_of(kind, value, memo, depth, budget if budget is not None else [NODES])
        if kind == "tuple" and all(isinstance(part, IMMUTABLE) or id(part) in _FROZEN and _FROZEN[id(part)][0] is part
                                   for part in value):
            _FROZEN[id(value)] = value, found     # nothing in it can change: kept (so its id is not reused)
    return memo[key]


def _fingerprint_of(kind, value, memo, depth, budget):
    budget[0] -= 1
    if depth == 0 or budget[0] < 0:
        return type(value), id(value)
    if kind in ("container", "tuple"):
        pairs = value.items() if isinstance(value, (dict, weakref.WeakKeyDictionary, weakref.WeakValueDictionary)) \
            else ((0, item) for item in value) if isinstance(value, (set, frozenset)) else enumerate(value)
        if len(value) > SIZED:
            return tuple((id(key), id(item)) for key, item in pairs)
        return tuple((id(key), _fingerprint(item, memo, depth - 1, budget)) for key, item in pairs)
    if kind == "function":
        return id(value), value.__code__, _fingerprint(value.__defaults__, memo, depth - 1, budget), tuple(
            _fingerprint(cell.cell_contents, memo, depth - 1, budget)
            for cell in value.__closure__ or () if cell.cell_contents is not cell)
    if kind == "tensor":
        return id(value), value._version
    if kind == "array":
        return (value.shape, str(value.dtype), hashlib.sha256(value.tobytes()).hexdigest()[:20]) \
            if value.nbytes <= ARRAY_BYTES else next(_TOKENS)
    if kind == "slots":
        return type(value), tuple(_fingerprint(getattr(value, name, None), memo, depth - 1, budget)
                                  for cls in type(value).__mro__ for name in cls.__dict__.get("__slots__", ()))
    attributes = [(name, item) for name, item in list(vars(value).items())
                  if not (isinstance(value, type) and isinstance(item, types.FunctionType))]     # methods: code
    if len(attributes) > SIZED:
        return type(value), tuple((name, id(item)) for name, item in attributes)
    return type(value), tuple((name, _fingerprint(item, memo, depth - 1, budget)) for name, item in attributes)


def _public(value, memo):
    """The fingerprint of a value of pytest's or a library's (a fixture defined outside the repository): its public
    attributes (what repository code sets on it), objects of classes from outside the repository in them by identity
    (their own bookkeeping changes every test)."""
    memo[FOREIGN] = True
    return type(value), tuple((name, _fingerprint(item, memo)) for name, item in list(vars(value).items())
                              if not name.startswith("_")) if hasattr(value, "__dict__") else _fingerprint(value, memo)


@functools.cache
def _outside(kind: type) -> bool:
    return relative(getattr(sys.modules.get(kind.__module__), "__file__", None) or "") is None


def _opaque(value) -> bool:
    """A function or class of the recorder's own files, or a class defined outside the repository."""
    if isinstance(value, types.FunctionType):
        return value.__code__.co_filename in OWN_FILES
    if not isinstance(value, type):
        return False
    home = getattr(sys.modules.get(value.__module__), "__file__", None) or ""
    return home in OWN_FILES or relative(home) is None


@functools.cache
def _kind(kind: type) -> str:
    """How a value of type ``kind`` is fingerprinted (`_fingerprint`); an instance of the recorder's own: a value."""
    if getattr(sys.modules.get(kind.__module__), "__file__", None) in OWN_FILES or issubclass(kind, IMMUTABLE) \
            or issubclass(kind, (ModuleType, types.BuiltinFunctionType, types.MethodType, functools.partial, property,
                                 staticmethod, classmethod)):
        return "value"
    if issubclass(kind, CONTAINERS):
        return "container"
    if issubclass(kind, (tuple, frozenset)):
        return "tuple"
    if issubclass(kind, types.FunctionType):
        return "function"
    if kind.__module__.split(".")[0] == "torch" and kind.__name__ in ("Tensor", "Parameter"):
        return "tensor"
    if kind.__module__ == "numpy" and kind.__name__ == "ndarray":
        return "array"
    if "__dict__" in dir(kind) or issubclass(kind, type):
        return "object"
    # a Python class with slots; else a C type without attributes of its own (descriptors, patterns, locks): a value
    return "slots" if any("__slots__" in vars(cls) for cls in kind.__mro__) else "value"


_MISSING = object()
_TOKENS = itertools.count()     # what cannot be seen whole: a new value each look
FOREIGN = "foreign"     # a memo flag: `_public`'s fingerprint
_FROZEN: dict[int, tuple] = {}     # id -> (a tuple nothing in which can change, its fingerprint)


def _tracked_property(recorder):
    class cached_property(functools.cached_property):
        """`functools.cached_property` whose reads of a cached value link the frame that computed it."""

        def __get__(self, instance, owner=None):
            if instance is None:
                return self
            key = id(instance), self.attrname
            if recorder.stack and not recorder.busy and (fills := recorder.property_fills.get(key)) is not None:
                recorder.read(fills)
            value = instance.__dict__.get(self.attrname, _MISSING)
            if value is _MISSING:
                fills = recorder.property_fills[key] = Fills()
                value = recorder.computing(fills, super().__get__, (instance, owner), {})
            return value

        def __set__(self, instance, value):
            instance.__dict__[self.attrname] = value

        def __delete__(self, instance):
            del instance.__dict__[self.attrname]
    return cached_property


class Settings:
    """The process-wide settings a test can leave changed for the tests after it."""

    def __init__(self):
        import numpy
        import torch
        mpmath = sys.modules.get("mpmath")
        self.values = {
            "dtype": torch.get_default_dtype(), "threads": torch.get_num_threads(), "grad": torch.is_grad_enabled(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "matmul": torch.get_float32_matmul_precision(), "errors": numpy.geterr(),
            "printing": numpy.get_printoptions(), "cwd": os.getcwd(), "path": list(sys.path),
            "recursion": sys.getrecursionlimit(), "decimal": decimal.getcontext().copy(),
            "mpmath": mpmath.mp.prec if mpmath else None, "device": str(torch.get_default_device()),
            "tensor printing": dict(vars(torch._tensor_str.PRINT_OPTS))}

    def portable(self) -> dict:
        """The values comparable between runs and checkouts (paths relative to the repository; the decimal context's
        configuration, not the flags its arithmetic raised)."""
        context = self.values["decimal"]
        return {**self.values, "errors": sorted(self.values["errors"].items()),
                "printing": str(self.values["printing"]), "tensor printing": str(self.values["tensor printing"]),
                "cwd": portable_path(self.values["cwd"]),
                "path": [portable_path(entry) for entry in self.values["path"]],
                "decimal": (context.prec, context.rounding, context.Emin, context.Emax, context.capitals,
                            context.clamp, sorted(str(trap) for trap, on in context.traps.items() if on))}

    def restore(self):
        import numpy
        import torch
        values = self.values
        torch.set_default_dtype(values["dtype"])
        torch.set_num_threads(values["threads"])
        torch.set_grad_enabled(values["grad"])
        torch.use_deterministic_algorithms(values["deterministic"])
        torch.set_float32_matmul_precision(values["matmul"])
        numpy.seterr(**values["errors"])
        numpy.set_printoptions(**values["printing"])
        if str(torch.get_default_device()) != values["device"]:     # setting it installs a mode on every op
            torch.set_default_device(values["device"])
        torch.set_printoptions(**values["tensor printing"])
        os.chdir(values["cwd"])
        sys.path[:] = values["path"]
        sys.setrecursionlimit(values["recursion"])
        decimal.setcontext(values["decimal"].copy())
        if values["mpmath"] is not None and "mpmath" in sys.modules:
            sys.modules["mpmath"].mp.prec = values["mpmath"]


class State:
    """The process-wide settings a test may change for later tests, the environment, and the states of python's and
    numpy's global generators (seeded from the operating system: a test drawing from them unseeded differs per run)."""

    def __init__(self):
        with RECORDER.quiet() if RECORDER is not None else contextlib.nullcontext():
            self._read()

    def _read(self):
        self.settings = Settings().portable()
        self.environment = environment_digest("*")
        self.random = {name: state() for name, state in GENERATORS.items()}
        self.seeds = dict(SEEDS)

    def settings_digest(self) -> str:
        return source_index.digest(repr(sorted(self.settings.items())))

    def leaked(self, after: "State") -> bool:
        """Whether settings (but ``sys.path``: pytest extends it while collecting) or the environment changed."""
        return ({k: v for k, v in self.settings.items() if k != "path"}, self.environment) != (
            {k: v for k, v in after.settings.items() if k != "path"}, after.environment)


def portable_path(path: str) -> str:
    """``path`` relative to the repository when inside it (records move between checkouts)."""
    if os.path.abspath(path or ".") == str(REPO):
        return "<repository>"
    return "<repository>/" + rel if (rel := relative(path or ".")) is not None else path


def random_flags(before: State, after: State) -> set[str]:
    """``{"draws from an unseeded global generator"}`` when the test advanced python's or numpy's global generator
    without having seeded that generator before its first draw."""
    drew = [name for name in GENERATORS if not _same(before.random[name], after.random[name])
            and after.seeds[name] == before.seeds[name]]
    return {"draws from an unseeded global generator"} if drew else set()


def _python_state():
    return random.getstate()


def _numpy_state():
    import numpy
    return numpy.random.get_state(legacy=False)


GENERATORS = {"random": _python_state, "numpy": _numpy_state}
SEEDS = dict.fromkeys(GENERATORS, 0)    # seedings of each global generator done before it was drawn from in a test
START: dict = {}        # each global generator's state when the running test started


def _same(a, b) -> bool:
    import numpy
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return bool(numpy.array_equal(a, b)) if isinstance(a, numpy.ndarray) else a == b


def _seeding(seed, depth=1, generator=None):
    """``seed`` (of the global ``generator``: counted when nothing was drawn from it in the test before); with no seed
    (fresh randomness) flagged when repository code asked for it."""
    @functools.wraps(seed)
    def seeding(*args, **kwargs):
        if generator is not None and generator in START and _same(GENERATORS[generator](), START[generator]):
            SEEDS[generator] += 1
        fresh = (args[depth - 1] if len(args) >= depth else kwargs.get("a", kwargs.get("seed"))) is None
        caller = sys._getframe(1)
        if caller.f_code.co_name == "__init__" and caller.f_code.co_filename == random.__file__:
            caller = caller.f_back      # random.Random() seeds itself in its __init__
        if fresh and RECORDER.stack and not RECORDER.busy and _called_from_repo(caller):
            RECORDER.flag("draws unseeded randomness")
        return seed(*args, **kwargs)
    return seeding


def patch_seeds():
    """Count the seedings of python's and numpy's global generators and flag fresh (unseeded) randomness. Called once
    torch is imported with its thread count (importing it here first would give every xdist worker all the cores'
    threads)."""
    import numpy
    import torch
    import uuid
    random.seed = _seeding(random.seed, generator="random")
    numpy.random.seed = _seeding(numpy.random.seed, generator="numpy")
    random.Random.seed = _seeding(random.Random.seed, depth=2)
    numpy.random.default_rng = _seeding(numpy.random.default_rng)
    uuid.uuid4 = RECORDER._unseeded(uuid.uuid4)
    torch.seed = torch.random.seed = RECORDER._unseeded(torch.random.seed)
    for name in ("random", "getrandbits", "randbytes"):     # the operating system's randomness, also via secrets
        setattr(random.SystemRandom, name, RECORDER._unseeded(getattr(random.SystemRandom, name), anywhere=True))
