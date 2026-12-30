"""Map mode (`-p tests.map_mode`, with ``TE_COVERAGE_MAP=<dir>``): each scheduling unit's dependencies for the coverage
map (`tools/premerge.py`), written per worker process to ``<dir>/<worker>-<pid>.json`` at the session's end (a worker
that crashed writes none, nor any worker a unit it did not finish: such units have no record).

Invariant: a unit records a superset of what it would with every cache off. A derive entry carries its own
lines and stamped reads, including earlier cache fills it hit. A hit contributes that union just like a miss.
A nested hit whose fill no longer validates can already have changed control flow: propagate '*' instead.

- Executed files: a fresh sysmon session per unit, non-function fixture setup (its users get its files), derive
  miss. Outside them use a trace hook (also catches cache fills during collection). Sysmon records a line on first hit
  only, so one session per unit records every line the unit runs (a context switch inside one session would not:
  coverage warns ``no-sysmon-context``).
- Reads: every repository file or directory the unit's process and its Python children read (`tests.read_stamp`'s
  record, including the stamps of the `tests.disk_cache` entries it used); reads outside any unit go to the innermost
  repository module on the stack, the module doing them.
- Import lines: the lines run outside any unit, and the module-level lines a unit ran (a lazy import).
- Forks: a unit or fixture whose process forked is marked ``*`` (coverage loses a forked child's lines and reads).
- Imports: every module of `tensor_engine` is imported first, so its module-level code runs outside every unit.
- Reset mutable globals: before each unit every engine and test module's namespace (the run's machinery aside)
  is put back as it was after collection (names bound or
  rebound since, e.g. a lazy ``global``, and the members of its top-level dicts, lists, sets and weak dictionaries,
  e.g. a memo). `functools` caches are kept (they intern: code compares their results by
  identity), so a unit or fixture that hit a cache also records what every unit or fixture filling it on that worker
  executed (a cache filled at import: its lines are import lines). Not reset (assumed not to carry results between
  units): state nested inside those containers or held in attributes of other objects (a class attribute, an
  instance)."""
import ast
import functools
import gc
import hashlib
import importlib
import io
import json
import os
import pkgutil
import stat
import sys
import tempfile
import threading
import types
import weakref
from collections.abc import Mapping, MutableMapping, MutableSequence, MutableSet
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

import coverage
import pytest

from tests import cached, derive_cache, disk_cache, read_stamp, schedule

DIR = Path(os.environ["TE_COVERAGE_MAP"]) if "TE_COVERAGE_MAP" in os.environ else None
OWN = ("tensor_engine", "tests", "tools", "experiments")
ROOT = str(read_stamp.REPO) + os.sep
SELF = ("tests/map_mode.py", "tests/read_stamp.py")     # the recorders: never a reader
FORKED = "*"


@dataclass
class _Record:
    lines: dict[str, int] = field(default_factory=dict)    # bit n = line n; compact unions across many caches
    reads: dict[str, str] = field(default_factory=dict)    # path -> digest at read; "" if inconsistent
    directories: set[str] = field(default_factory=set)   # even a pre-normalized path can depend on cwd
    edits: set[str] = field(default_factory=set)    # possible writes; even a rename can carry an open writer
    linked: bool = False      # resolution depended on more than the two recorded endpoints
    mutated: bool = False     # local to this bucket, even for edits outside the repository
    property_hit: bool = False
    moved: bool = False       # a counter delta cannot locate a hit relative to a chdir in this bucket
    complete: bool = True     # incomplete: project to '*' (dependencies unknown)
    stable: bool = True       # unstable: paths known, but never export as a reusable entry

    def via_link(self):
        # A temporary change to an intermediate hop or followed entry target can
        # disappear before validation. We cannot disprove overlap by path alone.
        self.linked = True
        self.complete &= not self.mutated

    def executed(self, name, bits):
        self.lines[name] = self.lines.get(name, 0) | bits

    def read(self, name, digest):
        self.reads[name] = digest if self.reads.get(name, digest) == digest else ""

    def stamp(self):
        return {"files": self.reads, "versions": {}}     # one run: interpreter and packages fixed

    def merge(self, other):
        if other.linked:
            self.via_link()
        self.directories.update(other.directories)
        self.complete &= other.complete
        self.stable &= other.stable
        for name, lines in other.lines.items():
            self.executed(name, lines)
        for name, digest in other.reads.items():
            self.read(name, digest)


@dataclass
class _Bucket:
    name: str
    session: coverage.Coverage
    before: dict
    record: _Record = field(default_factory=_Record)
    properties: dict = field(default_factory=dict)
    trace: object = None

    def start(self):
        before = sys.gettrace()
        self.session.start()
        self.trace = sys.gettrace() if sys.gettrace() is not before else None


_stack: list[_Bucket] = []
_files: dict[str, set[str]] = {}        # "unit:<unit>" / "fixture:<id>": executed and read paths
_users: dict[str, set[str]] = {}        # fixture id: the units using it
_complete: set[str] = set()     # the units whose last item's protocol returned: only they are written
_import_lines: dict[str, set[int]] = {}
_import_reads: dict[str, set[str]] = {}     # reader module: what it read outside any unit
_fillers = weakref.WeakKeyDictionary()     # functools wrapper -> union of earlier filling buckets
_prefix = _Record()     # explicit import-time inputs that may have populated namespace memos
_late = _Record()    # first observations of modules missing from the collection snapshot
_structural = weakref.WeakKeyDictionary()    # a fact scope can span units through a wider fixture
_owner = None
_collector = None
_collecting = False
_factories = {}     # weak property owners returned by a functools factory, with their state at return
_property_fills = {}   # (instance id, attribute) -> (weak owner, value id, producer)
_import_session = None     # process-wide coverage also sees raw and already-running Python threads
_overrides = {}           # live explicit assignments are not represented in a plain argument pickle
_bodies = set()
_untraced = set()    # cache bodies called off the collection thread
_loading = None     # outermost import-time cache fill: (frame, observations, counts, property memo)
_namespaces: dict[int, tuple[dict, dict, dict]] = {}   # live namespace, baseline, container copies
_initial_modules = {}
_path_loaded: dict[int, dict] = {}     # repository globals executed without a sys.modules entry
_late_exec = []       # audited modules not yet accounted for by a namespace
_late_spaces = {}     # last shallow observation, never used for restoration
_unregistered = False
# the run's own machinery among the test helpers: never reset
MACHINERY = {f"tests.{name}" for name in ("map_mode", "read_stamp", "disk_cache", "derive_cache", "cached", "conftest",
                                           "schedule", "verdicts", "child_process")}


def _relative(path: str) -> str | None:
    if path == ROOT[:-1]:
        return "."
    return path[len(ROOT):].replace(os.sep, "/") if path.startswith(ROOT) else None


def _reader() -> str | None:
    """The innermost repository module on the stack (the reads' attribution outside a unit); None for the import
    system's or pytest's assertion rewriter's own reads of a module (the import graph covers those)."""
    frame = sys._getframe(1)
    while frame is not None:
        code = frame.f_code.co_filename
        if code.startswith("<frozen importlib") or "_pytest/assertion/rewrite" in code.replace(os.sep, "/"):
            return None
        name = _relative(os.path.abspath(code))
        if name and name.split("/", 1)[0] in OWN and name not in SELF:
            return name
        frame = frame.f_back
    return "<none>"


def _note(paths, *, journal=False, merged=False) -> None:
    names = set()
    linked = False
    for path in paths:
        name = _relative(str(path))
        target = _relative(os.path.realpath(path))
        linked |= name != target
        if name:
            names.add(name)
        if target:
            names.add(target)
            if not name:     # an external alias can retarget without any repository change
                if _stack:
                    _stack[-1].record.stable = False
                else:
                    _prefix.stable = False
                    if _loading:
                        _loading[1].stable = False
    if not names:
        return
    records = [_stack[-1].record] if _stack else []
    if not _stack:
        if _loading:
            records.append(_loading[1])
        if (reader := _reader()) is not None:
            _import_reads.setdefault(reader, set()).update(names)
        # A joined worker can call a builtin directly, with no repository frame of its own.
        if (merged or threading.get_ident() != _collector or
                reader not in (None, "<none>")):
            records.append(_prefix)
    if not records:
        return

    def via_link():
        for record in records:
            record.via_link()

    if linked:
        via_link()
    for name in names:
        try:
            # A child journals paths at exit, not the contents it saw. Never stamp those after the fact.
            digest = "" if journal else read_stamp._digest(read_stamp.REPO / name, on_link=via_link)
        except OSError:
            digest = ""
        for record in records:
            record.directories.add(os.getcwd())
            record.read(name, digest)
            if not digest and not journal:
                record.complete = False


class _Tee(set):
    """`read_stamp`'s record, also attributed to what runs now."""

    def add(self, path):
        _note([path])
        super().add(path)

    def update(self, *paths):
        for part in paths:
            part = list(part)
            _note(part, merged=True)     # read_stamp.merge transfers an entry, regardless of reader
            super().update(part)


def _recording():
    if _stack:
        return [bucket.record for bucket in _stack]
    return [_prefix, _loading[1]] if _loading else [_prefix]


def _affects(edit, reads):
    return (edit in reads or (os.path.dirname(edit) or ".") in reads
            or any(name.startswith(edit + "/") for name in reads))


def _editing(path, descriptor=False):
    """A temporary change is invisible at pause, but can change the cold branch of a memo.
    Include parent listings and descendants. Unresolvable writes and hard links may alias any input."""
    if read_stamp._own.get():
        return
    if not (_stack or _loading or _collecting) and threading.get_ident() == _collector:
        # The runner establishes its configuration (e.g. locks and atomically
        # refreshes the compiler record) before collection. Still stamp and
        # revalidate reads; no unit or cache fill spans these setup writes.
        frame = sys._getframe(1)
        while frame:
            if frame.f_globals.get("__name__") in MACHINERY and frame.f_code.co_name == "pytest_configure":
                return
            frame = frame.f_back
    if isinstance(path, int):
        try:
            path = os.readlink(f"/proc/self/fd/{path}")
        except OSError:
            pass     # unresolvable: handle below
        else:
            if not os.path.isabs(path):
                return     # pipe or socket
    uncertain = not isinstance(path, (str, bytes, os.PathLike))
    if not uncertain:
        path = os.fsdecode(path)
        uncertain = descriptor and not os.path.isabs(path)
        try:
            status = os.stat(path)
        except OSError:
            pass
        else:
            uncertain |= not stat.S_ISDIR(status.st_mode) and status.st_nlink > 1
    if uncertain:
        for record in _recording():
            record.complete = False
        return
    records = _recording()
    for record in records:
        record.mutated = True
        record.complete &= not record.linked
    for source in {os.path.abspath(path), os.path.realpath(path)}:
        if name := _relative(source):
            for record in records:
                record.edits.add(name)
                if _affects(name, record.reads):
                    record.complete = False



def _trace_namespace(code):
    """With sysmon the unit has no trace function. Observe just the entry to a late exec,
    including an unregistered loader's globals, then immediately relinquish the hook."""
    if sys.gettrace() is not None:
        return

    def entering(frame, event, arg):
        if frame.f_code is code:
            sys.settrace(None)
            _remember_space(frame)
    sys.settrace(entering)


def _children(event, args) -> None:
    if event == "exec":
        code = args[0]
        if getattr(code, "co_name", None) == "<module>" and _repository_file(code.co_filename):
            if _stack or _namespaces:
                _late_exec.append(_repository_file(code.co_filename))
                if _stack:
                    _trace_namespace(code)
            elif threading.get_ident() != _collector:
                _late_exec.append(_repository_file(code.co_filename))
                _prefix.complete = False    # a raw thread need not have the namespace tracer
        return
    if event in ("tests.read_stamp.relative", "os.chdir"):
        for record in _recording():
            if event == "os.chdir":
                record.moved = True
            else:
                record.directories.add(args[0])
        return
    if event == "open" and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
        _editing(args[0], args[1] is None)
        return
    if event in ("os.rename", "os.link"):
        _editing(args[0], args[2] != -1)
        _editing(args[1], args[3] != -1)
        return
    if event == "os.mkdir" and (args[-1] == -1 or os.path.isabs(args[0])) and os.path.lexists(args[0]):
        # The audit precedes the syscall. mkdir cannot replace an existing entry;
        # ensuring a directory exists does not mutate any of its descendants.
        return
    if event in ("os.remove", "os.mkdir", "os.rmdir", "os.truncate", "os.chmod", "os.symlink"):
        _editing(args[1] if event == "os.symlink" else args[0], event != "os.truncate" and args[-1] != -1)
        return
    if event == "tests.read_stamp.uncertain":
        record = _stack[-1].record if _stack else _prefix
        record.complete = False
        if _loading:
            _loading[1].complete = False
        return
    if event in ("tests.disk_cache.failed", "tests.disk_cache.unstable"):
        record = _stack[-1].record if _stack else _prefix
        record.stable = False
        if event == "tests.disk_cache.failed":
            record.complete = False
            try:
                _note(read_stamp.journal(args[0])["files"], journal=True, merged=True)
            except (OSError, ValueError, KeyError):
                pass    # still '*' if the journal itself is unavailable
        return
    if event not in ("os.fork", "os.forkpty", "subprocess.Popen", "os.exec", "os.posix_spawn", "os.system"):
        return
    if not _stack:    # the result can survive collection through a namespace memo
        reader = _reader()
        if _loading:
            _loading[1].complete = False
        # Outside a fill, distinguish the runner's configuration probes from code that can
        # leave a value in the snapshot. Off-thread launches need not have a repository frame.
        namespace = reader and reader.split("/", 1)[0] in ("tests", "tensor_engine")
        if (_loading or threading.get_ident() != _collector or
                ((_collecting or namespace) and reader and reader != "<none>" and
                 reader[:-3].replace("/", ".") not in MACHINERY)):
            _prefix.complete = False
    if _stack:
        record = _stack[-1].record
        # Even a disk build can return a result it refused to cache (its child changed an input).
        record.stable = False
        if event in ("os.fork", "os.forkpty"):
            record.complete = False


def _bits(lines):
    bits = 0
    for line in lines:
        bits |= 1 << line
    return bits


@functools.cache
def _module_level(name: str) -> int:
    """The lines of a repository file outside every function body (they run only at import)."""
    try:
        tree = ast.parse(Path(ROOT, name).read_bytes())
    except (OSError, SyntaxError, ValueError):
        return 0
    lines = set(range(1, max((getattr(n, "end_lineno", 0) or 0 for n in ast.walk(tree)), default=0) + 1))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            body = node.body if isinstance(node.body, list) else [node.body]
            lines -= set(range(body[0].lineno, node.end_lineno + 1))
    return _bits(lines)


def _session() -> coverage.Coverage:
    return coverage.Coverage(data_file=None, config_file=False, include=[f"{ROOT}{top}{os.sep}*" for top in OWN])


def _underlying(function):
    while isinstance(function, functools.partial):
        function = function.func
    return function


@functools.cache
def _repository_file_at(path):
    name = _relative(os.path.realpath(path))
    return name if name and name.partition("/")[0] in OWN else None


def _repository_file(filename):
    if filename.startswith("<"):
        return None
    path = filename if os.path.isabs(filename) else os.path.join(os.getcwd(), filename)
    return _repository_file_at(path)


def _source(module, code=None):
    """Recognize path-loaded helpers even when neither their module name nor sys.modules identifies them."""
    module = module or ""
    if module.partition(".")[0] in OWN:
        return module
    loaded = sys.modules.get(module)
    path = code.co_filename if code else None
    if code is None and issubclass(type(loaded), types.ModuleType):
        path = vars(loaded).get("__file__")
    if isinstance(path, str) and (name := _repository_file(path)):
        return name.removesuffix(".py").replace("/", ".")
    return module


def _repository_callable(function):
    return _source(getattr(function, "__module__", None), getattr(function, "__code__", None))


def _watch(wrapper, creator=None, finish=None):
    """Keep sight of caches across gc.freeze, and count hits and misses even across cache_clear."""
    function = _underlying(getattr(wrapper, "__wrapped__", None))
    module = _repository_callable(function)
    internal = {"tests.map_mode", "tests.derive_cache", "tests.read_stamp"}
    if not any(name.split(".", 1)[0] in OWN and name not in internal for name in (module, creator or "")):
        return wrapper
    if wrapper in _fillers:
        return wrapper
    if finish is not None:
        # Keep the actual C cache and its hit path. Observe only a miss's result, before the
        # first caller can mutate an owner and leave a property warmed under a different key.
        fn = wrapper.__wrapped__

        def filled(*args, **kwargs):
            value = fn(*args, **kwargs)
            if derive_cache.memos(type(value)):
                key = id(value)
                if key not in _factories:
                    try:
                        ref = weakref.ref(value, lambda ref: _factories.pop(key, None))
                        _factories[key] = ref, _state(value)
                    except TypeError:
                        _factories[key] = None, None
            return value

        info = wrapper.cache_parameters()
        watched = type(wrapper)(filled, info["maxsize"], info["typed"], type(wrapper.cache_info()))
        watched.cache_parameters = wrapper.cache_parameters
        wrapper = finish(watched, fn)
    totals = [0, 0, 0]    # hits and misses before clear; misses with attribution
    code = getattr(function, "__code__", None)
    if code is not None:
        _bodies.add(code)
    _fillers[wrapper] = totals, _Record(complete=not wrapper.cache_info().currsize and code is not None), code
    ref = weakref.ref(wrapper)
    # Include lifetimes entirely between tallies, without keeping the wrapper alive.
    for bucket in _stack:
        bucket.before[ref] = 0, 0, _fillers[wrapper][1]
    if _loading:
        _loading[2][ref] = 0, 0, _fillers[wrapper][1]

    def clear():
        cache = ref()
        info = cache.cache_info()
        totals[0] += info.hits
        totals[1] += info.misses
        type(cache).cache_clear(cache)
    wrapper.cache_clear = clear
    return wrapper


def _watch_caches():
    frozen = gc.get_freeze_count()
    if frozen:
        gc.unfreeze()
    try:
        for item in gc.get_objects():
            if type(item) is functools._lru_cache_wrapper:
                _watch(item)
    finally:
        if frozen:
            gc.freeze()
    # Both cache and lru_cache finish each new wrapper here, even through already imported aliases.
    original = functools.update_wrapper

    @functools.wraps(original)
    def updated(*args, **kwargs):
        wrapper = original(*args, **kwargs)
        if type(wrapper) is functools._lru_cache_wrapper:
            frame = sys._getframe(1)
            fresh = frame.f_globals.get("__name__") == "functools"
            while frame and frame.f_globals.get("__name__") == "functools":
                frame = frame.f_back
            creator = _source(frame.f_globals.get("__name__"), frame.f_code) if frame else None
            wrapper = _watch(wrapper, creator, original if fresh else None)
        return wrapper
    functools.update_wrapper = updated


def _unwatch_caches():
    if sys.gettrace() is _collect:
        sys.settrace(None)
    functools.update_wrapper = functools.update_wrapper.__wrapped__
    for cache in _fillers:
        del cache.cache_clear
    _fillers.clear()
    _factories.clear()


def _tally(*, opening=False, outer=None):
    """A weak key distinguishes lifetimes without prolonging one. An unexplained miss (e.g. on another
    collection thread) has no reliable history. The opening call itself already counted one miss."""
    counts, pending = {}, []
    for cache, (totals, history, code) in _fillers.items():
        info = cache.cache_info()
        misses = totals[1] + info.misses
        if code in _untraced:
            history.complete = False
        if opening and misses > totals[2]:
            if outer is not None and code is outer and misses == totals[2] + 1:
                pending.append(history)
            else:
                history.complete = False
        counts[weakref.ref(cache)] = totals[0] + info.hits, misses, history
    if len(pending) > 1:    # same body on different wrappers: cannot identify the opening miss
        for history in pending:
            history.complete = False
    return counts


def _journal(path):
    if path.stat().st_size:
        child = read_stamp.journal(path)
        _stack[-1].record.complete &= child["complete"]
        _note(child["files"], journal=True)


def _scope_history():
    module = sys.modules.get("tensor_engine.defn.memo")
    current = getattr(module, "_current", None)
    if current is not None and (scope := current.get(None)) is not None:
        return _structural.setdefault(scope, _Record())


def _pause(bucket):
    """Close over previous fills before publishing this bucket (also its prefix before a nested capture)."""
    bucket.session.stop()
    data = bucket.session.get_data()
    record = bucket.record
    for path in data.measured_files():
        if (name := _relative(path)) is not None:
            record.executed(name, _bits(data.lines(path) or ()))
    if journal := os.environ.get(read_stamp.JOURNAL):
        _journal(Path(journal))
    # Namespace dictionaries have no counters. They may serve any computation,
    # including one outside a publishing boundary. Check their observations too.
    if not _transferable(_prefix, record):
        record.complete = False
    scope = _scope_history()
    for history in (_late, scope):
        if history is not None:
            record.complete &= _transferable(history, record)
            record.merge(history)
    _share(record, bucket.before)
    if scope is not None:
        scope.merge(record)
    if _snapshot(detect_only=True):     # a new namespace can retain values from this computation past the unit
        _late.merge(record)


def _share(record, before, outer=None):
    """A counter delta can represent any key, including one filled since this bucket opened.
    Validate the union once. A failed transfer must poison *both* the unit and downstream fills,
    even if no derive entry will be published."""
    filled = []
    inherited = _Record()
    local = record.property_hit
    for ref, (hits, misses, history) in _tally().items():
        if (cache := ref()) is None:
            continue
        old_hits, old_misses, _ = before.get(ref, (0, 0, None))
        totals, _, code = _fillers[cache]
        if hits > old_hits:
            inherited.merge(history)
            local |= misses > old_misses
        # The outer miss has already been counted on entry to the wrapped function.
        if misses > old_misses or outer is not None and code is outer and misses > totals[2]:
            totals[2] = misses
            filled.append(history)
    for ref, (_, _, history) in before.items():
        if ref() is None:    # its counters disappeared: assume a hit
            inherited.merge(history)
            local = True
    if local:
        inherited.merge(record)
    if not _transferable(inherited, record):
        record.complete = False
    record.merge(inherited)
    for history in filled:
        history.merge(record)


def _other_thread(frame, event, arg):
    """Credit concurrent imports globally; we cannot tie a thread to an individual cache fill."""
    if _stack:
        return None
    if _loading:
        _loading[1].complete = False
    if event == "call" and frame.f_code.co_name == "<module>":
        _remember_space(frame)
    if frame.f_code in _bodies:
        _untraced.add(frame.f_code)
    name = _repository_file(frame.f_code.co_filename)
    if name:
        if event == "line":
            _import_lines.setdefault(name, set()).add(frame.f_lineno)
        return _other_thread


def _collect(frame, event, arg):
    """Only during imports, including conftest before pytest_configure. Trace each outer cache fill rather
    than charging every hitter for the entire collection. The global import index still gets every line."""
    global _loading
    code = frame.f_code
    if event == "call":
        if code.co_name == "<module>" and _repository_file(code.co_filename):
            _remember_space(frame)
        if _loading is None and code in _bodies:
            # A structural memo can hold facts computed outside this collection-time fill.
            memo = sys.modules.get("tensor_engine.defn.memo")
            current = getattr(memo, "_current", None)
            record = _Record(complete=current is None or current.get(None) is None)
            record.merge(_prefix)
            _loading = frame, record, _tally(opening=True, outer=code), {}
        # Recorder machinery is always a full-suite change. Don't trace its import-time heap walks.
        if not _loading and frame.f_globals.get("__name__") in MACHINERY:
            return None
        if not _repository_file(code.co_filename):
            return _collect if _loading and frame is _loading[0] else None
    elif event == "line":
        name = _repository_file(code.co_filename)
        if name:
            _import_lines.setdefault(name, set()).add(frame.f_lineno)
            if _loading:
                _loading[1].executed(name, 1 << frame.f_lineno)
            elif code.co_name != "<module>":
                _prefix.executed(name, 1 << frame.f_lineno)
    elif event == "return" and _loading and frame is _loading[0]:
        _, record, before, _ = _loading
        _loading = None
        _share(record, before, code)
    return _collect


def _push(name: str) -> None:
    if _stack:
        _pause(_stack[-1])
    else:
        sys.settrace(None)
        if _import_session:
            _import_session.stop()
    bucket = _Bucket(name, _session(), _tally(opening=True))
    bucket.record.complete = _prefix.complete
    bucket.record.stable = _prefix.stable
    bucket.record.merge(_late)
    if (scope := _scope_history()) is not None:
        bucket.record.merge(scope)
    if _stack:
        # A plain dictionary has no hit counter. Collection inputs can survive the snapshot,
        # and a changed namespace can supply any nested computation, including a wider fixture.
        if _prefix.linked:
            bucket.record.via_link()
        bucket.record.directories.update(_prefix.directories)
        for path, digest in _prefix.reads.items():
            bucket.record.read(path, digest)
        if _changed():
            for parent in _stack:
                bucket.record.merge(parent.record)
    _stack.append(bucket)
    bucket.start()


def _pop() -> None:
    # Plain dictionaries have no hit signal. Even an earlier write could be
    # ongoing at the time of a later read: no matching close is audited.
    current = _stack[-1].record
    if any(_affects(edit, current.reads) for edit in current.edits):
        current.complete = False
    _pause(_stack[-1])
    bucket = _stack.pop()
    record = bucket.record
    if _stack:
        _stack[-1].record.merge(record)
    if bucket.name != "derive":
        files = _files.setdefault(bucket.name, set())
        if not record.complete or "." in record.reads:   # premerge does not index root-level additions
            files.add(FORKED)
        files.update(record.lines)
        files.update(record.reads)
        for name, lines in record.lines.items():
            ran = lines & _module_level(name)
            while ran:
                line = ran.bit_length() - 1
                _import_lines.setdefault(name, set()).add(line)
                ran ^= 1 << line
    if _stack:
        _stack[-1].start()
    else:
        if _import_session:
            _import_session.start()
        sys.settrace(_collect)


def observing(tool):
    return _stack and tool == sys.monitoring.COVERAGE_ID and sys.monitoring.get_tool(tool) == "coverage.py"


def tracing():
    """Coverage's trace function on Python without sysmon."""
    return _stack and _stack[-1].trace is not None and sys.gettrace() is _stack[-1].trace


def active():
    return (not _overrides and _owner == os.getpid() and _stack and isinstance(read_stamp._files, _Tee)
            and coverage.Coverage.current() is _stack[-1].session)


class _Local(derive_cache._Plain):
    """Like the argument key, but for comparisons within a process: even an unnamed function has
    an identity here. This encoding is never used as a shared key or unpickled."""

    def reducer_override(self, obj):
        if isinstance(obj, types.FunctionType):
            cells = tuple(cell.cell_contents for cell in obj.__closure__ or ())
            return tuple, ((id(obj), id(obj.__code__), obj.__defaults__, obj.__kwdefaults__, cells),)
        return super().reducer_override(obj)


def _fingerprint(value, checked=None):
    """A property is a memo of the owner state it actually observed, not any later state."""
    buffer = io.BytesIO()
    try:
        _Local(buffer, checked).dump(value)
    except Exception:
        return None
    return hashlib.sha256(buffer.getbuffer()).digest()


def _state(obj, checked=None):
    if not cached._plain.__wrapped__(type(obj)):
        return None
    return _fingerprint({k: v for k, v in vars(obj).items() if k not in derive_cache.memos(type(obj))}, checked)


def memoized(obj, name):
    """Only observed descriptor fills may be erased from keys."""
    entry = _property_fills.get((id(obj), name))
    return entry is not None and entry[0]() is obj and entry[1] == id(vars(obj)[name])


def _uncertain_property():
    record = _stack[-1].record if _stack else _loading[1] if _loading else _prefix
    record.complete = False


def _watch_properties(config):
    """Observe hits without changing the memoized object's identity. A data descriptor sees the reads
    that would otherwise go straight to the instance dictionary."""
    descriptor = functools.cached_property
    original = descriptor.__get__

    def scope():
        if _stack:
            return _stack[-1].properties
        return _loading[3] if _loading else None

    def owned(prop, obj):
        module = _repository_callable(_underlying(prop.func))
        return _source(type(obj).__module__).partition(".")[0] in OWN or module.partition(".")[0] in OWN

    filling = ContextVar("property_fill", default=False)

    def get(prop, obj, owner=None):
        global _loading
        if obj is None or not owned(prop, obj):
            return original(prop, obj, owner)
        local = scope()
        slot = id(obj), prop.attrname
        if id(obj) in _factories:
            ref, state = _factories[id(obj)]
            if ref is None or ref() is not obj or state is None or state != _state(obj):
                _uncertain_property()
        if prop.attrname not in vars(obj):
            # A property can itself be the outermost import-time filler.
            importing = not _stack and _loading is None
            if importing:
                _loading = None, _Record(), _tally(opening=True), {}
                _loading[1].merge(_prefix)
            producer = _stack[-1].record if _stack else _loading[1]
            state = _state(obj)
            token = filling.set(True)
            try:
                value = original(prop, obj, owner)
            finally:
                filling.reset(token)
                if importing:
                    _, _, before, _ = _loading
                    _loading = None
                    _share(producer, before)
            try:
                ref = weakref.ref(obj, lambda ref: _property_fills.pop(slot, None))
                _property_fills[slot] = ref, id(value), producer, state, _fingerprint(value)
            except TypeError:
                pass    # cannot track this owner: a later read takes the conservative branch
            return value
        if not memoized(obj, prop.attrname):
            _uncertain_property()
            return original(prop, obj, owner)
        producer = _property_fills[slot][2]
        record = _stack[-1].record if _stack else _loading[1] if _loading else _prefix
        # An internal fill is already in this recording: other work in the same computation can
        # legitimately mutate the owner. Validate at the boundaries that transfer a memo.
        if (producer is not record or filling.get() or id(obj) in _factories) and not _unchanged(obj, prop.attrname):
            _uncertain_property()
            return original(prop, obj, owner)
        if local is None:
            record.complete &= _transferable(producer, record)
            record.merge(producer)
            return original(prop, obj, owner)
        record.property_hit = True    # validate together with the other nested hits at pause
        if producer is not record and id(producer) not in local:
            record.merge(producer)
            local[id(producer)] = producer     # never retain the property owner or value
        return original(prop, obj, owner)

    def assign(prop, obj, value):
        vars(obj)[prop.attrname] = value
        if owned(prop, obj):
            _property_fills.pop((id(obj), prop.attrname), None)
            key = prop, id(obj)
            try:
                _overrides[key] = weakref.ref(obj, lambda ref: _overrides.pop(key, None))
            except TypeError:
                _overrides[key] = None     # no lifetime notification: remain conservative

    def delete(prop, obj):
        try:
            del vars(obj)[prop.attrname]
        except KeyError:
            raise AttributeError(prop.attrname) from None
        _property_fills.pop((id(obj), prop.attrname), None)
        _overrides.pop((prop, id(obj)), None)

    def undo():
        _overrides.clear()
        _property_fills.clear()
        del descriptor.__set__, descriptor.__delete__
        descriptor.__get__ = original

    descriptor.__get__, descriptor.__set__, descriptor.__delete__ = get, assign, delete
    config.add_cleanup(undo)


@contextmanager
def _cold(arguments):
    """Start with cold geometry and structural scopes. Property hits transfer the original fill instead."""
    from tensor_engine.defn import memo
    from tensor_engine.graph import Graph

    _, _, args, kwargs = arguments
    graphs = [obj for obj in (*args, *kwargs.values()) if isinstance(obj, Graph)]
    saved = [(g, g.geometry_memo) for g in graphs]
    token = memo._current.set(None)
    try:
        for graph, _ in saved:
            graph.geometry_memo = None
        yield
    finally:
        for graph, previous in saved:
            graph.geometry_memo = previous
        memo._current.reset(token)


@contextmanager
def capture(arguments):
    _push("derive")
    try:
        with _cold(arguments):
            yield _stack[-1].record
    finally:
        _pop()


def valid(record):
    return active() and isinstance(record, _Record) and bool(record.lines) and _holds(record)


def _unchanged(obj, name, checked=None):
    _, _, _, state, value = _property_fills[id(obj), name]
    return (state is not None and value is not None and _state(obj, checked) == state
            and _fingerprint(vars(obj)[name], checked) == value)


def keyable(obj, name, checked):
    """The retained value must still be the result of reading the same inputs as a cold caller."""
    slot = id(obj), name
    if slot in checked:
        return True
    checked.add(slot)     # recurse through the owner's fields and through returned values, once per memo
    if not memoized(obj, name) or not _unchanged(obj, name, checked):
        return False
    record = _property_fills[slot][2]
    if id(record) not in checked:
        if _stack and record is _stack[-1].record:
            _pause(_stack[-1])     # account for hits made since this bucket opened
            _stack[-1].start()
        if not _holds(record):
            return False
        checked.add(id(record))
    return True


def _holds(record):
    return record.complete and record.stable and _same_directory(record) and read_stamp.holds(read_stamp.REPO, record.stamp())


def _transferable(producer, consumer):
    return (not (producer.linked and consumer.mutated)
            and not (producer.directories and consumer.moved) and _same_directory(producer)
            and _unchanged_inputs(producer, consumer))


def _unchanged_inputs(producer, consumer):
    # A rename can transiently change every descendant and the containing listing.
    for edit in consumer.edits:
        if _affects(edit, producer.reads):
            return False
    return read_stamp.holds(read_stamp.REPO, producer.stamp())


def _same_directory(record):
    try:
        return not record.directories or record.directories == {os.getcwd()}
    except OSError:
        return False


def replay(record):
    _stack[-1].record.merge(record)
    read_stamp.merge(read_stamp.REPO, record.stamp())


def _remember_space(frame):
    space = frame.f_globals
    owner = _source(space.get("__name__"), frame.f_code)
    if owner.partition(".")[0] in OWN and owner not in MACHINERY:
        _path_loaded[id(space)] = space


def _snapshot(*, detect_only=False):
    """Only collection bindings are a restoration baseline. A late module may be temporarily patched
    even at unit teardown (a wider fixture); accumulate dependencies instead of restoring its values."""
    global _unregistered
    if detect_only and _unregistered:
        return True    # no namespace we can check for changes
    spaces = {i: space for i, space in _path_loaded.items() if i not in _namespaces}
    for name, module in list(sys.modules.items()):
        if detect_only and _initial_modules.get(name) == id(module):
            continue
        if not detect_only:
            _initial_modules[name] = id(module)
        if module is None or not issubclass(type(module), types.ModuleType):
            continue
        space = vars(module)
        if id(space) in _namespaces:
            continue
        owner = _source(name)
        if owner.partition(".")[0] in OWN and owner not in MACHINERY:
            spaces[id(space)] = space
    if detect_only:
        # Keep watching the namespace even if removed from sys.modules: aliases can survive.
        spaces.update((i, state[0]) for i, state in _late_spaces.items())
    changed = False
    for identity, space in spaces.items():
        if detect_only:
            previous = _late_spaces.get(identity)
            if previous is not None and not _different(*previous):
                continue
            changed = True
            if previous is None and isinstance(path := space.get("__file__"), str):
                if (name := _repository_file(path)) in _late_exec:
                    _late_exec.remove(name)
        elif getattr(space.get("__spec__"), "_initializing", False):
            continue
        target = _late_spaces if detect_only else _namespaces
        target[identity] = space, dict(space), {k: copy for k, v in space.items()
                                               if (copy := _contents(v)) is not None}
    if detect_only and _late_exec:
        _unregistered = True
    return changed or _unregistered


def _contents(value):
    """Shallow membership, preserving order and weak semantics without assuming a subclass constructor."""
    cls = type(value)
    if issubclass(cls, weakref.WeakSet):
        return weakref.WeakSet(value)
    if issubclass(cls, weakref.WeakKeyDictionary):
        return weakref.WeakKeyDictionary(value)
    if issubclass(cls, weakref.WeakValueDictionary):
        return weakref.WeakValueDictionary(value)
    if issubclass(cls, MutableMapping):
        return dict(value)
    if issubclass(cls, MutableSequence):
        return list(value)
    if issubclass(cls, MutableSet):
        return set(value)
    return None


def _same(container, copy) -> bool:
    """Whether a container still holds its copy's members (by identity)."""
    if isinstance(copy, Mapping):
        return len(container) == len(copy) and all(k is key and v is value
                                                   for (k, v), (key, value) in zip(container.items(), copy.items()))
    return len(container) == len(copy) and all(a is b for a, b in zip(container, copy)) if isinstance(copy, list) \
        else {id(member) for member in container} == {id(member) for member in copy}


def _different(current, space, contents):
    return not _same(current, space) or any(not _same(space[key], copy) for key, copy in contents.items())


def _changed():
    return any(_different(*state) for state in _namespaces.values())


def _reset() -> None:
    """Each module's namespace as `_snapshot` took it."""
    for current, space, contents in _namespaces.values():
        for key in current.keys() - space.keys():
            del current[key]
        for key, value in space.items():
            if current.get(key) is not value:
                current[key] = value
        for key, copy in contents.items():
            if not _same(space[key], copy):
                space[key].clear()
                if isinstance(copy, list):
                    space[key].extend(copy)
                elif isinstance(copy, (set, weakref.WeakSet)):
                    for value in copy:
                        space[key].add(value)
                else:
                    space[key].update(copy)


@pytest.hookimpl(tryfirst=True)
def pytest_load_initial_conftests(early_config):
    if DIR is None:
        raise pytest.UsageError("tests.map_mode needs TE_COVERAGE_MAP (the directory its records go to)")
    if early_config.pluginmanager.hasplugin("_cov") or sys.gettrace() is not None:
        raise pytest.UsageError("tests.map_mode needs its own tracer: drop the --cov options")
    global _import_session, _collector
    _collector = threading.get_ident()
    if hasattr(sys, "monitoring"):
        os.environ["COVERAGE_CORE"] = "sysmon"
        _import_session = _session()
        _import_session.start()
    sys.addaudithook(_children)
    read_stamp.install()
    read_stamp._files = _Tee(read_stamp._files)
    _watch_caches()
    _watch_properties(early_config)
    early_config.add_cleanup(_unwatch_caches)
    previous = threading.gettrace()
    threading.settrace(_other_thread)
    early_config.add_cleanup(lambda: threading.settrace(previous))
    sys.settrace(_collect)


def pytest_configure(config):
    global _owner
    _owner = os.getpid()
    os.environ["COVERAGE_CORE"] = "sysmon"
    derive_cache.recorder = sys.modules[__name__]
    site = Path(tempfile.mkdtemp())     # Python children journal their reads (`disk_cache.SITECUSTOMIZE`)
    (site / "sitecustomize.py").write_text(disk_cache.SITECUSTOMIZE)
    os.environ["PYTHONPATH"] = os.pathsep.join([str(site), str(read_stamp.REPO),
                                                *filter(None, [os.environ.get("PYTHONPATH")])])
    import tensor_engine
    for module in pkgutil.walk_packages(tensor_engine.__path__, "tensor_engine."):
        importlib.import_module(module.name)


@pytest.hookimpl(tryfirst=True)
def pytest_collection(session):
    global _collecting
    _collecting = True


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(fixturedef, request):
    if fixturedef.scope == "function":
        return (yield)
    _push(f"fixture:{fixturedef.argname}@{fixturedef.baseid}")
    try:
        return (yield)
    finally:
        _pop()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    unit = schedule.unit_of(item.nodeid)
    if not _namespaces:
        _snapshot()     # after collection: what the test modules set up at import is kept
    if not _stack or _stack[-1].name != f"unit:{unit}":
        _push(f"unit:{unit}")
    journal = Path(tempfile.mkstemp(suffix=".reads")[1])
    os.environ[read_stamp.JOURNAL] = str(journal)
    try:
        result = yield
    finally:
        del os.environ[read_stamp.JOURNAL]
        _journal(journal)
        journal.unlink()
        last = nextitem is None or schedule.unit_of(nextitem.nodeid) != unit
        if last:
            _pop()
            _reset()
    if last:
        _complete.add(unit)     # (not on an interrupt: a partial record is no record)
    return result


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_teardown(item):
    """The wider fixtures the test used, those `getfixturevalue` asked for included (before teardown drops them)."""
    request = getattr(item, "_request", None)
    for fixture in request._fixture_defs.values() if request else ():
        if fixture.scope != "function":
            _users.setdefault(f"{fixture.argname}@{fixture.baseid}", set()).add(schedule.unit_of(item.nodeid))


def pytest_sessionfinish(session):
    while _stack:
        _pop()
    sys.settrace(None)
    if _import_session:
        _import_session.stop()
        imported = _import_session.get_data()
        for path in imported.measured_files():
            if name := _relative(path):
                _import_lines.setdefault(name, set()).update(imported.lines(path) or ())
    derive_cache.recorder = None
    worker = os.environ.get("PYTEST_XDIST_WORKER", "controller")
    DIR.mkdir(parents=True, exist_ok=True)

    def listed(kind):
        return {key.split(":", 1)[1]: sorted(files) for key, files in _files.items() if key.startswith(kind)}
    data = {"units": {unit: files for unit, files in listed("unit:").items() if unit in _complete},
            "fixtures": listed("fixture:"),
            "users": {fixture: sorted(units) for fixture, units in _users.items()},
            "import_lines": {name: sorted(lines) for name, lines in _import_lines.items()},
            "import_reads": {module: sorted(reads) for module, reads in _import_reads.items()}}
    path = DIR / f"{worker}-{os.getpid()}.json"
    path.with_suffix(".tmp").write_text(json.dumps(data), encoding="utf-8")
    os.replace(path.with_suffix(".tmp"), path)
