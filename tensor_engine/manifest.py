"""A derivation's manifest: everything it may have read, by content, recorded while it runs (`recording`), and the
check that all of it is unchanged (`stale`), so a stored derivation is reused only when nothing it depends on changed.

Channels (each a dict of item -> hex digest):
* code: every code object run (`sys.monitoring`), by its outermost function's fingerprint (code with nested constants,
  defaults, closure); code compiled from strings by its class's definition; code no function holds by its file;
* names: the names and string constants of the code run and of every function met, the inputs' strings and those of
  every value they name, to a fixed point; every module namespace (and every engine class's, and every other class's
  met outside installed packages) entry under one of them, and every class's special methods, by deep content (by
  reference in installed packages, which their versions pin); an enum member by its name and value;
* classes: the definition (`fingerprint.class_definition`) of every class with an instance in the inputs, the output
  or a value read;
* files: every file opened for reading, listed, imported or holding code run (audit events `open`, `os.listdir`,
  `os.scandir`, `import`, `ctypes.dlopen`), every file the engine read in this process before (`LEDGER`), and the
  whole file of every loaded module outside the engine and installed packages (`_sources`), by content; imports that
  failed, as still failing;
* libraries: every file mapped into the process (`/proc/self/maps`: the compiled core, HiGHS, the BLAS), by content;
* environ: each `os.environ` key read, and each the engine read in this process before (`LEDGER`; through a noting
  mapping; not by a module's import, whose reads are its own wherever the import happens), and every variable a native
  library reads (`NATIVE`), by value digest only;
* platform: interpreter (version, implementation, bytecode magic, flags), `PYTHONHASHSEED` and a string's hash under
  the seed in force, module versions, HiGHS, BLAS and OpenMP thread counts, the CPU dispatch level numpy and torch
  report.

What a memo spared the run (a functools cache, a cached property, a declared memo) is still covered, so no warm process
stores a manifest a cold one would extend: its code by name from the code that read the memo (as a run with the memo
empty would reach it), its file and environment reads by the ledger.

A recorded item must match now; an item present now but absent then (a module or library loaded since) is not read:
assumed, and tested only by the acceptance gate: the derive path does not branch on what the process has loaded or on
a file's existence alone (``os.stat`` has no audit event); it orders nothing by address and reads no clock; it reads
``os.environ`` through ``os``, not a reference taken before; it reaches engine module attributes by names its code
holds, not names built at run time; it changes no state outside the engine (numpy's RNG, ``warnings`` filters); an
installed package's state is its version's (read by reference: its context variables, such as numpy's error state, by
type)."""
from __future__ import annotations

import contextlib
import contextvars
import ctypes
import functools
import hashlib
import importlib
import importlib.machinery
import importlib.util
import os
import platform
import sys
import sysconfig
import time
import types
import warnings

from .fingerprint import Fingerprint, Unhashable, class_definition, code_digest, code_names, functions_in, generated, \
    heap_type, memo, reference, RUNTIME

ENGINE = __name__.rsplit(".", 1)[0]
ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
NATIVE = ("OMP_", "OPENBLAS_", "MKL_", "GOTO_", "KMP_", "HIGHS_")      # read by C getenv, past `os.environ`
MAPS = "/proc/self/maps"
TOOL = "derivation cache"     # its sys.monitoring tool name
_TOOLS = (3, 4)     # free sys.monitoring tool ids (0-2 and 5 are the debugger's, coverage's, profiler's, optimizer's)


def off_reason() -> str | None:
    """Why no manifest can be trusted in this process (None: one can)."""
    try:
        with open(MAPS, "rb") as maps:
            maps.read(1)
    except OSError as error:
        return f"{MAPS} is unreadable ({error.strerror}): the libraries a derivation ran cannot be read"
    seed = os.environ.get("PYTHONHASHSEED", "")
    if not seed.isdigit():
        return ("PYTHONHASHSEED is not pinned: string-set iteration order differs per process, so no stored derivation "
                "can be trusted")
    if (int(seed) == 0) != (sys.flags.hash_randomization == 0):
        return "PYTHONHASHSEED was set after the interpreter started: it is not the seed in force"
    if all(sys.monitoring.get_tool(tool) not in (None, TOOL) for tool in _TOOLS):
        return "no free sys.monitoring tool id: the code a derivation runs cannot be recorded"
    return None


# ---------------------------------------------------------------------------------------------------------------------
# recording
# ---------------------------------------------------------------------------------------------------------------------

class Recorder:
    """What one derivation read while it ran."""

    def __init__(self):
        self.codes: dict[types.CodeType, None] = {}
        self.read: dict[str, None] = {}         # absolute paths opened for reading
        self.written: dict[str, None] = {}
        self.listed: dict[str, None] = {}
        self.imported: dict[str, None] = {}
        self.environ: dict[str, str | None] = {}    # key -> its value's digest at first read (None: unset)
        self.broken: str | None = None      # a read no channel can hold

    def _audit(self, event: str, args: tuple) -> None:
        if event == "open":
            path, mode, flags = args
            if isinstance(path, int):
                self.broken = self.broken or "a file descriptor was opened (its file is unknown)"
                return
            path = os.path.abspath(os.fsdecode(path))
            writes = (flags or 0) & os.O_ACCMODE != os.O_RDONLY if mode is None else not ("r" in mode or "+" in mode)
            reads = mode is None and (flags or 0) & os.O_ACCMODE != os.O_WRONLY or mode is not None and (
                "r" in mode or "+" in mode)
            if reads:
                self.read[path] = None
            if writes or mode is not None and "+" in mode:
                self.written[path] = None
        elif event in ("os.listdir", "os.scandir"):
            path = args[0]
            if isinstance(path, int):
                self.broken = self.broken or "a directory was listed by descriptor"
                return
            self.listed[os.path.abspath(os.fsdecode(path if path is not None else "."))] = None
        elif event == "import":
            self.imported[args[0]] = None
        elif event == "ctypes.dlopen" and args[0]:
            self.read[os.path.abspath(os.fsdecode(args[0]))] = None


_ACTIVE: list[Recorder] = []
# what engine code read outside a recording since the engine was imported, and what every recording read: a memo's
# value (a functools cache, a cached property, a declared memo) may rest on it, so every manifest holds it
LEDGER = memo(Recorder())
MACHINERY = frozenset(f"{ENGINE}.{name}" for name in ("manifest", "fingerprint", "encoding", "derivation_cache"))


def _reader(frame) -> Recorder | None:
    """The recorder a read from ``frame`` goes to: the recording's; outside one, the ledger where the innermost engine
    code reading is the engine's own (not this cache's) and no import is under way; else none."""
    if _ACTIVE:
        return _ACTIVE[0]
    while frame is not None and frame.f_globals.get("__name__", "").split(".")[0] != ENGINE:
        frame = frame.f_back
    return LEDGER if frame is not None and frame.f_globals["__name__"] not in MACHINERY else None


def _audit(event: str, args: tuple) -> None:
    if event in ("open", "os.listdir", "os.scandir", "import", "ctypes.dlopen") and (
            event == "import" and _ACTIVE or event != "import" and not _importing()):
        recorder = _reader(sys._getframe(1))
        if recorder is None:
            return
        try:
            recorder._audit(event, args)
        except Exception as error:      # an audit hook's exception would fail the audited call
            recorder.broken = recorder.broken or f"an unreadable {event} event ({error!r})"


sys.addaudithook(_audit)


def _importing() -> bool:
    """Whether a module is being imported: its import-time reads are the import's (as are those of a module imported
    before the derive), not the derive's."""
    frame = sys._getframe(2)
    while frame is not None:
        if frame.f_code.co_filename == "<frozen importlib._bootstrap>":
            return True
        frame = frame.f_back
    return False


class _Environ(os._Environ):
    """`os.environ`, sharing its data, noting each key read (`_reader`) by its value's digest."""

    def __init__(self, real: os._Environ):
        vars(self).update(vars(real))

    def _note(self, key) -> None:
        recorder = _reader(sys._getframe(2))
        if recorder is not None and key not in recorder.environ and not _importing():
            try:
                value = super().__getitem__(key)
            except KeyError:
                value = None
            recorder.environ[key] = None if value is None else hashlib.sha256(value.encode()).hexdigest()

    def __getitem__(self, key):
        self._note(key)
        return super().__getitem__(key)

    def __iter__(self):
        keys = list(super().__iter__())
        for key in keys:
            self._note(key)
        return iter(keys)

    def __setitem__(self, key, value):
        self._note(key)
        super().__setitem__(key, value)

    def __delitem__(self, key):
        self._note(key)
        super().__delitem__(key)


os.environ = _Environ(os.environ)


def _tool() -> int:
    for tool in _TOOLS:
        if sys.monitoring.get_tool(tool) == TOOL:
            return tool
        if sys.monitoring.get_tool(tool) is None:
            sys.monitoring.use_tool_id(tool, TOOL)
            return tool
    raise RuntimeError("no free sys.monitoring tool id")


def active() -> bool:
    """Whether a recording is under way."""
    return bool(_ACTIVE)


@contextlib.contextmanager
def recording():
    """Record what the code inside reads (one recording at a time)."""
    if _ACTIVE:
        raise RuntimeError("manifest recordings do not nest")
    recorder, mon = Recorder(), sys.monitoring
    tool, events = _tool(), mon.events.PY_START | mon.events.PY_RESUME

    def run(code, offset):
        recorder.codes[code] = None
        return mon.DISABLE
    mon.register_callback(tool, mon.events.PY_START, run)
    mon.register_callback(tool, mon.events.PY_RESUME, run)
    _ACTIVE.append(recorder)
    mon.restart_events()
    mon.set_events(tool, events)
    try:
        yield recorder
    finally:
        mon.set_events(tool, 0)
        _ACTIVE.clear()
        LEDGER.read |= recorder.read
        LEDGER.listed |= recorder.listed
        LEDGER.environ = recorder.environ | LEDGER.environ


# ---------------------------------------------------------------------------------------------------------------------
# channels: each computed the same way when recorded and when checked
# ---------------------------------------------------------------------------------------------------------------------

def _hex(data: bytes) -> str:
    return data.hex()


# stat key -> (content digest, when it was hashed); `derivation_cache` keeps it across processes
FILE_DIGESTS: dict[str, tuple[str, int]] = memo({})
# a digest is reused for a file last changed this long before it was hashed (git's racy-entry rule: a write in the
# same coarse clock tick as the hashing keeps the stat key)
RACY_NS = 2_000_000_000


def file_digest(path: str) -> str:
    """A file's content digest, or its absence; a directory by its sorted entries and their kinds."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return "absent"
    except OSError as error:
        raise Unhashable(f"{path}: {error.strerror}") from error
    if os.path.isdir(path):
        with os.scandir(path) as entries:
            listing = sorted((e.name, e.is_dir()) for e in entries)
        return hashlib.sha256(repr(listing).encode()).hexdigest()
    key = f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}"
    found = FILE_DIGESTS.get(key)
    if found is None or st.st_ctime_ns > found[1] - RACY_NS:
        hashed_at, h = time.time_ns(), hashlib.sha256()
        try:
            with open(path, "rb") as f:
                while block := f.read(1 << 20):
                    h.update(block)
        except OSError as error:
            raise Unhashable(f"{path}: {error.strerror}") from error
        found = FILE_DIGESTS[key] = (h.hexdigest(), hashed_at)
    return found[0]


@functools.cache
def _roots() -> tuple[tuple[str, str], ...]:
    """Directories a portable path is written relative to, longest first (fixed for the process)."""
    roots = {"engine": os.path.dirname(ENGINE_DIR), "prefix": sys.prefix, "base": sys.base_prefix}
    return tuple(sorted(((label, os.path.realpath(path) + os.sep) for label, path in roots.items()),
                        key=lambda root: -len(root[1])))


def portable(path: str) -> str:
    path = os.path.realpath(path)
    for label, root in _roots():
        if path.startswith(root):
            return f"<{label}>/{path[len(root):]}"
    return path


def local(path: str) -> str:
    if path.startswith("<"):
        label, rest = path[1:].split(">/", 1)
        return os.path.join(dict(_roots())[label], rest)
    return path


def _mapped() -> dict[str, int]:
    """Every file mapped executable into this process (its shared objects) -> its inode."""
    found = {}
    with open(MAPS) as maps:
        for line in maps:
            fields = line.split(maxsplit=5)
            if len(fields) == 6 and "x" in fields[1] and fields[5].startswith("/") and fields[4] != "0":
                found[fields[5].rstrip("\n")] = int(fields[4])
    return found


def library_digest(path: str, inode: int | None) -> str:
    """A library's content: the mapped file's when it is mapped (``inode``), else the file a load would map."""
    if path.endswith(" (deleted)"):
        raise Unhashable(f"{path}: mapped, deleted from disk")
    if inode is not None and os.stat(path).st_ino != inode:
        raise Unhashable(f"{path}: mapped, since replaced on disk")
    return file_digest(path)


def _module_of_file() -> dict[str, str]:
    found = {}
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if isinstance(path, str) and name.split(".")[0] == ENGINE:
            found[os.path.realpath(path)] = name
    return found


def _sources() -> list[str]:
    """The file of every loaded module outside the engine and installed packages, whole: their code may be reached by
    names built at run time or held only as a value, which the name closure does not follow."""
    return [os.path.abspath(path) for name, module in list(sys.modules.items())
            if isinstance(module, types.ModuleType) and name.split(".")[0] != ENGINE and not _installed(module)
            and isinstance(path := getattr(module, "__file__", None), str)]


def _holder(value, qualname: str):
    """The function ``value`` holds (`_functions`) whose code is ``qualname``'s, else None."""
    return next((f for f in functions_in(value) if f.__code__.co_qualname == qualname), None)


def _resolve(module: str, qualname: str):
    """The function ``module``'s ``qualname`` names now (None: none)."""
    owner = sys.modules.get(module)
    if owner is None:
        return None
    *path, last = qualname.split(".")
    for part in path:
        owner = vars(owner).get(part) if isinstance(owner, (type, types.ModuleType)) else None
        if owner is None:
            return None
    return _holder(vars(owner).get(last), qualname) if isinstance(owner, (type, types.ModuleType)) else None


def _resolve_class(ref: str):
    module, qualname = ref.split(":", 1)
    owner = sys.modules.get(module)
    for part in qualname.split("."):
        owner = vars(owner).get(part) if isinstance(owner, (type, types.ModuleType)) else None
    return owner if isinstance(owner, type) else None


def _function_digest(function) -> tuple[str, Fingerprint]:
    f = Fingerprint().add(function)
    return _hex(f.digest()), f


def _classes(modules) -> dict[str, type]:
    """Every class the named modules define (nested ones too), by reference."""
    found = {}
    for name in modules:
        module = sys.modules.get(name)
        if not isinstance(module, types.ModuleType):
            continue
        stack = [v for v in list(vars(module).values()) if isinstance(v, type) and v.__module__ == name]
        while stack:
            cls = stack.pop()
            if reference(cls) not in found:
                found[reference(cls)] = cls
                stack.extend(v for v in list(vars(cls).values()) if isinstance(v, type) and v.__module__ == name)
    return found


def _engine_classes() -> dict[str, type]:
    return _classes(name for name in list(sys.modules) if name.split(".")[0] == ENGINE)


def _sourced(classes) -> dict[str, type]:
    """The classes defined outside installed packages, by reference."""
    return {reference(c): c for c in classes if (m := sys.modules.get(c.__module__)) is not None and not _installed(m)}


@functools.cache
def _stdlib() -> tuple[str, ...]:
    return tuple(os.path.realpath(sysconfig.get_path(kind)) + os.sep for kind in ("stdlib", "platstdlib"))


def _installed(module: types.ModuleType) -> bool:
    """Whether ``module`` belongs to an installed package or the standard library (pinned by its version or the
    interpreter's), not to the engine or a source tree."""
    if module.__name__.split(".")[0] == ENGINE:
        return False
    path = getattr(module, "__file__", None)
    if not isinstance(path, str):
        return True     # builtin or frozen
    path = os.path.realpath(path)
    return "site-packages" in path.split(os.sep) or "dist-packages" in path.split(os.sep) or path.startswith(_stdlib())


def _shallow(value) -> str:
    """An installed package's attribute, by reference: a function by its code, a class or module by name, anything else
    by its type (the package's version pins its data; a module's loop variables can differ per process)."""
    if type(value) is types.FunctionType:
        return f"function {reference(value)} {code_digest(value.__code__).hex()}"
    if isinstance(value, type):
        return "class " + reference(value)
    if isinstance(value, types.ModuleType):
        return "module " + value.__name__
    if isinstance(value, types.BuiltinFunctionType):
        return f"builtin {value.__module__}:{value.__qualname__}"
    return "instance " + reference(type(value))


def _namespaces(classes: dict[str, type], held: set[str]) -> dict[str, tuple[dict, bool]]:
    """The namespaces a derivation may read, by name -> (namespace, deep): every engine module's and class's, every
    installed module's (by reference), and those of the other modules in ``held`` (holding code run or a function
    met; no other code reaches them)."""
    found = {}
    for name, module in list(sys.modules.items()):
        if isinstance(module, types.ModuleType) and module.__name__ == name:     # not an alias (scipy's extensions)
            installed = _installed(module)
            if installed or name in held or name.split(".")[0] == ENGINE:
                found[name] = (vars(module), not installed)
    for ref, cls in classes.items():
        found[ref] = (vars(cls), True)
    return found


def _keys(namespace: dict, names: set[str], ns: str) -> list[str]:
    """Namespace ``ns``'s keys under ``names``, and a class's special methods (the runtime calls them, by no name in the
    code: ``a ** b``, ``x in c``); not a module's submodules (import-system state) or `RUNTIME`'s."""
    module = None if ":" in ns else ns
    special = {key for key in namespace if key[:2] == key[-2:] == "__"} if module is None else set()
    return [key for key in sorted(namespace.keys() & names | special) if key not in RUNTIME and not (
        isinstance(value := namespace[key], types.ModuleType) and module is not None
        and value.__name__ == f"{module}.{key}")]


def _entries(namespace: dict, keys: list[str], deep: bool, ns: str) -> dict[str, tuple[str, Fingerprint]]:
    """Namespace ``ns``'s entries ``keys`` -> (digest, what its walk met; nothing for a shallow one)."""
    found = {}
    for key in keys:
        if deep:
            f = _deep(Fingerprint(), _read(namespace[key], ns), f"{ns}.{key}")
            found[key] = (_hex(f.digest()), f)
        else:
            found[key] = (_shallow(namespace[key]), Fingerprint())
    return found


def _read(value, ns: str):
    """A namespace entry as read: an engine ``ContextVar`` by its name and its default (read where it is unset); a value
    set is a key input (`derivation_cache._ambient`) or a memo."""
    if type(value) is not contextvars.ContextVar or ns.split(".")[0] != ENGINE:
        return value
    try:
        return "contextvar", value.name, contextvars.Context().run(value.get)
    except LookupError:         # no default
        return "contextvar", value.name


def _deep(f: Fingerprint, value, where: str) -> Fingerprint:
    try:
        return f.add(value)
    except Unhashable as error:
        raise Unhashable(f"{where}: {error}") from None


def _content(namespace: dict, keys: list[str], deep: bool, ns: str) -> str:
    """One digest of namespace ``ns``'s entries ``keys``: objects they share walked once, unlike their own digests."""
    f = Fingerprint()
    for key in keys:
        f.add(key)
        _deep(f, _read(namespace[key], ns), f"{ns}.{key}") if deep else f.add(_shallow(namespace[key]))
    return _hex(f.digest())


def _platform() -> dict[str, str]:
    """Interpreter, seed, thread counts and CPU dispatch level."""
    found = {
        "interpreter": repr((sys.version, sys.implementation.name, sys.implementation.cache_tag,
                             importlib.util.MAGIC_NUMBER.hex(), sys.platform, platform.machine(), sys.byteorder,
                             sys.maxsize, sys.flags.optimize, sys.flags.hash_randomization)),
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED", ""),
        "string hash": repr(hash("tensor-engine")),      # the seed in force, which a variable set later is not
        "cpus": repr(sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()),
    }
    highspy = sys.modules.get("highspy")
    if highspy is not None:
        found["highs threads"] = repr(highspy.Highs().getOptionValue("threads"))
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        umath = numpy._core._multiarray_umath
        found["numpy cpu"] = repr((sorted(umath.__cpu_features__.items()), umath.__cpu_baseline__,
                                   umath.__cpu_dispatch__))
    torch = sys.modules.get("torch")
    if torch is not None:
        found["torch cpu"] = repr((torch.backends.cpu.get_cpu_capability(), torch.get_num_threads(),
                                   torch.get_num_interop_threads()))
    for path in _mapped():
        found.update(_native_threads(path))
    return found


# (library basename fragment, symbol) -> the thread count a BLAS or OpenMP runtime reports
_THREAD_SYMBOLS = (("openblas", "openblas_get_num_threads"), ("openblas", "openblas_get_num_threads64_"),
                   ("openblas", "scipy_openblas_get_num_threads64_"), ("mkl_rt", "MKL_Get_Max_Threads"),
                   ("gomp", "omp_get_max_threads"), ("iomp", "omp_get_max_threads"),
                   ("blis", "bli_thread_get_num_threads"))


def _native_threads(path: str) -> dict[str, str]:
    base = os.path.basename(path)
    found = {}
    for fragment, symbol in _THREAD_SYMBOLS:
        if fragment in base and ".so" in base:
            try:
                function = getattr(ctypes.CDLL(path, mode=os.RTLD_NOLOAD | os.RTLD_LAZY), symbol)
            except (OSError, AttributeError):
                continue
            function.restype = ctypes.c_int
            found[f"threads {portable(path)}:{symbol}"] = str(function())
    return found


def _native_environ() -> str:
    native = sorted((k, hashlib.sha256(v.encode()).hexdigest()) for k, v in os.environ.items()
                    if k.startswith(NATIVE))
    return hashlib.sha256(repr(native).encode()).hexdigest()


def _versions() -> dict[str, str]:
    return {name: version for name, module in list(sys.modules.items())
            if isinstance(version := getattr(module, "__version__", None), str)}


# ---------------------------------------------------------------------------------------------------------------------
# the manifest
# ---------------------------------------------------------------------------------------------------------------------

def manifest(recorder: Recorder, inputs: Fingerprint, outputs: dict[type, None]) -> dict:
    """The manifest of what ``recorder`` saw, given the inputs' fingerprint and the classes the output holds (raises
    `Unhashable` where a read has no content)."""
    with _quiet():
        return _manifest(recorder, inputs, outputs)


@contextlib.contextmanager
def _quiet():
    """Reading every namespace entry trips modules' deprecation warnings: none is the user's."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _manifest(recorder: Recorder, inputs: Fingerprint, outputs: dict[type, None]) -> dict:
    if recorder.broken:
        raise Unhashable(recorder.broken)
    if recorder.written.keys() & recorder.read.keys():
        raise Unhashable(f"read a file it wrote: {sorted(recorder.written.keys() & recorder.read.keys())[0]}")
    # a module's bytecode cache is not read for content: the code it holds is the code channel's
    files = {path: None for path in [*recorder.read, *recorder.listed, *LEDGER.read, *LEDGER.listed, *_sources()]
             if not (path.endswith(".pyc") and os.path.basename(os.path.dirname(path)) == "__pycache__")}
    modules, real = _module_of_file(), functools.cache(os.path.realpath)     # paths fixed while it is taken
    code, names, classes, held = {}, set(inputs.strings), dict(inputs.classes) | dict(outputs), set(inputs.modules)
    # code compiled from a string run here (its compiler ran here too, so the string is a function of what is recorded)
    compiled = {n for c in recorder.codes if generated(c) and c.co_name == "<module>" for n in _nested(c)}
    classes.update(dict.fromkeys(_generated_owners([c for c in recorder.codes if generated(c) and c not in compiled])))
    for c in recorder.codes:
        names |= code_names(c)
        if c.co_filename.startswith("<frozen") or generated(c):
            continue
        outer = c.co_qualname.split(".<locals>.")[0]
        module = modules.get(real(c.co_filename))
        function = None if module is None or outer == "<module>" else _resolve(module, outer)
        if function is None:
            files[os.path.abspath(c.co_filename)] = None
        else:
            code[f"{module}:{outer}"], f = _function_digest(function)
            names |= f.strings
            classes.update(f.classes)
            held |= f.modules
    by_file = {real(path): name for name, module in list(sys.modules.items())
               if isinstance(path := getattr(module, "__file__", None), str)}
    held |= {by_file.get(real(c.co_filename)) for c in recorder.codes}
    engine_classes, namespaces, entries, pending = _engine_classes(), {}, {}, names
    # to a fixed point: the names read; the namespaces of the modules of the code run and of every function met (which
    # their code reads), and of every class met outside installed packages (whose methods its instances run)
    while added := {ns: v for ns, v in _namespaces(engine_classes | _sourced(classes), held).items()
                    if ns not in namespaces}:
        namespaces |= added
        while pending or added:
            new = set()
            for ns, (namespace, deep) in namespaces.items():
                looked = names if ns in added else pending
                keys = [k for k in _keys(namespace, looked, ns) if k not in entries.get(ns, ())]
                for key, (value, f) in _entries(namespace, keys, deep, ns).items():
                    entries.setdefault(ns, {})[key] = value
                    new |= f.strings
                    classes.update(f.classes)
                    held |= f.modules
            added, pending = {}, new - names
            names |= pending
    loaded = set(sys.modules)
    mapped = _mapped()
    return {
        "platform": _platform() | {"native environ": _native_environ()},
        "versions": _versions(),
        "environ": LEDGER.environ | recorder.environ,
        "imports": sorted(m for m in recorder.imported if m in loaded),
        "failed imports": sorted(m for m in recorder.imported if m not in loaded),
        "code": code,
        "names": sorted(names),
        "scanned": sorted(namespaces),
        "namespaces": entries,
        "content": {ns: _content(namespaces[ns][0], sorted(keys), namespaces[ns][1], ns)
                    for ns, keys in entries.items()},
        "classes": {reference(cls): _class_digest(cls) for cls in classes},
        "files": {portable(path): file_digest(path) for path in files},
        "libraries": {portable(path): library_digest(path, inode) for path, inode in mapped.items()},
    }


def _nested(code: types.CodeType) -> list[types.CodeType]:
    return [code, *(n for c in code.co_consts if type(c) is types.CodeType for n in _nested(c))]


def _generated_owners(codes: list[types.CodeType]) -> list[type]:
    """The classes holding ``codes`` (compiled from strings: dataclass, namedtuple methods), a class's bases included
    (a namedtuple it derives from), outside installed packages (pinned by their versions); raises `Unhashable` for code
    no class holds."""
    found, left = {}, set(codes)
    for scope in (_engine_classes, lambda: _classes(list(sys.modules))):
        if not left:
            break
        for cls in {base: None for cls in scope().values() for base in cls.__mro__}:
            for value in list(vars(cls).values()):
                for function in functions_in(value):
                    if function.__code__ in left:
                        left.discard(function.__code__)
                        found[cls] = None
    if left:
        raise Unhashable(f"code compiled from a string outside any class: {next(iter(left)).co_qualname}")
    return [cls for cls in found if not _installed(sys.modules[cls.__module__])]


def _class_digest(cls: type) -> str:
    if heap_type(cls) and _resolve_class(reference(cls)) is not cls:
        raise Unhashable(f"class {reference(cls)} is not reachable by its name")
    return _hex(class_definition(cls))


def stale(manifest: dict) -> str | None:
    """The first recorded item that differs now (None: every one matches, a hit)."""
    try:
        with _quiet():
            return _stale(manifest)
    except Unhashable as error:
        return f"unhashable now: {error}"


def _stale(m: dict) -> str | None:
    now = _platform() | {"native environ": _native_environ()}
    for key, value in m["platform"].items():
        if now.get(key, value if key.startswith(("threads ", "torch ")) else None) != value:  # a runtime not loaded
            return f"platform {key}: changed"
    for key, value in m["environ"].items():
        current = os.environ.get(key)
        if (None if current is None else hashlib.sha256(current.encode()).hexdigest()) != value:
            return f"environ {key}: changed"
    # the modules holding recorded content, loaded as the derive found them (one it imported lazily may not be yet)
    held = {key.split(":")[0] for key in [*m["code"], *m["classes"], *(k for k, v in m["namespaces"].items() if v)]}
    failed = {}
    for name in [*m["imports"], *sorted(held - sys.modules.keys())]:
        try:
            importlib.import_module(name)
        except Exception as error:
            failed[name] = error
    for name, error in failed.items():
        if name not in sys.modules:     # not loaded by a later import either (as an extension's shared module is)
            return f"import {name}: fails now ({error!r})"
    for name in m["failed imports"]:
        if name in sys.modules or _findable(name):
            return f"import {name}: succeeds now"
    versions = _versions()
    for key, value in m["versions"].items():
        if versions.get(key, value) != value:
            return f"version of {key}: changed"
    for key, value in m["files"].items():
        if file_digest(local(key)) != value:
            return f"file {key}: changed"
    mapped = {portable(path): (path, inode) for path, inode in _mapped().items()}
    for key, value in m["libraries"].items():
        path, inode = mapped.get(key, (local(key), None))
        if library_digest(path, inode) != value:
            return f"library {key}: changed"
    for key, value in m["code"].items():
        function = _resolve(*key.split(":", 1))
        if function is None or _function_digest(function)[0] != value:
            return f"code {key}: changed"
    scanned = {ref: cls for ref in m["scanned"] if ":" in ref and (cls := _resolve_class(ref)) is not None}
    names, namespaces = set(m["names"]), _namespaces(_engine_classes() | scanned, set(m["scanned"]))
    for ns in m["scanned"]:
        if ns not in namespaces:
            if ":" in ns and ns.split(":")[0] in sys.modules:
                return f"class {ns}: gone"
            continue        # a module not loaded now, none of whose entries was recorded
        namespace, deep = namespaces[ns]
        recorded = m["namespaces"].get(ns, {})
        if ":" not in ns and "__getattr__" in namespace:       # a module making names on first access (PEP 562)
            for key in recorded.keys() - namespace.keys():
                getattr(sys.modules[ns], key, None)
            # a name it made since was not read then (it would have been made then)
            names_now = names - (namespace.keys() - recorded.keys())
        else:
            names_now = names
        keys = _keys(namespace, names_now, ns)
        if keys != sorted(recorded):
            return f"name {ns}.{min(set(keys) ^ recorded.keys())}: {'made' if set(keys) - recorded.keys() else 'gone'}"
        if keys and _content(namespace, keys, deep, ns) != m["content"][ns]:
            found = _entries(namespace, keys, deep, ns)
            return f"name {ns}.{next(k for k in keys if found[k][0] != recorded[k])}: changed"
    for ref, value in m["classes"].items():
        cls = _resolve_class(ref)
        if cls is None or _hex(class_definition(cls)) != value:
            return f"class {ref}: changed"
    return None


def _findable(name: str) -> bool:
    """Whether importing ``name`` would find it now (its parent loaded, or top level)."""
    parent, _, last = name.rpartition(".")
    if parent and parent not in sys.modules:
        return False
    path = getattr(sys.modules[parent], "__path__", None) if parent else None
    if parent and path is None:
        return False
    return importlib.machinery.PathFinder.find_spec(last if parent else name, path) is not None or (
        not parent and name in sys.builtin_module_names)
