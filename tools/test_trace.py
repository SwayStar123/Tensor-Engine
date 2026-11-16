"""What a process of a map build depends on (`tools/affected_tests.py`): the code objects of repository files that run
(``file::qualname``), the repository paths opened, probed (stat) or listed, the modules looked up (failed lookups
included) and what the trace cannot see (a non-python program, a python child that will not trace itself, bytecode
built at run time). A ``.pth`` file the build installs starts it in every python process with ``TE_TRACE_OUT`` set,
from a copy outside the repository. A process leaves a start marker and, at exit, its report: a marker without a report
is a process the build cannot account for."""
import atexit
import json
import os
import re
import sys
import threading
from pathlib import Path

ROOT = Path(os.environ.get("TE_TRACE_ROOT", Path(__file__).resolve().parents[1]))   # loaded from a copy outside it
TOOL = 4    # a sys.monitoring tool id no shipped tool claims (debugger 0, coverage 1, profiler 2, optimizer 5)
PYTHON = re.compile(r"python[\d.]*(\.exe)?")
NO_SITE = re.compile(r"-[A-Za-z]*S[A-Za-z]*")
BLIND = {"ldconfig", "uname", "fc-list"}   # read no repository file (library search, platform, fonts)
SKIPPED = (".git", "__pycache__", ".pytest_cache")
UNTRACED = {"os.system": "a shell", "os.exec": "exec", "os.posix_spawn": "posix_spawn", "os.spawn": "spawn",
            "os.startfile": "startfile", "pty.spawn": "a pty"}
IMPORT_SYSTEM = "<frozen importlib._bootstrap_external>"
DYNAMO = "torch._dynamo.symbolic_convert"   # its `InstructionTranslatorBase` reads each code object dynamo traces


class Recorder:
    """One process' records: kind -> entries."""

    def __init__(self, out: Path):
        self.out = out
        self.records: dict[str, set[str]] = {}
        self.paths: dict[tuple[str, str], str | None] = {}
        self.local = threading.local()      # `busy`: an event raised while this thread records one is the recorder's

    def note(self, kind: str, entry: str) -> None:
        self.records.setdefault(kind, set()).add(entry)

    def relative(self, path) -> str | None:
        """``path`` relative to the repository, None outside it (or under `SKIPPED`)."""
        if isinstance(path, int) or path is None:
            return None
        path = os.fsdecode(path)
        key = (path, "" if os.path.isabs(path) else os.getcwd())
        if key not in self.paths:
            full = os.path.normpath(os.path.join(key[1], path))
            rel = os.path.relpath(full, ROOT) if full.startswith(str(ROOT) + os.sep) or full == str(ROOT) else None
            self.paths[key] = None if rel is None or any(p in SKIPPED for p in Path(rel).parts) else Path(rel).as_posix()
        return self.paths[key]

    def started(self, code, offset):
        if os.path.isabs(code.co_filename) and (rel := self.relative(code.co_filename)) is not None:   # not <frozen>
            self.note("code", f"{rel}::{code.co_qualname}")
        return sys.monitoring.DISABLE

    def audit(self, event: str, args: tuple) -> None:
        if getattr(self.local, "busy", False):
            return
        self.local.busy = True
        try:
            self._audit(event, args)
        except Exception as error:     # never fail the traced operation; its record may be lost
            self.note("opaque", f"the trace failed on {event}: {type(error).__name__}")
        finally:
            self.local.busy = False

    def _audit(self, event: str, args: tuple) -> None:
        try:
            frame = sys._getframe(2)      # self._audit <- self.audit <- the code raising the event
        except ValueError:      # raised from C with no python frame
            frame = None
        caller, back = (frame.f_code.co_filename, frame.f_back) if frame else (None, None)
        if event == "open":
            path, mode, flags = args
            writing = mode is not None and mode.startswith(("w", "a", "x")) and "+" not in mode
            source = caller == IMPORT_SYSTEM and back is not None and back.f_code.co_name == "get_code"
            if not writing and not source and not (mode is None and flags & os.O_ACCMODE == os.O_WRONLY) and \
                    (rel := self.relative(path)) is not None and self.from_repository(frame):
                self.note("open", rel)      # a module's source (`source`): its code objects stand for it
        elif event in ("os.listdir", "os.scandir"):
            if caller != IMPORT_SYSTEM and (rel := self.relative(args[0] or ".")) is not None and \
                    self.from_repository(frame):
                self.note("list", rel)
        elif event == "import":
            self.note("import", args[0])
        elif event == "sqlite3.connect" and (rel := self.relative(args[0])) is not None:
            self.note("open", rel)
        elif event == "subprocess.Popen":
            self.popen(args[0], args[1], args[3])
        elif event == "os.posix_spawn" and caller is not None and caller.endswith("subprocess.py"):
            return      # Popen's own spawn, seen as its Popen event
        elif event in UNTRACED:
            self.note("opaque", UNTRACED[event])

    def popen(self, executable, argv, env) -> None:
        argv = [argv] if isinstance(argv, (str, bytes, os.PathLike)) else list(argv)
        program = os.fsdecode(executable or argv[0])
        name = os.path.basename(program)
        if not PYTHON.fullmatch(name) and os.path.realpath(program) != os.path.realpath(sys.executable):
            if name not in BLIND:
                self.note("opaque", f"runs {name}")
        elif "TE_TRACE_OUT" not in (os.environ if env is None else env) or \
                any(NO_SITE.fullmatch(os.fsdecode(a)) for a in argv[1:]):
            self.note("opaque", "a python child without the trace")     # no environment for it, or no site (-S)

    def probe(self, path) -> None:
        if not getattr(self.local, "busy", False) and (rel := self.relative(path)) is not None and \
                self.from_repository(sys._getframe(2)):     # probed <- self.probe <- the caller
            self.note("probe", rel)

    def from_repository(self, frame) -> bool:
        """Whether repository code is on the stack: a path only the test runner reads (collecting the files it was
        given, discovering plugins) is a configuration file, a module or a test file, each covered by its own rule."""
        while frame is not None:
            if os.path.isabs(frame.f_code.co_filename) and self.relative(frame.f_code.co_filename) is not None:
                return True
            frame = frame.f_back
        return False

    def find_spec(self, name, path=None, target=None):
        """As the first `sys.meta_path` finder: every module lookup, `importlib`'s included; finds only `DYNAMO`, the
        next finders' spec, to patch it once loaded."""
        self.note("import", name)
        if name != DYNAMO:
            return None
        spec = next(filter(None, (f.find_spec(name, path, target) for f in sys.meta_path
                                  if f is not self and hasattr(f, "find_spec"))), None)
        if spec is not None:
            load = spec.loader.exec_module

            def exec_module(module):
                load(module)
                self.read_by_dynamo(module.InstructionTranslatorBase)
            spec.loader.exec_module = exec_module
        return spec

    def read_by_dynamo(self, translator) -> None:
        """Record the code object each of dynamo's translators reads (``f_code``) as if it ran."""
        import inspect
        init = translator.__init__
        signature = inspect.signature(init)

        def traced(this, *args, **kwargs):
            code = signature.bind(this, *args, **kwargs).arguments.get("f_code")
            if code is None:
                self.note("opaque", "dynamo traced code it did not name")
            else:
                self.started(code, 0)
            init(this, *args, **kwargs)
        translator.__init__ = traced

    def file(self, suffix: str) -> Path:
        return self.out / f"{os.getpid()}.{suffix}"

    def forked(self) -> None:
        """In a forked child: record afresh, and write the report from multiprocessing's exit (its `os._exit` skips
        `atexit`; a child that ends otherwise leaves its marker alone)."""
        self.records = {}
        self.file("start").touch()
        import multiprocessing.util
        multiprocessing.util.Finalize(None, self.write, exitpriority=100)

    def write(self) -> None:
        self.local.busy = True
        self.file("json").write_text(json.dumps({kind: sorted(entries) for kind, entries in self.records.items()}))


def _wrap(function, recorder: Recorder):
    def probed(path, *args, **kwargs):
        recorder.probe(path)
        return function(path, *args, **kwargs)
    probed.__name__ = probed.__qualname__ = function.__name__
    for support in (os.supports_dir_fd, os.supports_fd, os.supports_follow_symlinks, os.supports_effective_ids):
        if function in support:
            support.add(probed)
    return probed


def start() -> None:
    """Start recording this process, when a map build asks (``TE_TRACE_OUT``)."""
    if "TE_TRACE_OUT" not in os.environ or sys.monitoring.get_tool(TOOL) == "test_trace":     # another copy runs
        return
    recorder = Recorder(Path(os.environ["TE_TRACE_OUT"]))
    recorder.file("start").touch()
    sys.monitoring.use_tool_id(TOOL, "test_trace")
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.PY_START, recorder.started)
    sys.monitoring.set_events(TOOL, sys.monitoring.events.PY_START)
    sys.addaudithook(recorder.audit)
    sys.meta_path.insert(0, recorder)
    for name in ("stat", "lstat", "access"):
        setattr(os, name, _wrap(getattr(os, name), recorder))
    os.register_at_fork(after_in_child=recorder.forked)
    atexit.register(recorder.write)
