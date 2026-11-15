"""Run a picklable task in a disposable process with a parent-enforced deadline. Imports no torch or engine code, so
a worker's startup is the task's own."""
import multiprocessing
import pickle
import tempfile
import time
import traceback
from pathlib import Path


class Overtime(TimeoutError):
    """A disposable worker exceeded its parent's deadline."""


class WorkerLost(RuntimeError):
    """A disposable worker died without reporting (killed, or exited early): infrastructure, not the task."""


def timed_worker(fn, args, path):
    """Write the task's outcome (its result, or its failure, including a result that cannot be pickled). A
    `MemoryError` and any non-`Exception` exit (interrupt, `SystemExit`) report nothing: the parent sees a lost worker."""
    try:
        payload = pickle.dumps((True, fn(*args)))
    except MemoryError:
        raise
    except Exception as e:
        carried = e
        try:
            pickle.loads(pickle.dumps(carried))
        except Exception:       # an exception that cannot cross the pipe: its type name stays in the text
            carried = None
        payload = pickle.dumps((False, (carried, f"{type(e).__name__}: {e}", traceback.format_exc())))
    with open(path, "wb") as f:
        f.write(payload)


def timed_call(fn, args, seconds: float):
    """Run a picklable task in a fresh process, including startup in its deadline."""
    if seconds <= 0:
        raise ValueError("a task deadline must be positive")
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="tp-task-") as directory:
        path = Path(directory) / "result.pickle"
        process = multiprocessing.get_context("spawn").Process(target=timed_worker, args=(fn, args, path))
        try:
            process.start()
            process.join(max(0, seconds - (time.monotonic() - start)))
            if process.is_alive():
                raise Overtime(f"over the {seconds} s deadline")
            if process.exitcode != 0 or not path.exists():
                raise WorkerLost(f"timed worker exited with code {process.exitcode} without a result")
            with path.open("rb") as f:
                ok, result = pickle.load(f)
            if ok:
                return result
            error, text, trace = result
            if error is None:
                raise RuntimeError(f"timed worker failed with an unpicklable {text}\n{trace}")
            error.add_note(f"in the timed worker:\n{trace}")
            raise error
        finally:
            if process.pid is not None:
                if process.is_alive():
                    process.terminate()
                    process.join(1)
                    if process.is_alive():
                        process.kill()
                process.join()
                process.close()
