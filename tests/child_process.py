"""What a test run needs to start a child Python process: the cores it may use and an environment that imports the
repository."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def cores() -> int:
    """The cores this process may run on."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def share() -> int:
    """An equal share across the workers on the box (by default, this xdist session)."""
    workers = os.environ.get("TE_BOX_WORKERS", os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    return max(1, cores() // int(workers))


def child_env(**extra: str) -> dict:
    """This process' environment for a child importing the repository (``REPO`` first on its path), plus ``extra``."""
    path = os.pathsep.join([str(REPO), *filter(None, [os.environ.get("PYTHONPATH")])])
    return {**os.environ, "PYTHONPATH": path, **extra}
