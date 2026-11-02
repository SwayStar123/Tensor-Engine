"""The draws of `sampled_map.SampledMap`, shared by the xdist workers of a run through files under `disk_cache.ROOT`.
`install` routes `SampledMap._draw_chunks` here, beneath the map, its prefix logic and the engine's `_NULL_MAPS`. The
key is the canonical form (`tests.canonical`) of the map's state (the vmapped direction with its code and closure,
shape, seed, grid, chunk and sub-batch sizes, device), the chunks drawn, torch's thread count and default dtype, and
`pristine.source_key`. A draw is served or stored only while the engine and its libraries are as imported
(`tests.pristine`); a test of the draws themselves, or of a cold cache, opts out (`bypassed`, the `fresh_samples`
fixture)."""
import contextlib
import io
import os
import tempfile
import zipfile

import filelock
import numpy
import torch

from tensor_engine.sampled_map import SampledMap

from tests import disk_cache, pristine
from tests.canonical import Unkeyable, canonical

_DRAW = SampledMap._draw_chunks
_bypassed = False


def key(source: SampledMap, chunk_indices) -> str:
    state = {name: value for name, value in vars(source).items() if name != "_chunks"}      # drawn chunks: not read
    return canonical(pristine.source_key(), torch.get_num_threads(), torch.get_default_dtype(), state,
                     list(chunk_indices))[0]


def _read(path) -> list[numpy.ndarray] | None:
    try:
        with numpy.load(path) as stored:
            return [stored[name] for name in sorted(stored.files, key=int)]
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):        # missing, or not a complete archive
        return None


def _write(path, chunks: list[numpy.ndarray]) -> None:
    buffer = io.BytesIO()
    numpy.savez(buffer, **{str(i): chunk for i, chunk in enumerate(chunks)})
    fd, temp = tempfile.mkstemp(dir=path.parent)
    with os.fdopen(fd, "wb") as file:
        file.write(buffer.getvalue())
    os.replace(temp, path)


def draw_chunks(source: SampledMap, chunk_indices: list[int]) -> list[numpy.ndarray]:
    """`SampledMap._draw_chunks`, served from the run's store when it holds these chunks."""
    if _bypassed or disk_cache.ROOT is None or not pristine.holds():
        return _DRAW(source, chunk_indices)
    try:
        path = disk_cache.ROOT / "null_samples" / f"{key(source, chunk_indices)}.npz"
    except Unkeyable:
        return _DRAW(source, chunk_indices)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    chunks = _read(path)
    if chunks is None:
        with filelock.FileLock(f"{path}.lock"):
            chunks = _read(path)            # another worker may have drawn them while this one waited
            if chunks is None:
                chunks = _DRAW(source, chunk_indices)
                if pristine.holds():
                    _write(path, chunks)
    return chunks


@contextlib.contextmanager
def bypassed():
    """Every draw inside is the executed one, neither served nor stored (a test of the draws themselves)."""
    global _bypassed
    _bypassed, previous = True, _bypassed
    try:
        yield
    finally:
        _bypassed = previous


def install() -> None:
    SampledMap._draw_chunks = draw_chunks
