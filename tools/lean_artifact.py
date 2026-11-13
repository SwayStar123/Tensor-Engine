"""What a Lake cache artifact holds, checked by content before the cache shares it.

Lake names an artifact after the hash of its bytes. A module's `.ltar` packs the build directory's trace with the
target's files, and the trace records the hash of each output. `lake build -o` records, under the module's input hash,
the `.ltar` already lying in the build directory (`trackOutputsIfEnabled`, trusting its `.ltar.hash` sidecar), or else
packs one from whatever files are there: nothing ties either to the input hash. In build directories whose traces are
shared in place between checkouts (hardlinks), one checkout's trace carries another's input hash over its own older
olean, and the archive made from that vouches for outputs it does not hold, or is another version's whole. `unpackLtar`
stamps the consumer's input hash on it, so Lake cannot tell, and the consumer builds on the wrong olean.
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

MASK = (1 << 64) - 1
MUL = 0xC6A4A7935BD1E995        # the multiplier of Lean's `hash_str` (MurmurHash64A) and `mixHash`
IR_FILES = (".c", ".bc")         # what Lake packs from the IR directory (`-i 1`); the rest comes from the library directory
BASES = 2                        # Lake unpacks a module archive with two `-C` roots: the library and the IR directory
NAME = re.compile(r"([0-9a-f]{16})(\.[A-Za-z0-9]+)*")


def murmur(data: bytes, seed: int = 11) -> int:
    """Lean's `ByteArray.hash`."""
    h = (seed ^ (len(data) * MUL)) & MASK
    whole = len(data) // 8 * 8
    for start in range(0, whole, 8):
        k = int.from_bytes(data[start:start + 8], "little") * MUL & MASK
        k ^= k >> 47
        h = (h ^ (k * MUL & MASK)) * MUL & MASK
    if data[whole:]:
        h = (h ^ int.from_bytes(data[whole:], "little")) * MUL & MASK
    h ^= h >> 47
    h = h * MUL & MASK
    return h ^ h >> 47


def lake_hash(data: bytes) -> str:
    """Lake's `Hash.ofByteArray` as 16 hex digits: `mixHash 1723 (ByteArray.hash data)`."""
    k = murmur(data) * MUL & MASK
    k ^= k >> 47
    k ^= MUL
    return f"{(1723 ^ k) * MUL & MASK:016x}"


def hashes(data: bytes) -> set[str]:
    """The hashes Lake may have given ``data``: of its bytes, or of its text with line endings normalised."""
    return {lake_hash(data), lake_hash(data.replace(b"\r\n", b"\n"))}


def unpack(archive: bytes, leantar: Path) -> dict[str, bytes]:
    """The files of a module archive by name, as `leantar` unpacks them for Lake (it gets no `depHash`: they are stripped)."""
    with tempfile.TemporaryDirectory() as tmp:
        roots = [Path(tmp, f"root{index}") for index in range(BASES)]
        for root in roots:
            root.mkdir()
        file = Path(tmp, "module.ltar")
        file.write_bytes(archive)
        job = json.dumps([{"file": str(file), "hash": "0" * 16}])
        done = subprocess.run([str(leantar), *(a for root in roots for a in ("-C", str(root))), "-x", "-j", "-"],
                              input=job, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if done.returncode:
            raise ValueError(f"leantar exited {done.returncode}: {(done.stderr or done.stdout).strip()[-200:]}")
        return {path.name: path.read_bytes() for root in roots for path in root.rglob("*") if path.is_file()}


def outputs(trace: bytes) -> set[str]:
    """The artifact names a trace records for its target's outputs."""
    found = set()

    def walk(value) -> None:
        if isinstance(value, str):
            found.add(value)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)

    walk(json.loads(trace)["outputs"])
    return found


def defect(name: str, data: bytes, leantar: Path | None, tree: tuple[Path, Path] | None = None) -> str | None:
    """Why ``data`` is not what the artifact ``name`` says (None: it is). A module archive (`.ltar`) must also hold
    exactly the outputs its trace records; unpacking it needs ``leantar`` (an archive is a defect without one). With
    ``tree``, the module's library and IR directories of a build, it must also be what lies there: the same files and
    the same recorded outputs."""
    if not NAME.fullmatch(name):
        return f"{name} is not a Lake artifact name"
    if name.split(".")[0] not in hashes(data):
        return f"the content of {name} does not hash to its name"
    if not name.endswith(".ltar"):
        return None
    if leantar is None:
        return f"{name} is a module archive and there is no leantar to check it with"
    try:
        files = unpack(data, leantar)
        (trace,) = [n for n in files if n.endswith(".trace")]
        stem = trace.removesuffix(".trace")
        recorded = outputs(files[trace])
    except (ValueError, OSError, KeyError, TypeError) as error:
        return f"{name} is not a readable module archive ({type(error).__name__}: {error})"
    held = {f"{lake_hash(body)}{n.removeprefix(stem)}" for n, body in files.items() if n != trace}
    if recorded != held:
        return (f"{name} holds {sorted(held - recorded) or 'no extra file'}, but its trace records "
                f"{sorted(recorded - held) or 'nothing more'}")
    return None if tree is None else differs(name, files, trace, tree)


def differs(name: str, files: dict[str, bytes], trace: str, tree: tuple[Path, Path]) -> str | None:
    """Why the archive ``files`` (with their ``trace``) are not the ones in ``tree`` (None: they are)."""
    lib, ir = tree
    try:
        if outputs((lib / trace).read_bytes()) != outputs(files[trace]):
            return f"{name} records other outputs than the trace in {lib}"
        for file, body in files.items():
            if file != trace and (ir if file.endswith(IR_FILES) else lib).joinpath(file).read_bytes() != body:
                return f"{name} holds a {file} that differs from the one in the build directory"
    except (ValueError, OSError, KeyError, TypeError) as error:
        return f"{name} cannot be compared with the build directory ({type(error).__name__}: {error})"
    return None
