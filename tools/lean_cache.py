"""Share Lean build outputs between machines, one module at a time, through a private S3 bucket (Cloudflare R2).

    python tools/lean_cache.py build [targets...] [--no-cache]   # fetch, `lake build`, upload what was built
    python tools/lean_cache.py fetch                              # only the download
    python tools/lean_cache.py gc                                 # expire old module objects and unreferenced artifacts
    python tools/lean_cache.py evict [--module M ...] [--input-hash H ...]   # drop entries, then artifacts nothing names

Needs R2_ENDPOINT, R2_BUCKET, R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY. Lake's artifact cache keys every output by an
input hash; the closure digest below only selects which mappings to download, Lake's own input hash decides what is
used. A missing entry costs a rebuild. A wrong one does not: Lake records whatever `.ltar` lies in the build directory
under the current input hash (nothing ties it to that hash), and a consumer unpacks it unchecked, so a build directory
shared in place between checkouts (hardlinks) publishes oleans of another source version. The tool therefore refuses a
shared build directory, and checks every archive by content (`lean_artifact.py`) before it is put: it must hash to its
name, hold what its trace records, and be the files of this build directory. This proves nothing about the proofs
themselves, which no cache kernel-rechecks: release verification is `build --no-cache`. Oleans embed the checkout's path,
so two sound archives for one input hash may differ.

Module objects expire by age (live ones are re-put weekly); an artifact is deleted once no module object names it and it
is older than the in-flight grace. `evict` removes entries by input hash, or a module's current object, from the current
scope, deletes the artifacts no module object names afterwards, and bans pairs that fail the content check (`--ban`:
all) from upload for good (the gc keeps tombstones). A machine that fetched a dropped entry keeps it in its Lake cache
and records it again: it must delete its `LAKE_CACHE_DIR` and `formal/.lake/build`.

Lake's local traces and artifact cache key on the toolchain's version, not its binaries: `formal/.lake/compiler.json`
records the toolchain and compiler digest, written before each build: a toolchain changed in place (or a compiler
replaced during a build) makes the next build refuse, a switched toolchain or a build of unknown provenance starts from
an empty `formal/.lake/build`. Any other toolchain than elan's (immutable) is refused before building, and a compiler
replaced during a build fails the build (exit 4) with nothing shared.

Residual exposure: whoever can write the bucket can run code at build time (Lake's input hash is 64 bits and not
cryptographic, artifacts are not otherwise verified). Machines are single-user: the loopback proxy that serves `lake
cache get` has no secret and opens only this run's allowlisted artifacts to any local process, and the credentials are
kept from subprocesses' environments but stay readable through /proc by same-user code. Object and artifact sizes are
uncapped: a bucket writer can exhaust memory.
"""
from __future__ import annotations

import argparse
import base64
import collections
import contextlib
import errno
import functools
import hashlib
import hmac
import http.client
import http.server
import json
import os
import platform
import queue
import re
import shutil
import ssl
import stat
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import NamedTuple
from urllib.parse import quote, unquote, urlencode, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # this checkout, not the editable install
from tools import lean_artifact, lean_identity  # noqa: E402
from tools.lean_import_closure import imports  # noqa: E402

FORMAL = ROOT / "formal"
BUILD = FORMAL / ".lake" / "build"
WORKERS = 64
RETRIES = 4                 # per request, for transient failures (R2 answers some PUTs with 500 under load)
BACKOFF = 0.5               # seconds, doubled per retry
TRANSIENT = (429, 500, 502, 503, 504)
TOKEN = re.compile(r"[\x21-\x7e]+")      # printable ASCII without spaces: credentials and header values
REFRESH = timedelta(days=7)         # re-put an identical module object this old, so live ones outlast EXPIRY
EXPIRY = timedelta(days=30)
IN_FLIGHT = timedelta(days=1)       # an unreferenced artifact this young may belong to an upload still publishing
TRIES = 8                           # conditional puts of one module object before giving up
GC_EVERY = timedelta(days=1)
COMPILER_CHANGED = 4                # exit status of a build whose compiler was replaced during it
STAMP = "lake/gc-stamp"
EVICTED = "evicted"                 # `<scope>/evicted/<input hash>.<artifact hash>`: a pair `evict` banned from upload for good
CREDENTIALS = ("R2_ENDPOINT", "R2_BUCKET", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
SERVICE = ('[[cache.service]]\nname = "r2"\nkind = "s3"\n'
           'artifactEndpoint = "{url}"\nrevisionEndpoint = "{url}"\n')
INPUT_HASH = re.compile(r"[0-9a-f]{16}")                          # Lake's content hashes: never a path
ARTIFACT_NAME = re.compile(rf"{INPUT_HASH.pattern}(\.[A-Za-z0-9]+)*")


class CacheError(Exception):
    """The remote store or `lake cache get` failed (never carries credentials)."""


FAILURES = (CacheError, OSError)      # what a cache step may raise: `build` never dies of them


@contextlib.contextmanager
def parsing(what: str):
    """Turn any failure to read ``what`` (XML, JSON, headers) into a `CacheError`."""
    try:
        yield
    except (ValueError, KeyError, TypeError, AttributeError, ET.ParseError) as error:
        raise CacheError(f"unreadable {what}") from error


def authorization(method: str, path: str, query: dict, headers: dict, payload_hash: str,
                  access: str, secret: str, region: str) -> str:
    """AWS SigV4 `Authorization` value for service s3; ``headers`` (lower-case names) are all signed."""
    stamp = headers["x-amz-date"]
    names = ";".join(sorted(headers))
    canonical = "\n".join([
        method, quote(path, safe="/-_.~"),
        "&".join(f"{quote(k, safe='')}={quote(v, safe='')}" for k, v in sorted(query.items())),
        "".join(f"{k}:{headers[k].strip()}\n" for k in sorted(headers)), names, payload_hash])
    scope = f"{stamp[:8]}/{region}/s3/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", stamp, scope, hashlib.sha256(canonical.encode()).hexdigest()])
    key = f"AWS4{secret}".encode()
    for part in (stamp[:8], region, "s3", "aws4_request"):
        key = hmac.new(key, part.encode(), hashlib.sha256).digest()
    signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    return f"AWS4-HMAC-SHA256 Credential={access}/{scope}, SignedHeaders={names}, Signature={signature}"


class Blob(NamedTuple):
    data: bytes
    etag: str


class Store:
    """The bucket over the S3 REST API: path-style https URLs, keep-alive connections shared through a pool."""

    def __init__(self):
        missing = [name for name in CREDENTIALS if not os.environ.get(name)]
        if missing:
            raise CacheError(f"missing environment variables: {', '.join(missing)}")
        with parsing("R2_ENDPOINT or HTTPS_PROXY"):
            self.endpoint = urlparse(os.environ["R2_ENDPOINT"])
            self.proxy = urlparse(os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or "")
            if self.endpoint.scheme != "https":
                raise CacheError("R2_ENDPOINT must be an https URL")
            if self.proxy.netloc and self.proxy.scheme != "http":
                raise CacheError("HTTPS_PROXY must be an http:// URL")
            if not self.endpoint.hostname or (self.proxy.netloc and not self.proxy.hostname):
                raise ValueError("no host")
            self.endpoint.port, self.proxy.port     # a malformed port raises
        for name in CREDENTIALS:        # a stray newline would put a header value, signature included, in an error
            if not TOKEN.fullmatch(os.environ[name]):
                raise CacheError(f"{name} has whitespace or control characters")
        self.bucket = os.environ["R2_BUCKET"]
        self.access, self.secret = os.environ["R2_ACCESS_KEY_ID"], os.environ["R2_SECRET_ACCESS_KEY"]
        self.idle = queue.LifoQueue()

    def connect(self) -> http.client.HTTPSConnection:
        host, port, context = self.endpoint.hostname, self.endpoint.port, ssl.create_default_context()
        if not (proxy := self.proxy).netloc:
            return http.client.HTTPSConnection(host, port, timeout=60, context=context)
        conn = http.client.HTTPSConnection(proxy.hostname, proxy.port, timeout=60, context=context)
        login = f"{unquote(proxy.username)}:{unquote(proxy.password or '')}" if proxy.username else None
        conn.set_tunnel(host, port, {"Proxy-Authorization": f"Basic {base64.b64encode(login.encode()).decode()}"}
                        if login else {})
        return conn

    def request(self, method: str, key: str, query: dict | None = None, body: bytes = b"", ok=(200,), extra=None):
        """(status, headers, data); a status outside ``ok`` raises, and 404 only counts as absent for NoSuchKey."""
        query, path = query or {}, f"/{self.bucket}/{key}"
        payload = hashlib.sha256(body).hexdigest()
        headers = {"host": self.endpoint.netloc, "x-amz-content-sha256": payload,
                   "x-amz-date": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), **(extra or {})}
        headers["authorization"] = authorization(method, path, query, headers, payload,
                                                 self.access, self.secret, "auto")
        target = quote(path, safe="/-_.~") + (f"?{urlencode(sorted(query.items()), quote_via=quote)}" if query else "")
        if not all(TOKEN.fullmatch(value.replace(" ", "!")) for value in headers.values()):
            raise CacheError(f"{method} {key}: a request header has control characters")
        attempt = 0
        while True:
            try:
                conn, pooled = self.idle.get_nowait(), True
            except queue.Empty:
                conn, pooled = self.connect(), False
            try:
                conn.request(method, target, body or None, headers)
                response = conn.getresponse()
                data = response.read()
            except (OSError, http.client.HTTPException) as error:
                conn.close()
                if pooled:          # the server may have closed a pooled connection: try another, no backoff
                    # (a PUT whose response was lost then fails its condition against our own write: `upload_module`
                    # re-merges over it)
                    continue
                if attempt == RETRIES:      # `from None`: a chained error could show the signed headers
                    raise CacheError(f"{method} {key}: {type(error).__name__}") from None
            else:
                self.idle.put(conn)
                if response.status not in TRANSIENT or attempt == RETRIES:
                    break
            time.sleep(BACKOFF * 2 ** attempt)      # transient: a 5xx / 429 or a failed fresh connection
            attempt += 1
        if response.status not in ok or (response.status == 404 and b"NoSuchKey" not in data):
            raise CacheError(f"{method} {key}: HTTP {response.status}")
        return response.status, response.headers, data

    def get(self, key: str) -> Blob | None:
        status, headers, data = self.request("GET", key, ok=(200, 404))
        if status == 404:
            return None
        with parsing(f"ETag of {key}"):
            if (etag := headers.get("ETag")) is None:
                raise ValueError(key)
            return Blob(data, etag)

    def head(self, key: str) -> datetime | None:
        """Last-Modified of the object, None if absent (a one-byte ranged GET: unlike HEAD it names a missing bucket)."""
        status, headers, _ = self.request("GET", key, ok=(200, 206, 404, 416), extra={"range": "bytes=0-0"})
        if status == 404:
            return None
        if status == 416:       # an empty object cannot satisfy a range: its listing has the time
            return next((modified for found, modified, *_ in self.list(key) if found == key), None)
        with parsing(f"Last-Modified of {key}"):
            return parsedate_to_datetime(headers["Last-Modified"])

    def put(self, key: str, data: bytes) -> None:
        self.request("PUT", key, body=data)

    def put_if(self, key: str, data: bytes, etag: str | None) -> bool:
        """Put over the object with ``etag`` (None: only if absent); False if another writer changed it first."""
        condition = {"if-none-match": "*"} if etag is None else {"if-match": etag}
        return self.request("PUT", key, body=data, ok=(200, 404, 412), extra=condition)[0] == 200

    def delete(self, key: str) -> None:
        self.request("DELETE", key, ok=(200, 204, 404))

    def list(self, prefix: str):
        """Yield (key, last modified, size, etag) of every object under ``prefix``."""
        token = None
        while True:
            query = {"list-type": "2", "prefix": prefix, **({"continuation-token": token} if token else {})}
            data = self.request("GET", "", query)[2]
            with parsing(f"listing of {prefix}"):
                root = ET.fromstring(data)
                page = [(item.findtext("{*}Key"), datetime.fromisoformat(item.findtext("{*}LastModified")),
                         int(item.findtext("{*}Size")), item.findtext("{*}ETag")) for item in root.iterfind("{*}Contents")]
                token = root.findtext("{*}NextContinuationToken")
            yield from page
            if not token:
                return


SHUTDOWN_POLL = 0.01       # seconds between the proxy's shutdown checks: `shutdown` waits up to one (default 0.5)


@contextlib.contextmanager
def signing_proxy(store, allowed: set[str]):
    """A localhost endpoint (yields its URL) for Lake's unsigned GETs: only the ``allowed`` keys."""

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            key = unquote(urlparse(self.path).path.lstrip("/"))
            blob = None
            if key in allowed:
                try:
                    blob = store.get(key)
                except CacheError as error:
                    print(f"lean cache: {error}", file=sys.stderr, flush=True)
                    self.send_error(502)
                    return
            if blob is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(blob.data)))
            self.end_headers()
            self.wfile.write(blob.data)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(SHUTDOWN_POLL,), daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def lake(*args: str, env: dict | None = None, proxy_credentials: bool = False, **kwargs) -> subprocess.CompletedProcess:
    """`lake` in formal/ without the store credentials (nor, unless ``proxy_credentials``, the proxy's) in its environment."""
    return subprocess.run([lean_identity.lake_path(), *args], cwd=FORMAL,
                          env={**lean_identity.tool_env(proxy_credentials), **(env or {})}, **kwargs)


def identity() -> tuple[str, str, str]:
    """(`lean-toolchain` text, name of the elan toolchain directory, digest of the compiler Lake runs)."""
    try:
        sysroot = lean_identity.elan_sysroot(lean_identity.compiler_files(FORMAL))
        with lean_identity.memoised(FORMAL) as memo:
            digest = lean_identity.compiler_digest(FORMAL, memo)
    except lean_identity.ToolchainError as error:
        raise CacheError(str(error)) from error
    except subprocess.CalledProcessError as error:
        cause = (error.stderr or "").strip().splitlines()[-1:]
        raise CacheError(f"cannot identify the Lean compiler (`lake env` exited {error.returncode}"
                         f"{': ' + cause[0] if cause else ''})") from error
    except (OSError, ValueError) as error:
        raise CacheError(f"cannot identify the Lean compiler ({type(error).__name__}: {error})") from error
    return (FORMAL / "lean-toolchain").read_text(encoding="utf-8").strip(), sysroot.name, digest


def scope_of(toolchain: str, compiler: str) -> str:
    """`lake/<toolchain>/<platform>/<compiler digest>`: native objects are only trusted with the compiler that made them."""
    name = re.sub(r"[^A-Za-z0-9._-]", "-", toolchain)
    return f"lake/{name}/{platform.system()}-{platform.machine()}/{compiler[:16]}".lower()


def scope() -> str:
    text, _, compiler = identity()
    return scope_of(text, compiler)


def compiler_fault(known: tuple[str, str, str]) -> str | None:
    """Why the compiler of a finished build cannot be trusted (None: it is the one ``known``)."""
    try:
        return None if identity() == known else "the Lean compiler changed during the build"
    except FAILURES as error:
        return f"could not re-identify the Lean compiler after the build ({error})"


def untrusted(fault: str) -> str:
    return (f"WARNING: {fault}: nothing from this build is shared; reinstall the toolchain and clear the build and "
            "Lake cache if it changed.")


def record_path() -> Path:
    return BUILD.parent / "compiler.json"


def linked(path: Path) -> bool:
    """Whether ``path`` is a symlink or (Windows) a junction or other reparse point: it names another tree."""
    try:
        seen = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISLNK(seen.st_mode) or bool(getattr(seen, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def remove_tree(path: Path) -> None:
    """Delete ``path``; a link is removed itself and never followed (`shutil.rmtree` follows a junction before 3.12)."""
    if not linked(path):
        shutil.rmtree(path)
    elif stat.S_ISLNK(os.lstat(path).st_mode):
        os.unlink(path)
    else:
        os.rmdir(path)


def clear_build(why: str) -> None:
    print(f"lean cache: {why}: deleting {BUILD}", file=sys.stderr, flush=True)
    try:
        remove_tree(BUILD)
    except FileNotFoundError:
        pass
    except OSError as error:
        raise SystemExit(f"cannot delete {BUILD}: {error}")


def check_record(toolchain: str, compiler: str) -> None:
    """Compare `compiler.json` with the running compiler before building, then record it (every output made afterwards
    comes from it): refuse a toolchain changed in place; empty the build of a switched toolchain or of unknown
    provenance. Lake's cache is never touched (elan keeps it per toolchain, immutable). The record names only the last
    toolchain, so one reinstalled with other binaries while another was in use is outside this check."""
    record = record_path()
    try:
        recorded = json.loads(record.read_text(encoding="utf-8"))
        before, digest = recorded["toolchain"], recorded["compiler"]
        if not (isinstance(before, str) and isinstance(digest, str)):
            raise TypeError(recorded)
    except FileNotFoundError:
        before = digest = None
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"{record} is unreadable or malformed ({type(error).__name__}): delete it")
    if before == toolchain and digest != compiler:
        try:
            cache = str(cache_artifacts().parent)
        except FAILURES as error:
            cache = f"the Lake cache directory (`lake env` failed: {error})"
        raise SystemExit(f"the compiler of toolchain {toolchain} changed since the last build in {FORMAL}: elan "
                         f"toolchains are immutable, so reinstall it, and delete {BUILD}, {cache} and {record}")
    if before is None and BUILD.exists():
        why = "the build has no compiler record"
    elif before is not None and before != toolchain:
        why = f"the toolchain changed ({before} -> {toolchain})"
    else:
        why = None
    if why:
        clear_build(why)
    try:
        record.parent.mkdir(parents=True, exist_ok=True)
        tmp = record.with_name(f"{record.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"toolchain": toolchain, "compiler": compiler}), encoding="utf-8")
        os.replace(tmp, record)
    except OSError as error:
        raise SystemExit(f"cannot write {record}: {error}")


def guard_toolchain() -> tuple[str, str, str]:
    """`identity()` of the toolchain a build is about to use, after refusing (SystemExit) one elan did not install, one
    that cannot be identified and one changed in place; clears a switched or unrecorded build and writes the record."""
    try:
        known = identity()
    except CacheError as error:
        raise SystemExit(f"refusing to build: {error}")
    check_record(*known[1:])
    return known


def shared_paths() -> list[str]:
    """What makes the build directory another checkout's too: `formal/.lake/build` or `formal/.lake` being a link, and
    the traces and hash sidecars that another path links to (a hardlinked copy). Lake writes those in place, so another
    checkout's build changes them here: a trace then carries that checkout's input hash over this one's older olean, and
    Lake reuses the olean as up to date. (Lake itself links only artifact files into its cache, never these.)"""
    folders = [f"{path.relative_to(FORMAL)} (a link)" for path in (BUILD.parent, BUILD) if linked(path)]
    if folders:
        return folders      # the files behind a link are the other tree's
    return sorted(path.relative_to(BUILD).as_posix() for pattern in ("*.trace", "*.hash")
                  for path in BUILD.rglob(pattern) if path.stat().st_nlink > 1)


def closure_digests() -> dict[str, str]:
    """Per project module, a Merkle digest of the config, its source and its project imports' digests."""
    sources = {}
    for folder, dirs, files in os.walk(FORMAL):
        dirs[:] = [d for d in dirs if d != ".lake"]
        for name in files:
            if name.endswith(".lean"):
                path = Path(folder, name)
                sources[".".join(path.relative_to(FORMAL).with_suffix("").parts)] = path.read_bytes()
    config = hashlib.sha256(b"".join((FORMAL / name).read_bytes() for name in
                                     ("lean-toolchain", "lakefile.toml", "lake-manifest.json"))).hexdigest()
    digests, active = {}, set()

    def digest(module: str) -> str:
        if module not in digests:
            if module in active:
                raise CacheError(f"import cycle through {module}")
            active.add(module)
            try:
                deps = sorted(digest(i) for i in imports(sources[module].decode(errors="replace")) if i in sources)
            finally:
                active.discard(module)
            text = "\n".join([config, module, hashlib.sha256(sources[module]).hexdigest(), *deps])
            digests[module] = hashlib.sha256(text.encode()).hexdigest()
        return digests[module]

    try:
        return {module: digest(module) for module in sources}
    except RecursionError as error:
        raise CacheError("import chain too deep to digest") from error


def settled(before: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """The ``before`` digests of the modules whose closure is unchanged on disk now, and the warnings for the others: a
    module edited during the build may have been built from either version, so it is not shared."""
    try:
        after = closure_digests()
    except FAILURES as error:
        return {}, [f"WARNING: the sources could not be read again after the build ({error}): nothing from it is shared."]
    edited = sorted(module for module, digest in before.items() if after.get(module) != digest)
    note = [aggregate("modules changed during the build and are not shared", edited)] if edited else []
    return {module: digest for module, digest in before.items() if module not in edited}, note


def warn(message: str) -> str:
    """Print the warning banner and return it, for `build` to repeat once Lake's output is done."""
    bar = "=" * 78
    banner = f"{bar}\nWARNING: {message}\n{bar}"
    print(banner, file=sys.stderr, flush=True)
    return banner


@contextlib.contextmanager
def guarded(what: str, consequence: str, banners: list[str]):
    """Run a cache step; a failure becomes a banner appended to ``banners`` (the build never dies of it)."""
    try:
        yield
    except FAILURES as error:
        banners.append(warn(f"the {what} failed: {error}; {consequence}"))


def aggregate(message: str, items: list[str]) -> str:
    return f"WARNING: {len(items)} {message}: {', '.join(items[:3])}{', ...' if len(items) > 3 else ''}"


def fetch_mathlib() -> None:
    if lake("exe", "cache", "get", proxy_credentials=True).returncode:      # Mathlib's own downloader may need the login
        raise CacheError("`lake exe cache get` failed: Mathlib's prebuilt modules were not downloaded")


def read_object(blob: bytes) -> tuple[str, dict[str, str]]:
    """(schema line, {input hash: mappings line}) of a mappings file or module object."""
    with parsing("mappings"):
        schema, *lines = blob.decode().splitlines()
        if not isinstance(json.loads(schema), str):
            raise ValueError(schema)
        entries = {}
        for line in lines:
            pair = json.loads(line)
            if not (isinstance(pair, list) and len(pair) == 2
                    and INPUT_HASH.fullmatch(pair[0]) and ARTIFACT_NAME.fullmatch(pair[1])):
                raise ValueError(line)
            entries[pair[0]] = line
        return schema, entries


def artifact_key(prefix: str, name: str) -> str:
    return f"{prefix}/{name.split('.')[0]}.art"


def tombstone(prefix: str, input_hash: str, name: str) -> str:
    return f"{prefix}/{EVICTED}/{input_hash}.{name.split('.')[0]}"


def fetch(prefix: str, notes: list[str], seen: dict | None = None) -> None:
    """Download the cached modules; ``seen`` collects each module object (None: absent) for the upload.

    Unreadable module objects count as misses, and so do those with a schema other than the majority's; ``notes``
    gets one warning for them.
    """
    fetch_mathlib()
    store, started = Store(), time.time()
    digests = closure_digests()
    keys = [f"{prefix}/modules/{digest}.jsonl" for digest in digests.values()]
    with ThreadPoolExecutor(WORKERS) as pool:
        blobs = list(pool.map(store.get, keys))
    if seen is not None:
        seen.update(zip(keys, blobs))
    readable, unusable = {}, []
    for key, blob in zip(keys, blobs):
        if blob is not None:
            try:
                readable[key] = read_object(blob.data)
            except CacheError:
                unusable.append(key)
    votes = collections.Counter(schema for schema, _ in readable.values())
    schema = min(votes, key=lambda candidate: (-votes[candidate], candidate), default=None)
    unusable += [key for key, (other, _) in readable.items() if other != schema]
    if unusable:
        notes.append(aggregate("stored module objects are unreadable or of another schema and are ignored", unusable))
    found = [entries for other, entries in readable.values() if other == schema]
    if found:
        entries = dict.fromkeys(line for lines in found for line in lines.values())
        allowed = {artifact_key(prefix, json.loads(line)[1]) for line in entries}
        with tempfile.TemporaryDirectory() as tmp, signing_proxy(store, allowed) as url:
            mappings, config = Path(tmp, "mappings.jsonl"), Path(tmp, "lake.toml")
            mappings.write_text("\n".join([schema, *entries]) + "\n", encoding="utf-8", newline="\n")
            config.write_text(SERVICE.format(url=url), encoding="utf-8", newline="\n")
            done = lake("cache", "get", str(mappings), f"--scope={prefix}", "--service=r2",
                        env={"LAKE_CONFIG": str(config), "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"})
        if done.returncode:
            raise CacheError(f"`lake cache get` exited {done.returncode}")
    print(f"lean cache: {len(found)} of {len(digests)} modules found, {len(digests) - len(found)} missed "
          f"({time.time() - started:.0f}s)", flush=True)


def try_fetch(prefix: str, seen: dict | None = None, notes: list[str] | None = None) -> list[str]:
    """The warning banners if the fetch failed (none: it worked); ``notes`` collects its other warnings."""
    banners = []
    with guarded("shared cache fetch", "the modules it did not deliver are not cached locally.", banners):
        fetch(prefix, [] if notes is None else notes, seen)
    return banners


# the owning target of a trace file: a library module (`lib/lean/<path>`), its IR (`ir/<path>.c.o...`) or an exe (`bin/`)
TRACE = re.compile(r"lib/lean/(?P<lib>.+)\.trace|ir/(?P<ir>.+)\.c\.o\.(?:no)?export\.trace|bin/(?P<exe>.+?)(?:\.exe)?\.trace")


def trace_module(relative: str, exes: dict[str, str]) -> str | None:
    """The module owning the target whose trace file is ``relative`` to the build directory."""
    if not (found := TRACE.fullmatch(relative)):
        return None
    return exes.get(found["exe"]) if found["exe"] else (found["lib"] or found["ir"]).replace("/", ".")


def trace_owners() -> tuple[dict[str, str], list[str]]:
    """(input hash -> owning module from the `depHash` of every target trace, the unreadable traces' names)."""
    lakefile = tomllib.loads((FORMAL / "lakefile.toml").read_text(encoding="utf-8"))
    exes = {exe.get("exeName", exe["name"]): exe["root"] for exe in lakefile.get("lean_exe", [])}
    owners, unreadable = {}, []
    for trace in BUILD.rglob("*.trace"):
        if module := trace_module(trace.relative_to(BUILD).as_posix(), exes):
            try:
                with parsing(f"trace {trace.name}"):
                    owners[json.loads(trace.read_text(encoding="utf-8"))["depHash"]] = module
            except FAILURES:
                unreadable.append(trace.name)
    return owners, unreadable


def local_artifact(artifacts: Path, name: str) -> bytes | None:
    """The bytes of a regular file (not a link) named ``name`` in the artifact directory, else None.

    O_NOFOLLOW is 0 on Windows, so a link is refused by its lstat, and the opened file must be the one lstat saw.
    """
    path = artifacts / name
    flags = (os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    try:
        seen = os.lstat(path)
        if stat.S_ISLNK(seen.st_mode):
            return None
        fd = os.open(path, flags)
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ELOOP):      # absent, or a link refused by O_NOFOLLOW
            return None
        raise
    with os.fdopen(fd, "rb") as handle:
        opened = os.fstat(fd)
        same = (opened.st_dev, opened.st_ino) == (seen.st_dev, seen.st_ino)
        return handle.read() if stat.S_ISREG(opened.st_mode) and same else None


class Published(NamedTuple):
    key: str
    refs: dict[str, str | None]     # artifact key -> local file name (this build's own entries only), if put here
    replaced: str | None            # the key and why, when the stored object was unreadable or had another schema
    puts: list[int]                 # the size of every object put
    missing: set[str]               # own artifacts found neither locally nor in the store: left out of the object
    refused: dict[str, str]         # own artifacts failing the content check (local file name -> why): not uploaded


class Stored:
    """Stored keys' last-modified times, each read once by its own ranged GET (`Store.head`), ``keys`` up front in
    parallel: a build reads a few thousand keys of a scope holding hundreds of thousands, which a listing pages through
    whole."""

    def __init__(self, store, keys=()):
        self.store, self.times, self.lock = store, {}, threading.Lock()
        self.read(keys)

    def read(self, keys):
        """Read the ``keys`` not read yet, in parallel."""
        keys = [key for key in dict.fromkeys(keys) if key not in self.times]
        with ThreadPoolExecutor(WORKERS) as pool:
            found = dict(zip(keys, pool.map(self.store.head, keys)))
        with self.lock:
            for key, modified in found.items():
                self.times.setdefault(key, modified)

    def get(self, key: str, default=None):
        if key not in self.times:
            modified = self.store.head(key)
            with self.lock:
                self.times.setdefault(key, modified)
        modified = self.times[key]
        return default if modified is None else modified

    def __contains__(self, key: str) -> bool:
        return self.get(key) is not None


def upload_module(store, prefix: str, digest: str, schema: str, entries: dict[str, str],
                  artifacts: Path, stored: Stored, known: dict[str, Blob], check) -> Published:
    """Put a module's mappings, merged over the stored ones, after their artifacts.

    ``stored`` gives a stored key's last-modified time (absent: not stored), ``known`` holds the module objects already
    fetched and unchanged since. Local artifacts are read only for this build's own ``entries`` that the stored object
    does not have yet: such an entry is kept only if ``check(name, bytes)`` finds no defect in its artifact, which is put
    if not listed. A stored entry stays only if its artifact is already listed. An unchanged fresh object is left. The
    put is conditional on the merged-over object: if another writer changed it meanwhile (or our own PUT's lost response
    made the retry fail its condition), merge over the stored one and try again.
    """
    key, puts, have, refused = f"{prefix}/modules/{digest}.jsonl", [], set(), {}
    own = {artifact_key(prefix, json.loads(line)[1]): json.loads(line)[1] for line in entries.values()}
    blob = known[key] if key in known else store.get(key) if key in stored else None
    for attempt in range(TRIES):
        old, replaced = {}, None
        if blob is not None:
            try:
                old_schema, old_entries = read_object(blob.data)
            except CacheError as error:
                replaced = f"{key} ({error})"
            else:
                if old_schema == schema:
                    old = old_entries
                else:
                    replaced = f"{key} (another schema)"
        stored.read(artifact_key(prefix, json.loads(line)[1]) for line in old.values())
        kept, refs, missing = {}, {}, set()
        for input_hash, line in {**old, **entries}.items():
            art_key = artifact_key(prefix, json.loads(line)[1])
            # a pair new to the object is vetted from the local file, also when the artifact is stored already: Lake
            # records the `.ltar` lying in the build directory under the current input hash, old or not
            vet = art_key in own and (old.get(input_hash) != line or art_key not in stored)
            data = local_artifact(artifacts, own[art_key]) if vet else None
            if vet and data is None and (art_key in stored or store.head(art_key) is not None):
                defect = f"{own[art_key]} is stored but has no regular local file to check it against"
            else:
                defect = check(own[art_key], data) if data is not None else None
            if defect:
                refused[own[art_key]] = defect
                continue
            if art_key in stored:
                have.add(art_key)
            elif data is not None and art_key not in have:
                store.put(art_key, data)
                have.add(art_key)
                puts.append(len(data))
            elif art_key not in have and store.head(art_key) is not None:      # put after our read by its writer
                have.add(art_key)
            if art_key in have:
                kept[input_hash], refs[art_key] = line, own.get(art_key)
            elif art_key in own:
                missing.add(own[art_key])
        body = ("\n".join([schema, *sorted(kept.values())]) + "\n").encode()
        modified = stored.get(key)
        if (blob is not None and body == blob.data and modified is not None
                and datetime.now(timezone.utc) - modified < REFRESH):
            return Published(key, {}, replaced, puts, missing, refused)
        if store.put_if(key, body, None if blob is None else blob.etag):
            return Published(key, refs, replaced, [*puts, len(body)], missing, refused)
        blob = store.get(key)
    raise CacheError(f"{key}: other writers changed it {TRIES} times in a row")


def cache_artifacts() -> Path:
    done = lake("env", sys.executable, "-c", "import os; print(os.environ['LAKE_CACHE_DIR'])",
                capture_output=True, text=True)
    if done.returncode or not done.stdout.strip():
        raise CacheError("`lake env` gave no cache directory")
    return Path(done.stdout.strip(), "artifacts")


def leantar() -> Path | None:
    """The `leantar` of the toolchain Lake runs (None: it has none)."""
    done = lake("env", sys.executable, "-c", "import os; print(os.environ['LEAN_SYSROOT'])",
                capture_output=True, text=True)
    if done.returncode or not done.stdout.strip():
        raise CacheError("`lake env` gave no toolchain directory")
    found = shutil.which("leantar", path=str(Path(done.stdout.strip(), "bin")))
    return None if found is None else Path(found)


def drop_missing(store, key: str, lost: set[str]) -> tuple[int | None, set[str]]:
    """Rewrite the module object without the entries naming a ``lost`` artifact, keeping every other entry, also
    those other writers added meanwhile (conditional, re-merged); (the new size, None if the object is gone; the
    artifact keys dropped). Each attempt rechecks ``lost`` and drops only what is still absent; none: nothing is put.
    An artifact restored between that recheck and the PUT, mapping untouched, still loses its entry: a cache miss,
    which the next build of that module re-uploads, never a false result."""
    prefix = key.split("/modules/")[0]
    for _ in range(TRIES):
        if (blob := store.get(key)) is None:
            return None, set()
        gone = {art_key for art_key in lost if store.head(art_key) is None}
        if not gone:
            return len(blob.data), gone
        schema, entries = read_object(blob.data)
        kept = [line for line in entries.values() if artifact_key(prefix, json.loads(line)[1]) not in gone]
        body = ("\n".join([schema, *sorted(kept)]) + "\n").encode()
        if store.put_if(key, body, blob.etag):
            return len(body), gone
    raise CacheError(f"{key}: other writers changed it {TRIES} times in a row")


def verify(store, published: list[Published], artifacts: Path, check) -> tuple[list[int], list[str]]:
    """After publishing, restore artifacts a concurrent gc deleted: (sizes put, warnings).

    Only this build's own artifacts can be restored (from the local cache, and only if they pass ``check``); a module
    object that lost any other loses that entry.
    """
    if not published:
        return [], []
    refs = list(dict.fromkeys(art_key for module in published for art_key in module.refs))
    with ThreadPoolExecutor(WORKERS) as pool:
        present = {art_key for art_key, modified in zip(refs, pool.map(store.head, refs)) if modified is not None}
    sizes, lost, unfit = [], [], {}
    for module in published:
        for art_key, name in module.refs.items():
            if art_key in present:
                continue
            data = None if name is None else local_artifact(artifacts, name)
            if data is not None and (defect := check(name, data)):
                unfit[art_key] = defect
            if data is not None and art_key not in unfit:
                store.put(art_key, data)
                present.add(art_key)
                sizes.append(len(data))
            else:
                lost.append((module.key, art_key))
    lost = [(key, art_key) for key, art_key in lost if art_key not in present]
    dropped = []
    for key in {key for key, _ in lost}:
        dropped += [(key, art_key) for art_key in drop_missing(store, key, {a for k, a in lost if k == key})[1]]
    return sizes, [f"WARNING: {key} dropped its entry for {art_key}: the artifact vanished and "
                   + (f"the local copy fails the content check ({unfit[art_key]})." if art_key in unfit
                      else "is not in the local cache.") for key, art_key in dropped]


def upload(store, prefix: str, mappings: Path, digests: dict[str, str], seen: dict | None = None,
           since: datetime | None = None) -> tuple[int, list[str]]:
    """Upload the build's mappings: (objects put, warnings); ``seen`` are the module objects fetched at ``since``.

    A module whose upload fails is reported, and the others are still verified.
    """
    schema, entries = read_object(mappings.read_bytes())
    (owners, unreadable), started, notes = trace_owners(), time.time(), []
    if unreadable:
        notes.append(aggregate("target traces are unreadable and skipped", unreadable))
    per_module, orphans, evicted = {}, [], []
    names = [(input_hash, json.loads(line)[1]) for input_hash, line in entries.items()]
    artifacts = cache_artifacts()
    stored = Stored(store, [*(tombstone(prefix, input_hash, name) for input_hash, name in names),
                             *(artifact_key(prefix, name) for _, name in names),
                             *(f"{prefix}/modules/{digest}.jsonl" for digest in digests.values())])
    for input_hash, line in entries.items():
        if tombstone(prefix, input_hash, json.loads(line)[1]) in stored:
            evicted.append(line)
        elif (module := owners.get(input_hash)) in digests:
            per_module.setdefault(module, {})[input_hash] = line
        else:
            orphans.append(line)
    if evicted:
        notes.append(f"WARNING: {len(evicted)} mappings were evicted from the cache and are not uploaded: {evicted[:3]}")
    if orphans:
        notes.append(f"WARNING: {len(orphans)} mappings match no module trace and are not uploaded: {orphans[:3]}")
    fetched = since and since.replace(microsecond=0)      # a head's Last-Modified is whole seconds
    known = {key: blob for key, blob in (seen or {}).items() if blob is not None and stored.get(key, since) < fetched}
    tool = functools.cache(leantar)         # only a module archive needs it

    def check(name: str, data: bytes, module: str | None = None) -> str | None:
        folders = Path(*module.split(".")[:-1]) if module else None
        tree = None if module is None else (BUILD / "lib" / "lean" / folders, BUILD / "ir" / folders)
        return lean_artifact.defect(name, data, tool() if name.endswith(".ltar") else None, tree)

    def publish(module: str) -> Published | str:
        try:
            return upload_module(store, prefix, digests[module], schema, per_module[module], artifacts, stored, known,
                                 lambda name, data: check(name, data, module))
        except FAILURES as error:
            return f"{module} ({error})"

    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(publish, per_module))
    sent, failed = [r for r in results if isinstance(r, Published)], [r for r in results if isinstance(r, str)]
    if failed:
        notes.append(aggregate("module objects could not be published", failed))
    if absent := sorted(set().union(*(module.missing for module in sent))):
        notes.append(aggregate("own artifacts are missing locally and remotely and are left out of the published "
                               "module objects", absent))
    if refused := sorted({name: why for module in sent for name, why in module.refused.items()}.items()):
        notes.append(aggregate("own artifacts fail the content check and are not uploaded", [why for _, why in refused])
                     + f": the files in {BUILD} disagree with their traces, so delete it")
    restored, found = verify(store, [module for module in sent if module.refs], artifacts, check)
    sizes = [size for module in sent for size in module.puts] + restored
    print(f"lean cache: uploaded {len(sizes)} objects, {sum(sizes)} bytes ({time.time() - started:.0f}s)", flush=True)
    if replaced := [module.replaced for module in sent if module.replaced]:
        notes.append(aggregate("stored module objects were unusable and are replaced", replaced))
    return len(sizes), notes + found


def expire(store, key: str, cutoff: datetime) -> bool:
    """Delete ``key`` if it is still older than ``cutoff`` (it may have been refreshed since the listing)."""
    modified = store.head(key)
    if modified is not None and modified < cutoff:
        store.delete(key)
        return True
    return False


def references(store, keys: list[str]) -> dict[str, set[str]]:
    """Per module object, the artifact keys it names (none if it is gone or unreadable: it protects nothing)."""

    def named(key: str) -> set[str]:
        if (blob := store.get(key)) is None:
            return set()
        try:
            entries = read_object(blob.data)[1]
        except CacheError:
            return set()
        return {artifact_key(key.split("/modules/")[0], json.loads(line)[1]) for line in entries.values()}

    with ThreadPoolExecutor(WORKERS) as pool:
        return dict(zip(keys, pool.map(named, keys)))


def gc(store) -> None:
    """Expire module objects (and the stamp) by age, then artifacts no remaining module object names.

    R2 ignores conditional deletes, so an uploader may refresh an artifact between the age check and the delete: a
    module object published since the first listing (its time, size or etag differ) that names a deleted artifact is
    rewritten without those entries, unless the artifact was restored.
    """
    started = datetime.now(timezone.utc)
    listing = {key: (modified, size, etag) for key, modified, size, etag in store.list("lake/")}

    def delete_older(keys: list[str], cutoff: datetime) -> set[str]:
        with ThreadPoolExecutor(WORKERS) as pool:
            results = list(pool.map(lambda key: expire(store, key, cutoff), keys))
        return {key for key, was in zip(keys, results) if was}

    def module_object(key: str) -> bool:
        return "/modules/" in key and key.endswith(".jsonl")

    gone = delete_older([key for key, (modified, *_) in listing.items()
                         if not key.endswith(".art") and f"/{EVICTED}/" not in key and modified < started - EXPIRY],
                        started - EXPIRY)
    named = references(store, [key for key in listing if key not in gone and module_object(key)])
    referenced = set().union(*named.values())
    lost = delete_older([key for key, (modified, *_) in listing.items() if key.endswith(".art")
                         and key not in referenced and modified < started - IN_FLIGHT], started - IN_FLIGHT)
    relisted = {key: (modified, size, etag) for key, modified, size, etag in store.list("lake/")}
    resized = {}
    published = [key for key, fingerprint in relisted.items() if module_object(key) and fingerprint != listing.get(key)]
    for key, refs in references(store, published).items():
        if dangling := refs & (lost - relisted.keys()):
            if (size := drop_missing(store, key, dangling)[0]) is None:
                gone.add(key)
            else:
                resized[key] = size
    gone |= lost
    kept = [resized.get(key, size) for key, (_, size, _) in listing.items() if key not in gone]
    print(f"lean cache gc: kept {len(kept)} objects ({sum(kept)} bytes), deleted {len(gone & listing.keys())} objects "
          f"({sum(listing[key][1] for key in gone & listing.keys())} bytes)", flush=True)


def evict(store, prefix: str, objects: set[str], hashes: set[str], check=None,
          ban: bool = False) -> tuple[list[str], list[str], list[str]]:
    """Drop the entries for input ``hashes`` from every module object of the scope, and every entry of the ``objects``
    named; then delete the artifacts they named that no module object names any more. Each dropped pair whose artifact
    fails ``check(name, bytes)`` (every pair, with ``ban``) gets a tombstone, which makes `upload` refuse the pair for as
    long as the gc keeps it: a machine whose Lake cache holds the pair would otherwise publish it again. Returns (the
    entries dropped as `object: input hash`, the artifact keys deleted, the tombstones written).

    Each touched object is rewritten conditionally and re-merged over writers that changed it meanwhile. An uploader that
    names a deleted artifact after the final read has it restored or its entry dropped by its own `verify`.
    """
    keys = [key for key, *_ in store.list(f"{prefix}/modules/")]
    with ThreadPoolExecutor(WORKERS) as pool:
        blobs = list(pool.map(store.get, keys))
    dropped, named, pairs = [], set(), set()
    for key, blob in zip(keys, blobs):
        for _ in range(TRIES):
            if blob is None:
                break
            try:
                schema, entries = read_object(blob.data)
            except CacheError:      # names nothing; only an object asked for by name is removed
                if key in objects:
                    store.delete(key)
                break
            gone = {h: line for h, line in entries.items() if key in objects or h in hashes}
            kept = [line for h, line in entries.items() if h not in gone]
            if gone and kept and not store.put_if(key, ("\n".join([schema, *sorted(kept)]) + "\n").encode(), blob.etag):
                blob = store.get(key)
                continue
            if gone and not kept:
                store.delete(key)
            dropped += [f"{key.rsplit('/', 1)[1]}: {h}" for h in gone]
            pairs |= {(h, json.loads(line)[1]) for h, line in gone.items()}
            named |= {artifact_key(prefix, json.loads(line)[1]) for line in kept}
            break
        else:
            raise CacheError(f"{key}: other writers changed it {TRIES} times in a row")
    banned = []
    for input_hash, name in pairs:
        blob = store.get(artifact_key(prefix, name))
        if ban or (blob is not None and check is not None and check(name, blob.data)):
            store.put(tombstone(prefix, input_hash, name), b"1")        # not empty: `head` is a ranged GET
            banned.append(f"{input_hash}.{name}")
    lost = sorted({artifact_key(prefix, name) for _, name in pairs} - named)
    for art_key in lost:
        store.delete(art_key)
    return dropped, lost, banned


def gc_if_due(store) -> None:
    """Run `gc` if the stamp is old (not atomic: two machines may both run it, and each gc is safe on its own)."""
    modified = store.head(STAMP)
    if modified is None or datetime.now(timezone.utc) - modified > GC_EVERY:
        store.put(STAMP, b"1")      # not empty: `head` is a ranged GET, which an empty object cannot satisfy
        gc(store)


def share(prefix: str, mappings: Path, digests: dict[str, str], seen: dict,
          since: datetime) -> tuple[int, list[str]]:
    """Upload what a build touched, then gc if due: (objects uploaded, warnings and banners to repeat)."""
    objects, notes = 0, []
    with guarded("Lean cache upload", "this build is not shared: other machines will rebuild it.", notes):
        store = Store()
        objects, found = upload(store, prefix, mappings, digests, seen, since)
        notes += found
        with guarded("Lean cache gc", "expired objects stay until a later gc succeeds.", notes):
            gc_if_due(store)
    return objects, notes


def build(targets: list[str], no_cache: bool) -> int:
    """`lake build` (exit status returned) with a fetch before and an upload of what it touched after.

    The toolchain is guarded first (SystemExit), also without the cache. The cache's warnings are repeated after
    Lake's output, so the last lines never read as a cached build.
    """
    if linked(BUILD.parent):
        raise SystemExit(f"refusing to build: {BUILD.parent} is a link, so its build is another tree's: replace it with a "
                         "directory (formal/.lake/packages may be linked)")
    if linked(BUILD):
        clear_build(f"{BUILD} is a link to another tree's build")
    known = guard_toolchain()
    if no_cache:
        with contextlib.suppress(FileNotFoundError):
            remove_tree(BUILD)
        with tempfile.TemporaryDirectory() as cache:
            status = lake("build", *targets, env={"LAKE_CACHE_DIR": cache}).returncode
        if fault := compiler_fault(known):
            print(untrusted(fault), file=sys.stderr, flush=True)
            return COMPILER_CHANGED
        return status
    if shared := shared_paths():
        clear_build(f"{len(shared)} trace or hash files are linked from another path ({shared[0]}, ...)")
    seen, since, banners, notes, uploaded, digests = {}, datetime.now(timezone.utc), [], [], 0, {}
    prefix = scope_of(known[0], known[2])
    fetch_banners = try_fetch(prefix, seen, notes)
    banners += fetch_banners
    with guarded("Lean cache upload", "this build is not shared: other machines will rebuild it.", banners):
        digests = closure_digests()     # before the build: `settled` drops the modules edited meanwhile
    notes[:0] = banners
    with tempfile.TemporaryDirectory() as tmp:
        mappings = Path(tmp, "mappings.jsonl")
        # restored into the build directories: a module Lake reuses from its cache is otherwise left there, and
        # `lake env lean` (tools/lean_imports.py, tools/formalization_map.py) cannot import it
        status = lake("build", "-o", str(mappings), *targets, env={"LAKE_RESTORE_ARTIFACTS": "true"}).returncode
        fault = compiler_fault(known)
        if fault:
            digests = {}
            notes.append(untrusted(fault))
        if digests and (shared := shared_paths()):
            digests = {}
            notes.append(aggregate("build files are linked from another path and nothing from this build is shared: "
                                   "never link formal/.lake/build between checkouts", shared))
        if digests:
            digests, edited = settled(digests)
            notes += edited
        if digests and mappings.exists():
            uploaded, failed = share(prefix, mappings, digests, seen, since)
            notes += failed
        elif digests and not status:
            notes.append("WARNING: Lake wrote no mappings file after a successful build: nothing from it is shared.")
    result = f"failed (exit {status})" if status else "succeeded"
    if fault:
        print(f"lean cache: lake build {result}, but its compiler is not trusted: failing with exit "
              f"{COMPILER_CHANGED}", flush=True)
    elif fetch_banners:
        print(f"lean cache: lake build {result}; the fetch failed, {uploaded} objects uploaded", flush=True)
    elif status or not notes:
        fetched = sum(body is not None for body in seen.values())
        outcome = f"lake build {result}; " if status else ""
        print(f"lean cache: {outcome}{fetched} modules fetched, {uploaded} objects uploaded", flush=True)
    for note in notes:
        print(note, file=sys.stderr, flush=True)
    return COMPILER_CHANGED if fault else status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build", "fetch", "gc", "evict"))
    parser.add_argument("targets", nargs="*", help="`build` only: the Lake targets")
    parser.add_argument("--module", action="append", default=[], metavar="M",
                        help="`evict` only: a module whose current module object is removed with all its entries")
    parser.add_argument("--input-hash", action="append", default=[], metavar="H",
                        help="`evict` only: an input hash whose entries are removed from every module object")
    parser.add_argument("--ban", action="store_true",
                        help="`evict` only: also ban every dropped pair from upload (default: only pairs whose "
                             "artifact fails the content check)")
    parser.add_argument("--no-cache", action="store_true",
                        help="`build` only: delete formal/.lake/build, elaborate every module locally, no "
                             "fetch or upload (the toolchain guard still refuses unsupported or changed ones)")
    args = parser.parse_args()
    if args.command == "build":
        return build(args.targets, args.no_cache)
    try:
        if args.command == "fetch":
            notes = []
            banners = try_fetch(scope(), notes=notes)
            for note in notes:
                print(note, file=sys.stderr, flush=True)
            return 1 if banners else 0
        if args.command == "evict":
            if not (args.module or args.input_hash) or any(not INPUT_HASH.fullmatch(h) for h in args.input_hash):
                parser.error("evict needs --module and/or --input-hash (16 lowercase hex digits)")
            prefix, digests = scope(), closure_digests()
            if unknown := [m for m in args.module if m not in digests]:
                parser.error(f"unknown modules: {', '.join(unknown)}")
            tool = functools.cache(leantar)
            dropped, deleted, banned = evict(
                Store(), prefix, {f"{prefix}/modules/{digests[m]}.jsonl" for m in args.module}, set(args.input_hash),
                lambda name, data: lean_artifact.defect(name, data, tool() if name.endswith(".ltar") else None), args.ban)
            print(f"lean cache evict: dropped {len(dropped)} entries, deleted {len(deleted)} artifacts, "
                  f"banned {len(banned)} pairs", flush=True)
            for line in dropped:
                print(f"  dropped {line}", flush=True)
            for line in banned:
                print(f"  banned {line}", flush=True)
            if dropped:
                print("A machine that fetched a dropped entry keeps it in its Lake cache: delete that machine's "
                      "$LAKE_CACHE_DIR (`lake env printenv LAKE_CACHE_DIR`) and `formal/.lake/build`, or it re-records "
                      "the entry.", flush=True)
        else:
            gc(Store())
    except FAILURES as error:
        raise SystemExit(f"the Lean cache {args.command} failed: {error}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
