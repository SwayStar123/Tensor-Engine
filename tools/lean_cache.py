"""Share Lean build outputs between machines, one module at a time, through a private S3 bucket (Cloudflare R2).

    python tools/lean_cache.py build [targets...] [--no-cache]   # fetch, `lake build`, upload what was built
    python tools/lean_cache.py fetch                              # only the download
    python tools/lean_cache.py gc                                 # expire old module objects and unreferenced artifacts

Needs R2_ENDPOINT, R2_BUCKET, R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY. Lake's artifact cache keys every output by an
input hash; the closure digest below only selects which mappings to download, Lake's own input hash decides what is
used, so a stale or missing entry costs a rebuild, never a wrong result. Module objects expire by age (live ones are
re-put weekly); an artifact is deleted once no module object names it and it is older than the in-flight grace.
"""
from __future__ import annotations

import argparse
import contextlib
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
import subprocess
import sys
import secrets
import stat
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
from tools import lean_identity  # noqa: E402
from tools.lean_import_closure import imports  # noqa: E402

FORMAL = ROOT / "formal"
BUILD = FORMAL / ".lake" / "build"
WORKERS = 64
RETRIES = 4                 # per request, for transient failures (R2 answers some PUTs with 500 under load)
BACKOFF = 0.5               # seconds, doubled per retry
TRANSIENT = (429, 500, 502, 503, 504)
REFRESH = timedelta(days=7)         # re-put an identical module object this old, so live ones outlast EXPIRY
EXPIRY = timedelta(days=30)
IN_FLIGHT = timedelta(days=1)       # an unreferenced artifact this young may belong to an upload still publishing
TRIES = 8                           # conditional puts of one module object before giving up
GC_EVERY = timedelta(days=1)
STAMP = "lake/gc-stamp"
CREDENTIALS = ("R2_ENDPOINT", "R2_BUCKET", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
SERVICE = ('[[cache.service]]\nname = "r2"\nkind = "s3"\n'
           'artifactEndpoint = "{url}"\nrevisionEndpoint = "{url}"\n')
ARTIFACT_NAME = re.compile(r"[0-9a-f]{16}(\.[A-Za-z0-9]+)*")      # Lake's content hash plus extensions: never a path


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
        self.endpoint = urlparse(os.environ["R2_ENDPOINT"])
        if self.endpoint.scheme != "https":
            raise CacheError("R2_ENDPOINT must be an https URL")
        self.bucket = os.environ["R2_BUCKET"]
        self.access, self.secret = os.environ["R2_ACCESS_KEY_ID"], os.environ["R2_SECRET_ACCESS_KEY"]
        self.idle = queue.LifoQueue()

    def connect(self) -> http.client.HTTPSConnection:
        host, port, context = self.endpoint.hostname, self.endpoint.port, ssl.create_default_context()
        if not (proxy_url := os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")):
            return http.client.HTTPSConnection(host, port, timeout=60, context=context)
        proxy = urlparse(proxy_url)
        if proxy.scheme != "http":
            raise CacheError("HTTPS_PROXY must be an http:// URL")
        conn = http.client.HTTPSConnection(proxy.hostname, proxy.port, timeout=60, context=context)
        conn.set_tunnel(host, port)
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
                    continue
                if attempt == RETRIES:
                    raise CacheError(f"{method} {key}: {type(error).__name__}") from error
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
        status, headers, _ = self.request("GET", key, ok=(200, 206, 404), extra={"range": "bytes=0-0"})
        if status == 404:
            return None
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
        """Yield (key, last modified, size) of every object under ``prefix``."""
        token = None
        while True:
            query = {"list-type": "2", "prefix": prefix, **({"continuation-token": token} if token else {})}
            data = self.request("GET", "", query)[2]
            with parsing(f"listing of {prefix}"):
                root = ET.fromstring(data)
                page = [(item.findtext("{*}Key"), datetime.fromisoformat(item.findtext("{*}LastModified")),
                         int(item.findtext("{*}Size"))) for item in root.iterfind("{*}Contents")]
                token = root.findtext("{*}NextContinuationToken")
            yield from page
            if not token:
                return


@contextlib.contextmanager
def signing_proxy(store, allowed: set[str]):
    """A localhost endpoint (yields its URL) for Lake's unsigned GETs: only the ``allowed`` keys, under a secret token."""
    token = secrets.token_urlsafe(32)

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            first, _, key = unquote(urlparse(self.path).path.lstrip("/")).partition("/")
            blob = None
            if hmac.compare_digest(first.encode(), token.encode()) and key in allowed:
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
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/{token}"
    finally:
        server.shutdown()
        server.server_close()


def lake(*args: str, env: dict | None = None, **kwargs) -> subprocess.CompletedProcess:
    """`lake` in formal/ without the store credentials in its environment."""
    return subprocess.run([lean_identity.lake_path(), *args], cwd=FORMAL, env={**lean_identity.tool_env(), **(env or {})},
                          **kwargs)


def scope() -> str:
    """`lake/<toolchain>/<platform>/<compiler digest>`: native objects are only trusted with the compiler that made them."""
    toolchain = re.sub(r"[^A-Za-z0-9._-]", "-", (FORMAL / "lean-toolchain").read_text().strip())
    try:
        compiler = lean_identity.compiler_digest(FORMAL, {})[:16]
    except (subprocess.CalledProcessError, ValueError) as error:
        raise CacheError(f"cannot identify the Lean compiler ({type(error).__name__})") from error
    return f"lake/{toolchain}/{platform.system()}-{platform.machine()}/{compiler}".lower()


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
            deps = sorted(digest(i) for i in imports(sources[module].decode(errors="replace")) if i in sources)
            text = "\n".join([config, module, hashlib.sha256(sources[module]).hexdigest(), *deps])
            digests[module] = hashlib.sha256(text.encode()).hexdigest()
            active.discard(module)
        return digests[module]

    return {module: digest(module) for module in sources}


def warn(message: str) -> str:
    """Print the warning banner and return it, for `build` to repeat once Lake's output is done."""
    bar = "=" * 78
    banner = f"{bar}\nWARNING: {message}\n{bar}"
    print(banner, file=sys.stderr, flush=True)
    return banner


def fetch_mathlib() -> None:
    if lake("exe", "cache", "get").returncode:
        raise CacheError("`lake exe cache get` failed: Mathlib's prebuilt modules were not downloaded")


def read_object(blob: bytes) -> tuple[str, dict[str, str]]:
    """(schema line, {input hash: mappings line}) of a mappings file or module object."""
    with parsing("mappings"):
        schema, *lines = blob.decode().splitlines()
        json.loads(schema)
        entries = {}
        for line in lines:
            pair = json.loads(line)
            if not (isinstance(pair, list) and len(pair) == 2 and all(isinstance(part, str) for part in pair)
                    and ARTIFACT_NAME.fullmatch(pair[1])):
                raise ValueError(line)
            entries[pair[0]] = line
        return schema, entries


def artifact_key(prefix: str, name: str) -> str:
    return f"{prefix}/{name.split('.')[0]}.art"


def fetch(prefix: str, seen: dict | None = None) -> None:
    """Download the cached modules; ``seen`` collects each module object (None: absent) for the upload."""
    fetch_mathlib()
    store, started = Store(), time.time()
    digests = closure_digests()
    keys = [f"{prefix}/modules/{digest}.jsonl" for digest in digests.values()]
    with ThreadPoolExecutor(WORKERS) as pool:
        blobs = list(pool.map(store.get, keys))
    if seen is not None:
        seen.update(zip(keys, blobs))
    found = [read_object(blob.data) for blob in blobs if blob is not None]
    if found:
        if len({schema for schema, _ in found}) > 1:
            raise CacheError("module objects disagree on the mappings schema")
        entries = dict.fromkeys(line for _, lines in found for line in lines.values())
        allowed = {artifact_key(prefix, json.loads(line)[1]) for line in entries}
        with tempfile.TemporaryDirectory() as tmp, signing_proxy(store, allowed) as url:
            mappings, config = Path(tmp, "mappings.jsonl"), Path(tmp, "lake.toml")
            mappings.write_text("\n".join([found[0][0], *entries]) + "\n")
            config.write_text(SERVICE.format(url=url))
            done = lake("cache", "get", str(mappings), f"--scope={prefix}", "--service=r2",
                        env={"LAKE_CONFIG": str(config), "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"})
        if done.returncode:
            raise CacheError(f"`lake cache get` exited {done.returncode}")
    print(f"lean cache: {len(found)} of {len(digests)} modules found, {len(digests) - len(found)} missed "
          f"({time.time() - started:.0f}s)", flush=True)


def try_fetch(prefix: str, seen: dict | None = None) -> str | None:
    """The warning banner if the fetch failed."""
    try:
        fetch(prefix, seen)
    except FAILURES as error:
        return warn(f"the shared cache fetch failed: {error}; the modules it did not deliver are not cached locally.")
    return None


TRACE = re.compile(r"lib/lean/(?P<lib>.+)\.trace|ir/(?P<ir>.+)\.c\.o\.(?:no)?export\.trace|bin/(?P<exe>.+?)(?:\.exe)?\.trace")


def trace_module(relative: str, exes: dict[str, str]) -> str | None:
    """The module owning the target whose trace file is ``relative`` to the build directory."""
    if not (found := TRACE.fullmatch(relative)):
        return None
    return exes.get(found["exe"]) if found["exe"] else (found["lib"] or found["ir"]).replace("/", ".")


def trace_owners() -> dict[str, str]:
    """Input hash -> owning module, from the `depHash` of every target trace."""
    lakefile = tomllib.loads((FORMAL / "lakefile.toml").read_text())
    exes = {exe.get("exeName", exe["name"]): exe["root"] for exe in lakefile.get("lean_exe", [])}
    owners = {}
    for trace in BUILD.rglob("*.trace"):
        if module := trace_module(trace.relative_to(BUILD).as_posix(), exes):
            with parsing(f"trace {trace.name}"):
                owners[json.loads(trace.read_text())["depHash"]] = module
    return owners


def is_fresh(modified: datetime | None) -> bool:
    return modified is not None and datetime.now(timezone.utc) - modified < REFRESH


def local_artifact(artifacts: Path, name: str) -> bytes | None:
    """The bytes of a regular file (not a link) named ``name`` in the artifact directory, else None."""
    path = artifacts / name
    try:
        regular = stat.S_ISREG(os.lstat(path).st_mode)
    except FileNotFoundError:
        return None
    return path.read_bytes() if regular else None


class Published(NamedTuple):
    objects: int
    size: int
    replaced: str | None    # the key and why, when the stored object was unreadable or had another schema
    key: str
    refs: dict[str, str]    # artifact key -> name, of a module object put here (empty: left as it was)


def upload_module(store, prefix: str, digest: str, schema: str, entries: dict[str, str],
                  artifacts: Path, listing: dict[str, datetime], known: dict[str, Blob]) -> Published:
    """Put a module's mappings, merged over the stored ones, after their artifacts.

    ``listing`` maps the scope's stored keys to their last-modified times, ``known`` holds the module objects already
    fetched and unchanged since. An entry stays only if its artifact is listed or was put here from the local cache; an
    unchanged fresh object is left. The put is conditional on the merged-over object: if another writer changed it
    meanwhile, merge over theirs and try again.
    """
    key, sent, here = f"{prefix}/modules/{digest}.jsonl", [0, 0], set()
    blob = known[key] if key in known else store.get(key) if key in listing else None
    for _ in range(TRIES):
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
        kept, refs = {}, {}
        for input_hash, line in {**old, **entries}.items():
            name = json.loads(line)[1]
            art_key = artifact_key(prefix, name)
            if art_key not in listing and art_key not in here and (data := local_artifact(artifacts, name)) is not None:
                store.put(art_key, data)
                here.add(art_key)
                sent[0], sent[1] = sent[0] + 1, sent[1] + len(data)
            if art_key in listing or art_key in here:
                kept[input_hash], refs[art_key] = line, name
        body = ("\n".join([schema, *sorted(kept.values())]) + "\n").encode()
        if blob is not None and body == blob.data and is_fresh(listing.get(key)):
            return Published(sent[0], sent[1], replaced, key, {})
        if store.put_if(key, body, None if blob is None else blob.etag):
            return Published(sent[0] + 1, sent[1] + len(body), replaced, key, refs)
        blob = store.get(key)
    raise CacheError(f"{key}: other writers changed it {TRIES} times in a row")


def cache_artifacts() -> Path:
    done = lake("env", sys.executable, "-c", "import os; print(os.environ['LAKE_CACHE_DIR'])",
                capture_output=True, text=True)
    if done.returncode or not done.stdout.strip():
        raise CacheError("`lake env` gave no cache directory")
    return Path(done.stdout.strip(), "artifacts")


def verify(store, prefix: str, published: list[Published], artifacts: Path) -> tuple[int, int, list[str]]:
    """After publishing, restore artifacts a concurrent gc deleted: (objects, bytes put, warnings).

    A module object whose artifact cannot be restored from the local cache is deleted.
    """
    if not published:
        return 0, 0, []
    present, objects, size, notes = {key for key, _, _ in store.list(f"{prefix}/")}, 0, 0, []
    for module in published:
        for art_key, name in module.refs.items():
            if art_key in present:
                continue
            if (data := local_artifact(artifacts, name)) is None:
                store.delete(module.key)
                notes.append(f"WARNING: {module.key} was deleted: its artifact {art_key} vanished and is not in the "
                             "local cache.")
                break
            store.put(art_key, data)
            present.add(art_key)
            objects, size = objects + 1, size + len(data)
    return objects, size, notes


def upload(store, prefix: str, mappings: Path, digests: dict[str, str], seen: dict | None = None,
           since: datetime | None = None) -> tuple[int, list[str]]:
    """Upload the build's mappings: (objects sent, warnings); ``seen`` are the module objects fetched at ``since``."""
    schema, entries = read_object(mappings.read_bytes())
    owners, started = trace_owners(), time.time()
    per_module, orphans = {}, []
    for input_hash, line in entries.items():
        if (module := owners.get(input_hash)) in digests:
            per_module.setdefault(module, {})[input_hash] = line
        else:
            orphans.append(line)
    if orphans:
        print(f"WARNING: {len(orphans)} mappings match no module trace and are not uploaded: {orphans[:3]}",
              file=sys.stderr, flush=True)
    artifacts, listing = cache_artifacts(), {key: modified for key, modified, _ in store.list(f"{prefix}/")}
    known = {key: blob for key, blob in (seen or {}).items() if blob is not None and listing.get(key, since) < since}
    with ThreadPoolExecutor(WORKERS) as pool:
        sent = list(pool.map(lambda module: upload_module(store, prefix, digests[module], schema, per_module[module],
                                                          artifacts, listing, known), per_module))
    extra, extra_size, notes = verify(store, prefix, [module for module in sent if module.refs], artifacts)
    objects, size = extra + sum(m.objects for m in sent), extra_size + sum(m.size for m in sent)
    print(f"lean cache: uploaded {objects} objects, {size} bytes ({time.time() - started:.0f}s)", flush=True)
    if replaced := [module.replaced for module in sent if module.replaced]:
        notes.append(f"WARNING: {len(replaced)} stored module objects were unusable and are replaced: "
                     f"{', '.join(replaced[:3])}{', ...' if len(replaced) > 3 else ''}")
    for note in notes:
        print(note, file=sys.stderr, flush=True)
    return objects, notes


def expire(store, key: str, cutoff: datetime) -> bool:
    """Delete ``key`` if it is still older than ``cutoff`` (it may have been refreshed since the listing)."""
    modified = store.head(key)
    if modified is not None and modified < cutoff:
        store.delete(key)
        return True
    return False


def is_module_object(key: str) -> bool:
    return "/modules/" in key and key.endswith(".jsonl")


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
    module object published since the first listing that names a deleted artifact is deleted too, unless the
    artifact was restored.
    """
    started = datetime.now(timezone.utc)
    listing = {key: (modified, size) for key, modified, size in store.list("lake/")}

    def delete_older(keys: list[str], cutoff: datetime) -> set[str]:
        with ThreadPoolExecutor(WORKERS) as pool:
            results = list(pool.map(lambda key: expire(store, key, cutoff), keys))
        return {key for key, was in zip(keys, results) if was}

    gone = delete_older([key for key, (modified, _) in listing.items()
                         if not key.endswith(".art") and modified < started - EXPIRY], started - EXPIRY)
    named = references(store, [key for key in listing if key not in gone and is_module_object(key)])
    referenced = set().union(*named.values())
    lost = delete_older([key for key, (modified, _) in listing.items() if key.endswith(".art")
                         and key not in referenced and modified < started - IN_FLIGHT], started - IN_FLIGHT)
    relisted = {key: modified for key, modified, _ in store.list("lake/")}
    published = [key for key, modified in relisted.items()
                 if is_module_object(key) and (key not in listing or modified != listing[key][0])]
    for key, refs in references(store, published).items():
        if refs & (lost - relisted.keys()):
            store.delete(key)
            gone.add(key)
    gone |= lost
    kept = [size for key, (_, size) in listing.items() if key not in gone]
    print(f"lean cache gc: kept {len(kept)} objects ({sum(kept)} bytes), deleted {len(gone & listing.keys())} objects "
          f"({sum(listing[key][1] for key in gone & listing.keys())} bytes)", flush=True)


def gc_if_due(store) -> None:
    modified = store.head(STAMP)
    if modified is None or datetime.now(timezone.utc) - modified > GC_EVERY:
        store.put(STAMP, b"1")      # not empty: `head` is a ranged GET, which an empty object cannot satisfy
        gc(store)


def share(prefix: str, mappings: Path, digests: dict[str, str], seen: dict,
          since: datetime) -> tuple[int, list[str]]:
    """Upload what a build touched, then gc if due: (objects uploaded, warnings and banners to repeat)."""
    try:
        store = Store()
        objects, notes = upload(store, prefix, mappings, digests, seen, since)
    except FAILURES as error:
        return 0, [warn(f"the Lean cache upload failed: {error}; this build is not shared: other machines will "
                        "rebuild it.")]
    try:
        gc_if_due(store)
    except FAILURES as error:
        notes.append(warn(f"the Lean cache gc failed: {error}; expired objects stay until a later gc succeeds."))
    return objects, notes


def build(targets: list[str], no_cache: bool) -> int:
    """`lake build` (exit status returned) with a fetch before and an upload of what it touched after.

    The cache's warnings are repeated after Lake's output, so the last lines never read as a cached build.
    """
    if no_cache:
        with contextlib.suppress(FileNotFoundError):
            shutil.rmtree(BUILD)
        with tempfile.TemporaryDirectory() as cache:
            return lake("build", *targets, env={"LAKE_CACHE_DIR": cache}).returncode
    seen, since, notes, uploaded, digests, unshared = {}, datetime.now(timezone.utc), [], 0, {}, None
    try:
        prefix = scope()
    except FAILURES as error:
        prefix = None
        unshared = warn(f"the Lean cache cannot be used: {error}; this build neither uses nor shares it.")
    else:
        unshared = try_fetch(prefix, seen)
    if unshared:
        notes.append(unshared)
    if prefix is not None:
        try:
            digests = closure_digests()     # before the build: sources edited meanwhile must not be filed under new digests
        except FAILURES as error:
            notes.append(warn(f"the Lean cache upload failed: {error}; this build is not shared: other machines will "
                              "rebuild it."))
    with tempfile.TemporaryDirectory() as tmp:
        mappings = Path(tmp, "mappings.jsonl")
        status = lake("build", "-o", str(mappings), *targets).returncode
        if digests and mappings.exists():
            uploaded, failed = share(prefix, mappings, digests, seen, since)
            notes += failed
    result = f"failed (exit {status})" if status else "succeeded"
    if unshared:
        print(f"lean cache: lake build {result} without the shared cache", flush=True)
    elif status or not notes:
        fetched = sum(body is not None for body in seen.values())
        outcome = f"lake build {result}; " if status else ""
        print(f"lean cache: {outcome}{fetched} modules fetched, {uploaded} objects uploaded", flush=True)
    for note in notes:
        print(note, file=sys.stderr, flush=True)
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build", "fetch", "gc"))
    parser.add_argument("targets", nargs="*", help="`build` only: the Lake targets")
    parser.add_argument("--no-cache", action="store_true",
                        help="`build` only: delete formal/.lake/build, elaborate every module locally, no fetch or upload")
    args = parser.parse_args()
    if args.command == "build":
        return build(args.targets, args.no_cache)
    try:
        if args.command == "fetch":
            return 1 if try_fetch(scope()) else 0
        gc(Store())
    except FAILURES as error:
        raise SystemExit(f"the Lean cache {args.command} failed: {error}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
