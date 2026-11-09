"""Share Lean build outputs between machines, one module at a time, through a private S3 bucket (Cloudflare R2).

    python tools/lean_cache.py build [targets...] [--no-cache]   # fetch, `lake build`, upload what was built
    python tools/lean_cache.py fetch                              # only the download
    python tools/lean_cache.py gc                                 # delete objects last written over 30 days ago

Needs R2_ENDPOINT, R2_BUCKET, R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY. Lake's artifact cache keys every output by an
input hash; the closure digest below only selects which mappings to download, Lake's own input hash decides what is
used, so a stale or missing entry costs a rebuild, never a wrong result.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import http.client
import http.server
import json
import os
import platform
import re
import shutil
import ssl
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
from urllib.parse import quote, unquote, urlencode, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # this checkout, not the editable install
from tools.lean_import_closure import imports  # noqa: E402

FORMAL = ROOT / "formal"
BUILD = FORMAL / ".lake" / "build"
WORKERS = 32
REFRESH = timedelta(days=7)         # re-put an identical entry this old, so live entries outlast EXPIRY
EXPIRY = timedelta(days=30)
GC_EVERY = timedelta(days=1)
STAMP = "lake/gc-stamp"
CREDENTIALS = ("R2_ENDPOINT", "R2_BUCKET", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
SERVICE = ('[[cache.service]]\nname = "r2"\nkind = "s3"\n'
           'artifactEndpoint = "http://127.0.0.1:{port}"\nrevisionEndpoint = "http://127.0.0.1:{port}"\n')


class CacheError(Exception):
    """The remote store or `lake cache get` failed (never carries credentials)."""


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


class Store:
    """The bucket over the S3 REST API: path-style URLs, one keep-alive connection per thread."""

    def __init__(self):
        missing = [name for name in CREDENTIALS if not os.environ.get(name)]
        if missing:
            raise CacheError(f"missing environment variables: {', '.join(missing)}")
        self.endpoint = urlparse(os.environ["R2_ENDPOINT"])
        self.bucket = os.environ["R2_BUCKET"]
        self.access, self.secret = os.environ["R2_ACCESS_KEY_ID"], os.environ["R2_SECRET_ACCESS_KEY"]
        self.local = threading.local()

    def connection(self) -> http.client.HTTPConnection:
        if conn := getattr(self.local, "conn", None):
            return conn
        host, port = self.endpoint.hostname, self.endpoint.port
        if self.endpoint.scheme != "https":
            conn = http.client.HTTPConnection(host, port, timeout=60)
        elif proxy := urlparse(os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or ""):
            conn = http.client.HTTPSConnection(proxy.hostname, proxy.port, timeout=60,
                                               context=ssl.create_default_context())
            login = f"{unquote(proxy.username)}:{unquote(proxy.password or '')}".encode() if proxy.username else b""
            auth = {"Proxy-Authorization": f"Basic {base64.b64encode(login).decode()}"} if login else None
            conn.set_tunnel(host, port, auth)
        else:
            conn = http.client.HTTPSConnection(host, port, timeout=60, context=ssl.create_default_context())
        self.local.conn = conn
        return conn

    def request(self, method: str, key: str, query: dict | None = None, body: bytes = b"", ok=(200,)):
        """(status, headers, data) of a request whose status is in ``ok`` or 404; anything else raises."""
        query, path = query or {}, f"/{self.bucket}/{key}"
        payload = hashlib.sha256(body).hexdigest()
        headers = {"host": self.endpoint.netloc, "x-amz-content-sha256": payload,
                   "x-amz-date": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}
        headers["authorization"] = authorization(method, path, query, headers, payload,
                                                 self.access, self.secret, "auto")
        target = quote(path, safe="/-_.~") + (f"?{urlencode(sorted(query.items()), quote_via=quote)}" if query else "")
        for attempt in (0, 1):      # a kept-alive connection the server closed fails once, then reconnects
            conn = self.connection()
            try:
                conn.request(method, target, body or None, headers)
                response = conn.getresponse()
                data = response.read()
                break
            except (OSError, http.client.HTTPException) as error:
                conn.close()
                self.local.conn = None
                if attempt:
                    raise CacheError(f"{method} {key}: {type(error).__name__}") from error
        if response.status not in (*ok, 404):
            raise CacheError(f"{method} {key}: HTTP {response.status}")
        return response.status, response.headers, data

    def get(self, key: str) -> bytes | None:
        status, _, data = self.request("GET", key)
        return None if status == 404 else data

    def head(self, key: str) -> datetime | None:
        """Last-Modified of the object, None if absent."""
        status, headers, _ = self.request("HEAD", key)
        return None if status == 404 else parsedate_to_datetime(headers["Last-Modified"])

    def put(self, key: str, data: bytes) -> None:
        self.request("PUT", key, body=data)

    def delete(self, key: str) -> None:
        self.request("DELETE", key, ok=(200, 204))

    def list(self, prefix: str):
        """Yield (key, last modified, size) of every object under ``prefix``."""
        token = None
        while True:
            query = {"list-type": "2", "prefix": prefix, **({"continuation-token": token} if token else {})}
            root = ET.fromstring(self.request("GET", "", query)[2])
            ns = {"s3": root.tag.partition("}")[0].lstrip("{")}
            for item in root.findall("s3:Contents", ns):
                key, modified, size = (item.findtext(f"s3:{name}", namespaces=ns) for name in ("Key", "LastModified", "Size"))
                yield key, datetime.fromisoformat(modified), int(size)
            token = root.findtext("s3:NextContinuationToken", namespaces=ns)
            if not token:
                return


def make_store() -> Store:
    return Store()


class SigningProxy:
    """A localhost endpoint for Lake's unsigned GETs: each is answered from the (private) store."""

    def __init__(self, store):
        self.errors: list[str] = []
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                try:
                    data = store.get(unquote(self.path.lstrip("/")))
                except (CacheError, OSError) as error:
                    owner.errors.append(str(error))
                    self.send_error(502)
                    return
                if data is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)

    @property
    def port(self) -> int:
        return self.server.server_address[1]

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def lake(*args: str, env: dict | None = None, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(["lake", *args], cwd=FORMAL, env={**os.environ, **(env or {})}, **kwargs)


def scope() -> str:
    """`lake/<toolchain>/<platform>`: native objects are only trusted on their own platform."""
    toolchain = re.sub(r"[^A-Za-z0-9._-]", "-", (FORMAL / "lean-toolchain").read_text().strip())
    return f"lake/{toolchain}/{platform.system()}-{platform.machine()}".lower()


def closure_digests() -> dict[str, str]:
    """Per project module: sha256 over the config and the source of the module and everything it imports."""
    sources = {}
    for folder, dirs, files in os.walk(FORMAL):
        dirs[:] = [d for d in dirs if d != ".lake"]
        for name in files:
            if name.endswith(".lean"):
                path = Path(folder, name)
                sources[".".join(path.relative_to(FORMAL).with_suffix("").parts)] = path.read_bytes()
    hashes = {module: hashlib.sha256(text).hexdigest() for module, text in sources.items()}
    deps = {module: [i for i in imports(text.decode()) if i in sources] for module, text in sources.items()}
    config = hashlib.sha256(b"".join((FORMAL / name).read_bytes() for name in
                                     ("lean-toolchain", "lakefile.toml", "lake-manifest.json"))).hexdigest()
    digests = {}
    for module in sources:
        closure, pending = set(), [module]
        while pending:
            if (current := pending.pop()) not in closure:
                closure.add(current)
                pending.extend(deps[current])
        listing = "".join(f"{name}\t{hashes[name]}\n" for name in sorted(closure))
        digests[module] = hashlib.sha256(f"{config}\n{listing}".encode()).hexdigest()
    return digests


def warn(what: str, error: Exception, consequence: str) -> None:
    bar = "=" * 78
    print(f"{bar}\nWARNING: the Lean cache {what} failed: {error}\n{consequence}\n{bar}", file=sys.stderr)


def fetch_mathlib() -> None:
    if lake("exe", "cache", "get").returncode:
        raise CacheError("`lake exe cache get` (Mathlib) failed")


def fetch() -> None:
    fetch_mathlib()
    store, prefix, started = make_store(), scope(), time.time()
    digests = closure_digests()
    with ThreadPoolExecutor(WORKERS) as pool:
        objects = pool.map(lambda digest: store.get(f"{prefix}/modules/{digest}.jsonl"), digests.values())
        found = [blob.decode() for blob in objects if blob is not None]
    if found:
        schema = found[0].splitlines()[0]
        entries = dict.fromkeys(line for text in found for line in text.splitlines()[1:])
        with tempfile.TemporaryDirectory() as tmp, SigningProxy(store) as proxy:
            mappings, config = Path(tmp, "mappings.jsonl"), Path(tmp, "lake.toml")
            mappings.write_text("\n".join([schema, *entries]) + "\n")
            config.write_text(SERVICE.format(port=proxy.port))
            done = lake("cache", "get", str(mappings), f"--scope={prefix}", "--service=r2",
                        env={"LAKE_CONFIG": str(config), "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"})
        if done.returncode:
            raise CacheError(f"`lake cache get` exited {done.returncode}"
                             + "".join(f"; store: {error}" for error in proxy.errors[:1]))
    print(f"lean cache: {len(found)} of {len(digests)} modules found, {len(digests) - len(found)} missed "
          f"({time.time() - started:.0f}s)")


def try_fetch() -> int:
    try:
        fetch()
    except CacheError as error:
        warn("fetch", error, "`lake build` will rebuild what is missing (hours for a cold project).")
        return 1
    return 0


def trace_module(relative: str, exes: dict[str, str]) -> str | None:
    """The module owning the target whose trace file is ``relative`` to the build directory."""
    for folder, suffix in (("lib/lean/", ".trace"), ("ir/", ".c.o.export.trace"), ("ir/", ".c.o.noexport.trace")):
        if relative.startswith(folder) and relative.endswith(suffix):
            return relative[len(folder):-len(suffix)].replace("/", ".")
    return exes.get(relative[4:-6]) if relative.startswith("bin/") and relative.endswith(".trace") else None


def trace_owners() -> dict[str, str]:
    """Input hash -> owning module, from the `depHash` of every target trace."""
    lakefile = tomllib.loads((FORMAL / "lakefile.toml").read_text())
    exes = {exe.get("exeName", exe["name"]): exe["root"] for exe in lakefile.get("lean_exe", [])}
    owners = {}
    for trace in BUILD.rglob("*.trace"):
        if module := trace_module(trace.relative_to(BUILD).as_posix(), exes):
            owners[json.loads(trace.read_text())["depHash"]] = module
    return owners


def is_fresh(modified: datetime | None) -> bool:
    return modified is not None and datetime.now(timezone.utc) - modified < REFRESH


def upload_module(store, prefix: str, digest: str, schema: str, entries: list[str], artifacts: Path) -> tuple[int, int]:
    """Put one module's mappings after its artifacts; (objects, bytes) sent. An identical fresh object is left."""
    key = f"{prefix}/modules/{digest}.jsonl"
    body = ("\n".join([schema, *sorted(entries)]) + "\n").encode()
    if store.get(key) == body and is_fresh(store.head(key)):
        return 0, 0
    sent = [0, 0]
    for name in dict.fromkeys(json.loads(entry)[1] for entry in entries):
        art_key = f"{prefix}/{Path(name).stem}.art"
        if not is_fresh(store.head(art_key)):
            data = (artifacts / name).read_bytes()
            store.put(art_key, data)
            sent[0], sent[1] = sent[0] + 1, sent[1] + len(data)
    store.put(key, body)
    return sent[0] + 1, sent[1] + len(body)


def upload(store, mappings: Path) -> None:
    schema, *entries = mappings.read_text().splitlines()
    owners, digests, started = trace_owners(), closure_digests(), time.time()
    per_module, orphans = {}, []
    for entry in entries:
        module = owners.get(json.loads(entry)[0])
        if module in digests:
            per_module.setdefault(module, []).append(entry)
        else:
            orphans.append(entry)
    if orphans:
        print(f"WARNING: {len(orphans)} mappings match no module trace and are not uploaded: {orphans[:3]}",
              file=sys.stderr)
    cache = lake("env", "printenv", "LAKE_CACHE_DIR", capture_output=True, text=True).stdout.strip()
    with ThreadPoolExecutor(WORKERS) as pool:
        sent = list(pool.map(lambda module: upload_module(store, scope(), digests[module], schema, per_module[module],
                                                          Path(cache, "artifacts")), per_module))
    print(f"lean cache: uploaded {sum(n for n, _ in sent)} objects, {sum(b for _, b in sent)} bytes "
          f"({time.time() - started:.0f}s)")
    modified = store.head(STAMP)
    if modified is None or datetime.now(timezone.utc) - modified > GC_EVERY:
        store.put(STAMP, b"")
        gc(store)


def gc(store) -> None:
    """Delete every object under `lake/` last written more than EXPIRY ago."""
    cutoff = datetime.now(timezone.utc) - EXPIRY
    kept, stale = [], []
    for key, modified, size in store.list("lake/"):
        (stale if modified < cutoff else kept).append((key, size))
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda item: store.delete(item[0]), stale))
    print(f"lean cache gc: kept {len(kept)} objects ({sum(s for _, s in kept)} bytes), "
          f"deleted {len(stale)} objects ({sum(s for _, s in stale)} bytes)")


def build(targets: list[str], no_cache: bool) -> int:
    """`lake build` (exit status returned) with a fetch before and an upload of what it touched after."""
    if no_cache:
        shutil.rmtree(BUILD, ignore_errors=True)
        with tempfile.TemporaryDirectory() as cache:
            return lake("build", *targets, env={"LAKE_CACHE_DIR": cache}).returncode
    try_fetch()
    with tempfile.TemporaryDirectory() as tmp:
        mappings = Path(tmp, "mappings.jsonl")
        status = lake("build", "-o", str(mappings), *targets).returncode
        if mappings.exists():
            try:
                upload(make_store(), mappings)
            except (CacheError, OSError) as error:
                warn("upload", error, "this build is not shared: other machines will rebuild it.")
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch")
    commands.add_parser("gc")
    build_parser = commands.add_parser("build")
    build_parser.add_argument("targets", nargs="*")
    build_parser.add_argument("--no-cache", action="store_true", help="elaborate every module locally, no fetch or upload")
    args = parser.parse_args()
    if args.command == "build":
        return build(args.targets, args.no_cache)
    if args.command == "fetch":
        return try_fetch()
    try:
        gc(make_store())
    except CacheError as error:
        raise SystemExit(f"the Lean cache gc failed: {error}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
