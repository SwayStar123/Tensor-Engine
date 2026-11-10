"""A private S3 bucket (Cloudflare R2) over its REST API, shared by the Lean cache and the test-result cache.

Needs R2_ENDPOINT, R2_BUCKET, R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY; errors never carry them."""
from __future__ import annotations

import base64
import hashlib
import hmac
import http.client
import os
import ssl
import threading
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote, unquote, urlencode, urlparse

CREDENTIALS = ("R2_ENDPOINT", "R2_BUCKET", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")


class CacheError(Exception):
    """The remote store (or a tool using it) failed; never carries credentials."""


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
        elif address := os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
            proxy = urlparse(address)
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
        """(status, headers, data) of a request whose status is in ``ok`` (or 404 for a read); anything else raises."""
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
        if response.status not in ok and not (response.status == 404 and method in ("GET", "HEAD")):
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
