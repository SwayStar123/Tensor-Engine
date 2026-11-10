"""The R2 store's connection choice (`tools.r2.Store.connection`): nothing connects."""
import http.client


from tools import r2

CREDENTIALS = {"R2_BUCKET": "bucket", "R2_ACCESS_KEY_ID": "id", "R2_SECRET_ACCESS_KEY": "secret"}


def store(monkeypatch, endpoint: str, proxy: str | None = None) -> r2.Store:
    for name, value in CREDENTIALS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("R2_ENDPOINT", endpoint)
    monkeypatch.delenv("https_proxy", raising=False)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    if proxy:
        monkeypatch.setenv("HTTPS_PROXY", proxy)
    return r2.Store()


def test_https_without_a_proxy_connects_to_the_endpoint_directly(monkeypatch):
    conn = store(monkeypatch, "https://account.r2.example.com").connection()
    assert isinstance(conn, http.client.HTTPSConnection)
    assert (conn.host, conn.port, conn._tunnel_host) == ("account.r2.example.com", 443, None)


def test_https_through_a_proxy_tunnels_to_the_endpoint(monkeypatch):
    conn = store(monkeypatch, "https://account.r2.example.com", "http://proxy.example.com:3128").connection()
    assert isinstance(conn, http.client.HTTPSConnection)
    assert (conn.host, conn.port, conn._tunnel_host, conn._tunnel_port) == (
        "proxy.example.com", 3128, "account.r2.example.com", 443)


def test_http_endpoint_connects_plainly(monkeypatch):
    conn = store(monkeypatch, "http://127.0.0.1:9000").connection()
    assert type(conn) is http.client.HTTPConnection
    assert (conn.host, conn.port) == ("127.0.0.1", 9000)
