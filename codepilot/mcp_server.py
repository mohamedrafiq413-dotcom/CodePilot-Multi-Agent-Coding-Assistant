"""MCP tools. Generated tests execute only inside a constrained Docker container."""
import faulthandler
import logging
import sys
import http.client
import ipaddress
import os
import socket
import sqlite3
import ssl
import tempfile
import select
import threading
from contextlib import contextmanager
from pathlib import Path
from socketserver import BaseRequestHandler, ThreadingTCPServer
from urllib.parse import urljoin, urlsplit
import anyio
from mcp.server.fastmcp import FastMCP
from codepilot.rag import DocIndex
from codepilot.sandbox import run_pytest_in_docker

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
mcp = FastMCP("codepilot-tools")
logger = logging.getLogger(__name__)
_index: DocIndex | None = None
_index_lock = threading.Lock()
MAX_BROWSER_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_BROWSER_PAGE_BYTES = 16 * 1024 * 1024
MAX_BROWSER_REQUESTS = 128
MAX_WORKSPACE_FILE_BYTES = 2 * 1024 * 1024
MAX_WORKSPACE_BYTES = 16 * 1024 * 1024
MAX_WORKSPACE_FILES = 256
MAX_WORKSPACE_PATH_DEPTH = 16


def _workspace_root() -> Path:
    configured = os.environ.get("CODEPILOT_WORKSPACE")
    if not configured:
        raise RuntimeError("CODEPILOT_WORKSPACE must be set to an isolated task directory")
    workspace = Path(configured).expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace


def _get_index():
    global _index
    if _index is None:
        with _index_lock:
            if _index is None:
                index = DocIndex(DOCS, persist_dir=ROOT / ".data" / "vectors")
                index.ingest()
                _index = index
    return _index


def _safe(path: str) -> Path:
    workspace = _workspace_root()
    relative = Path(path)
    if (
        not path
        or relative.is_absolute()
        or relative.drive
        or ".." in relative.parts
        or len(relative.parts) > MAX_WORKSPACE_PATH_DEPTH
        or len(path) > 512
    ):
        raise ValueError("path must be a bounded relative workspace path")
    candidate = (workspace / path).resolve()
    if candidate != workspace and workspace not in candidate.parents:
        raise ValueError("path escapes workspace")
    return candidate


@mcp.tool()
def write_file(path: str, content: str) -> str:
    """Write a text file inside the project workspace."""
    target = _safe(path)
    if target.suffix not in {".py", ".md", ".txt", ".json", ".yaml", ".yml"}:
        raise ValueError("file extension is not permitted")
    content_bytes = content.encode("utf-8")
    if len(content_bytes) > MAX_WORKSPACE_FILE_BYTES:
        raise ValueError(f"file exceeds the {MAX_WORKSPACE_FILE_BYTES}-byte limit")
    workspace = _workspace_root()
    existing_files = [
        item for item in workspace.rglob("*")
        if item.is_file() and not item.is_symlink()
    ]
    existing_bytes = sum(item.stat().st_size for item in existing_files)
    target_exists = target.exists() and target.is_file() and not target.is_symlink()
    current_size = target.stat().st_size if target_exists else 0
    if not target_exists and len(existing_files) >= MAX_WORKSPACE_FILES:
        raise ValueError(f"workspace exceeds the {MAX_WORKSPACE_FILES}-file limit")
    if existing_bytes - current_size + len(content_bytes) > MAX_WORKSPACE_BYTES:
        raise ValueError(f"workspace exceeds the {MAX_WORKSPACE_BYTES}-byte limit")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content_bytes)
    return f"wrote {path} ({len(content)} chars)"


@mcp.tool()
def read_file(path: str) -> str:
    """Read a workspace file."""
    return _safe(path).read_text(encoding="utf-8")


@mcp.tool()
def list_files() -> list[str]:
    """List workspace files."""
    workspace = _workspace_root()
    return sorted(str(p.relative_to(workspace)) for p in workspace.rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts)


@mcp.tool()
def run_tests() -> str:
    """Run pytest in a Docker sandbox (Docker must be installed and running)."""
    workspace = _workspace_root()
    if not list(workspace.rglob("test_*.py")):
        return "exit_code=2\nNo pytest test files found."
    exit_code, output = run_pytest_in_docker(workspace, timeout=180)
    return f"exit_code={exit_code}\n{output}"


@mcp.tool()
async def search_docs(query: str) -> str:
    """Semantic vector search over the indexed engineering documents."""
    def retrieve():
        logger.warning("RAG: initializing index")
        index = _get_index()
        logger.warning("RAG: searching index")
        hits = index.search(query, k=4)
        logger.warning("RAG: search completed")
        return hits

    hits = await anyio.to_thread.run_sync(retrieve, abandon_on_cancel=True)
    return "\n---\n".join(f"[{h['source']} | cosine_similarity={h['score']:.3f}]\n{h['text']}" for h in hits) or "No relevant documents found."

@mcp.tool()
def database_read_query(query: str, database_path: str = "") -> str:
    """Execute a read-only SELECT query against an explicitly configured SQLite database."""
    if not query.lstrip().lower().startswith(("select", "with", "pragma table_info")):
        raise ValueError("Only SELECT, WITH, and PRAGMA table_info queries are permitted")
    configured = os.environ.get("CODEPILOT_SQLITE_PATH")
    if not configured:
        raise ValueError("Set CODEPILOT_SQLITE_PATH to a database file. No database is configured by default.")
    db = Path(configured).resolve()
    if database_path and Path(database_path).resolve() != db:
        raise ValueError("Requested database does not match the configured database")
    uri = f"file:{db.as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        cursor = connection.execute(query)
        rows = cursor.fetchmany(100)
        return "\n".join(str(row) for row in rows) or "Query returned no rows."


@mcp.tool()
def browser_open_page(url: str) -> str:
    """Open an approved HTTPS page in headless Chromium. Domain allowlist is required."""
    allowed = {d.strip().lower() for d in os.environ.get("CODEPILOT_BROWSER_ALLOWED_DOMAINS", "").split(",") if d.strip()}
    _validate_browser_destination(url, allowed)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError("Install Playwright and run 'playwright install chromium' to enable browser tools") from exc
    with _controlled_browser_proxy(allowed) as proxy_server:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                headless=True,
                args=[
                    "--disable-background-networking",
                    "--disable-component-update",
                    "--disable-sync",
                    "--disable-quic",
                    "--host-resolver-rules=MAP * ~NOTFOUND",
                ],
            )
            try:
                context = browser.new_context(
                    proxy={"server": proxy_server, "bypass": "<-loopback>"},
                    service_workers="block",
                    java_script_enabled=False,
                )
                try:
                    page = context.new_page()
                    budget = _BrowserBudget()

                    def guard_request(route):
                        _guard_browser_request(route, allowed, budget)

                    page.route("**/*", guard_request)
                    page.route_web_socket("**/*", _block_browser_websocket)
                    page.goto(url, wait_until="domcontentloaded", timeout=20000)
                    title = page.title()
                    text = page.locator("body").inner_text(timeout=5000)[:8000]
                finally:
                    context.close()
            finally:
                browser.close()
    return f"TITLE: {title}\nURL: {url}\nCONTENT:\n{text}"


def _is_public_browser_ip(address: str) -> bool:
    try:
        destination = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError as exc:
        raise ValueError("Browser hostname resolved to an invalid IP address") from exc
    if isinstance(destination, ipaddress.IPv6Address) and destination.ipv4_mapped:
        destination = destination.ipv4_mapped
    return bool(
        destination.is_global
        and not destination.is_private
        and not destination.is_loopback
        and not destination.is_link_local
        and not destination.is_reserved
        and not destination.is_multicast
        and not destination.is_unspecified
    )


def _validate_browser_destination(
    url: str,
    allowed_domains: set[str],
) -> tuple[str, str, tuple[str, ...]]:
    parsed = urlsplit(url)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Browser URL has an invalid port") from exc
    if parsed.scheme.lower() != "https" or parsed.username or parsed.password or port not in (None, 443):
        raise ValueError("Browser access requires an HTTPS URL without credentials on port 443")

    raw_host = parsed.hostname
    if not raw_host:
        raise ValueError("Browser URL must include a hostname")
    try:
        host = raw_host.rstrip(".").encode("idna").decode("ascii").lower()
    except UnicodeError as exc:
        raise ValueError("Browser URL has an invalid hostname") from exc

    normalized_allowlist = set()
    for domain in allowed_domains:
        try:
            normalized_allowlist.add(domain.rstrip(".").encode("idna").decode("ascii").lower())
        except UnicodeError:
            continue
    if not any(host == domain or host.endswith("." + domain) for domain in normalized_allowlist):
        raise ValueError("Browser hostname is not in CODEPILOT_BROWSER_ALLOWED_DOMAINS")

    try:
        literal = ipaddress.ip_address(host)
        addresses = (str(literal),)
    except ValueError:
        try:
            answers = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise ValueError("Browser hostname could not be resolved safely") from exc
        addresses = tuple(dict.fromkeys(answer[4][0].split("%", 1)[0] for answer in answers))
    if not addresses or any(not _is_public_browser_ip(address) for address in addresses):
        raise ValueError("Browser hostname resolves to a non-public destination")
    request_target = parsed.path or "/"
    if parsed.query:
        request_target += "?" + parsed.query
    return host, request_target, addresses


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host: str, address: str):
        super().__init__(host, port=443, timeout=15, context=ssl.create_default_context())
        self._validated_address = address

    def connect(self) -> None:
        raw_socket = socket.create_connection(
            (self._validated_address, self.port),
            timeout=self.timeout,
        )
        try:
            self.sock = self._context.wrap_socket(
                raw_socket,
                server_hostname=self.host,
            )
        except BaseException:
            raw_socket.close()
            raise


class _BrowserBudget:
    def __init__(self):
        self.requests = 0
        self.bytes_received = 0

    def begin_request(self) -> None:
        self.requests += 1
        if self.requests > MAX_BROWSER_REQUESTS:
            raise ValueError("Browser page exceeded the outbound request limit")

    def account_response(self, byte_count: int) -> None:
        self.bytes_received += byte_count
        if self.bytes_received > MAX_BROWSER_PAGE_BYTES:
            raise ValueError("Browser page exceeded the 16 MiB response limit")


def _fetch_browser_request(
    url: str,
    method: str,
    headers: dict[str, str],
    allowed_domains: set[str],
    budget: _BrowserBudget,
):
    if method not in {"GET", "HEAD"}:
        raise ValueError("Only read-only browser requests are permitted")
    budget.begin_request()

    host, request_target, addresses = _validate_browser_destination(url, allowed_domains)
    safe_request_headers = {
        key: value
        for key, value in headers.items()
        if key.lower() in {
            "accept", "accept-language", "cookie", "if-modified-since",
            "if-none-match", "range", "referer", "user-agent",
        }
    }
    safe_request_headers["Host"] = host
    safe_request_headers["Accept-Encoding"] = "identity"

    last_error = None
    for address in addresses:
        connection = _PinnedHTTPSConnection(host, address)
        try:
            connection.request(method, request_target, headers=safe_request_headers)
            response = connection.getresponse()
            location = response.getheader("Location")
            if response.status in {301, 302, 303, 307, 308} and location:
                _validate_browser_destination(urljoin(url, location), allowed_domains)
            body = response.read(MAX_BROWSER_RESPONSE_BYTES + 1)
            if len(body) > MAX_BROWSER_RESPONSE_BYTES:
                raise ValueError("Browser response exceeds the 4 MiB limit")
            budget.account_response(len(body))
            response_headers = {}
            for key, value in response.getheaders():
                normalized = key.lower()
                if normalized in {
                    "cache-control", "content-encoding", "content-language",
                    "content-security-policy", "content-type", "etag", "expires",
                    "last-modified", "location", "x-content-type-options",
                }:
                    response_headers[normalized] = value
            return response.status, response_headers, body
        except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
            last_error = exc
        finally:
            connection.close()

    raise RuntimeError(f"Could not connect to a validated browser destination: {last_error}")


def _guard_browser_request(
    route,
    allowed_domains: set[str],
    budget: _BrowserBudget | None = None,
) -> None:
    try:
        status, headers, body = _fetch_browser_request(
            route.request.url,
            route.request.method,
            dict(route.request.headers),
            allowed_domains,
            budget or _BrowserBudget(),
        )
    except (ValueError, RuntimeError, OSError, http.client.HTTPException, ssl.SSLError):
        route.abort("blockedbyclient")
    else:
        route.fulfill(status=status, headers=headers, body=body)


def _block_browser_websocket(websocket) -> None:
    websocket.close(code=1008, reason="WebSocket access is disabled")


class _ControlledProxyServer(ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, allowed_domains: set[str]):
        self.allowed_domains = allowed_domains
        super().__init__(server_address, _ControlledProxyHandler)


class _ControlledProxyHandler(BaseRequestHandler):
    def handle(self) -> None:
        line = self.rfile.readline(8192)
        try:
            request_parts = line.decode("ascii").strip().split(" ", 2)
        except UnicodeDecodeError:
            self._reject(400, "Bad Request")
            return
        if len(request_parts) != 3:
            self._reject(400, "Bad Request")
            return
        method, authority = request_parts[:2]
        if method.upper() != "CONNECT":
            self._reject(405, "CONNECT required")
            return

        try:
            host, port_text = _parse_connect_authority(authority)
            if port_text != 443:
                raise ValueError("Only HTTPS port 443 is permitted")
            destination = f"https://[{host}]:443/" if ":" in host else f"https://{host}/"
            addresses = _validate_browser_destination(
                destination,
                self.server.allowed_domains,
            )[2]
        except (ValueError, UnicodeError):
            self._reject(403, "Destination denied")
            return

        upstream = None
        for address in addresses:
            try:
                upstream = socket.create_connection((address, 443), timeout=15)
                break
            except OSError:
                continue
        if upstream is None:
            self._reject(502, "Validated destination unavailable")
            return

        try:
            self.request.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            self._relay(self.request, upstream)
        except OSError:
            pass
        finally:
            upstream.close()

    def _reject(self, status: int, reason: str) -> None:
        try:
            self.request.sendall(
                f"HTTP/1.1 {status} {reason}\r\nConnection: close\r\nContent-Length: 0\r\n\r\n".encode("ascii")
            )
        except OSError:
            pass

    @staticmethod
    def _relay(client, upstream) -> None:
        peers = (client, upstream)
        while True:
            readable, _, _ = select.select(peers, (), (), 60)
            if not readable:
                return
            for source in readable:
                data = source.recv(65536)
                if not data:
                    return
                target = upstream if source is client else client
                target.sendall(data)


def _parse_connect_authority(authority: str) -> tuple[str, int]:
    if authority.startswith("["):
        closing = authority.find("]")
        if closing < 0 or authority[closing + 1:closing + 2] != ":":
            raise ValueError("Invalid IPv6 CONNECT authority")
        host = authority[1:closing]
        port_text = authority[closing + 2:]
    else:
        host, separator, port_text = authority.rpartition(":")
        if not separator or ":" in host:
            raise ValueError("CONNECT authority must include a port")
    if not host or not port_text.isdigit():
        raise ValueError("Invalid CONNECT authority")
    return host, int(port_text)


@contextmanager
def _controlled_browser_proxy(allowed_domains: set[str]):
    server = _ControlledProxyServer(("127.0.0.1", 0), allowed_domains)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@mcp.tool()
def github_list_files(owner: str, repo: str, path: str = "") -> str:
    """List files in a GitHub repository using GITHUB_TOKEN from the environment."""
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        raise ValueError("Set GITHUB_TOKEN in your local .env file to enable GitHub tools.")
    from github import Github
    repository = Github(token).get_repo(f"{owner}/{repo}")
    entries = repository.get_contents(path)
    return "\n".join(f"{item.type}: {item.path}" for item in entries)


@mcp.tool()
def github_create_issue(owner: str, repo: str, title: str, body: str) -> str:
    """Create a GitHub issue. This is a write action and requires explicit user intent."""
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        raise ValueError("Set GITHUB_TOKEN in your local .env file to enable GitHub tools.")
    from github import Github
    issue = Github(token).get_repo(f"{owner}/{repo}").create_issue(title=title, body=body)
    return f"Created issue #{issue.number}: {issue.html_url}"


def main():
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)
    if os.environ.get("CODEPILOT_DEBUG_RAG") == "1":
        faulthandler.dump_traceback_later(15, repeat=False, file=sys.stderr)
    # On Windows, first loading the embedding stack in a worker can deadlock.
    if os.environ.get("CODEPILOT_PRELOAD_RAG") == "1":
        _get_index()
    if not os.environ.get("CODEPILOT_WORKSPACE"):
        with tempfile.TemporaryDirectory(prefix="task-", dir=ROOT / "workspace") as task_workspace:
            os.environ["CODEPILOT_WORKSPACE"] = task_workspace
            mcp.run()
    else:
        mcp.run()


if __name__ == "__main__":
    main()
