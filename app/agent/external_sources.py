"""Explicit post-approval URL ingestion; public IPs pinned at connection time."""

from __future__ import annotations

import http.client
import ipaddress
import socket
import ssl
from urllib.parse import urljoin, urlsplit, urlunsplit


def validate_public_url(url: str) -> str:
    if len(url) > 2048 or "\\" in url or any(ord(c) < 33 or ord(c) == 127 for c in url):
        raise ValueError("invalid_public_url")
    parsed = urlsplit(url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in {None, 80 if parsed.scheme == "http" else 443}
    ):
        raise ValueError("invalid_public_url")
    host = parsed.hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        raise ValueError("invalid_public_url")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None and not address.is_global:
        raise ValueError("invalid_public_url")
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path or "/", parsed.query, ""))


def _resolve(host, port):
    return list({row[4][0] for row in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)})


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, address, timeout):
        super().__init__(host, timeout=timeout, context=ssl.create_default_context())
        self.address = address

    def connect(self):
        sock = socket.create_connection((self.address, self.port), timeout=self.timeout)
        try:
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
        except BaseException:
            sock.close()
            raise


def _connect(scheme, host, address, timeout):
    if scheme == "https":
        return _PinnedHTTPSConnection(host, address, timeout)
    return http.client.HTTPConnection(address, timeout=timeout)


class PublicTextFetcher:
    """No cookies/proxy/credentials; each redirect undergoes the same public-IP check."""

    def __init__(self, *, max_bytes=2 * 1024 * 1024, timeout=15, max_redirects=3, resolver=None, connector=None):
        self.max_bytes, self.timeout, self.max_redirects = max_bytes, timeout, max_redirects
        self.resolver, self.connector = resolver or _resolve, connector or _connect

    def fetch(self, url: str) -> bytes:
        for _ in range(self.max_redirects + 1):
            url = validate_public_url(url)
            parsed = urlsplit(url)
            host = parsed.hostname.encode("idna").decode("ascii")
            addresses = self.resolver(host, 443 if parsed.scheme == "https" else 80)
            if not addresses or any(not ipaddress.ip_address(a).is_global for a in addresses):
                raise ValueError("url_must_resolve_to_public_addresses")
            connection = self.connector(parsed.scheme, host, addresses[0], self.timeout)
            try:
                connection.request(
                    "GET",
                    urlunsplit(("", "", parsed.path, parsed.query, "")),
                    headers={
                        "Host": parsed.netloc,
                        "Accept": "text/html,text/plain",
                        "Accept-Encoding": "identity",
                        "User-Agent": "MedTutor-SourceImporter/1.0",
                    },
                )
                response = connection.getresponse()
                if response.status in {301, 302, 303, 307, 308}:
                    location = response.getheader("Location")
                    if not location:
                        raise ValueError("redirect_without_location")
                    url = urljoin(url, location)
                    continue
                if response.status != 200:
                    raise ValueError("source_fetch_failed")
                content_type = response.getheader("Content-Type", "").split(";")[0].strip().lower()
                if content_type not in {"text/html", "text/plain", "application/xhtml+xml"}:
                    raise ValueError("unsupported_source_content_type")
                if response.getheader("Content-Encoding", "identity").lower() != "identity":
                    raise ValueError("unsupported_source_encoding")
                length = response.getheader("Content-Length")
                if length is not None and int(length) > self.max_bytes:
                    raise ValueError("source_too_large")
                body = response.read(self.max_bytes + 1)
                if len(body) > self.max_bytes:
                    raise ValueError("source_too_large")
                return body
            finally:
                connection.close()
        raise ValueError("too_many_source_redirects")


class ExternalSourceAdapter:
    def __init__(self, rag_service, fetcher=None):
        self.rag_service = rag_service
        self.fetcher = fetcher or PublicTextFetcher()

    def ingest(self, url):
        return self.rag_service.ingest_url(url, self.fetcher.fetch(url))
