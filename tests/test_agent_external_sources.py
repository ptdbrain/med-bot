import pytest

from app.agent.external_sources import ExternalSourceAdapter, PublicTextFetcher, validate_public_url


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://127.0.0.1/a",
        "https://user:pass@example.org/",
        "http://[::1]/",
        "https://example.org/\nsecret",
        "http://localhost/",
        "http://example.org:8080/",
    ],
)
def test_invalid_urls_rejected_before_connection(url):
    with pytest.raises(ValueError):
        validate_public_url(url)


def test_private_dns_is_rejected_before_connection():
    fetcher = PublicTextFetcher(resolver=lambda host, port: ["10.0.0.1"])
    with pytest.raises(ValueError, match="public"):
        fetcher.fetch("https://example.org/")


def test_redirect_rechecks_address_and_size_is_bounded():
    class Response:
        status = 302

        def getheader(self, name, default=None):
            return "http://127.0.0.1/private" if name == "Location" else default

        def read(self, size):
            return b""

    class Connection:
        def request(self, *args, **kwargs):
            pass

        def getresponse(self):
            return Response()

        def close(self):
            pass

    fetcher = PublicTextFetcher(resolver=lambda host, port: ["93.184.216.34"], connector=lambda *args: Connection())
    with pytest.raises(ValueError):
        fetcher.fetch("https://example.org/")
    Response.status = 200
    Response.getheader = lambda self, name, default=None: "text/html" if name == "Content-Type" else default
    Response.read = lambda self, size: b"x" * size
    with pytest.raises(ValueError, match="large"):
        fetcher.fetch("https://example.org/")


def test_adapter_passes_bounded_content_to_existing_ingestion():
    class Fetcher:
        def fetch(self, url):
            return b"<p>educational document</p>"

    class Rag:
        def ingest_url(self, url, content):
            assert url == "https://example.org/" and b"educational" in content
            return {"indexed": True}

    assert ExternalSourceAdapter(Rag(), Fetcher()).ingest("https://example.org/") == {"indexed": True}
