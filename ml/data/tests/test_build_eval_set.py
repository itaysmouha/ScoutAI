import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ml.data import build_eval_set
from ml.data.build_eval_set import HttpFile

BODY = b"0123456789" * 10
AUTH = {"Authorization": "Bearer t"}


def serve(handle):
    """Start a local server whose HEAD/GET requests go to handle(request)."""

    class Handler(BaseHTTPRequestHandler):
        do_HEAD = do_GET = lambda self: handle(self)  # noqa: E731

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"


def send_body(request):
    start, end = 0, len(BODY) - 1
    if r := request.headers.get("Range"):
        start, end = map(int, r.removeprefix("bytes=").split("-"))
    request.send_response(206 if r else 200)
    request.send_header("Content-Length", str(end - start + 1))
    request.end_headers()
    if request.command == "GET":
        request.wfile.write(BODY[start : end + 1])


@pytest.fixture
def servers():
    """A hub that wants the token (/small served there, /big redirected) and a CDN
    that records the Authorization headers it receives."""
    seen_by_cdn = []

    def cdn(request):
        seen_by_cdn.append(request.headers.get("Authorization"))
        send_body(request)

    cdn_server, cdn_url = serve(cdn)

    def hub(request):
        if request.headers.get("Authorization") != AUTH["Authorization"]:
            request.send_error(401)
        elif request.path == "/big" or (
            request.path == "/get-redirects" and request.command == "GET"
        ):
            request.send_response(302)
            request.send_header("Location", f"{cdn_url}/signed")
            request.end_headers()
        else:
            send_body(request)

    hub_server, hub_url = serve(hub)
    yield hub_url, seen_by_cdn
    hub_server.shutdown()
    cdn_server.shutdown()


def test_a_stalled_read_is_retried_instead_of_hanging(monkeypatch):
    monkeypatch.setattr(build_eval_set, "TIMEOUT", 0.2)
    gets = []

    def stalls_once(request):
        if request.command == "GET":
            gets.append(request.path)
            if len(gets) == 1:
                time.sleep(3)  # a connection that stopped sending
        try:
            send_body(request)
        except BrokenPipeError:
            pass  # the client gave up on this one

    server, url = serve(stalls_once)
    try:
        assert HttpFile(f"{url}/f").read(10) == BODY[:10]
        assert len(gets) == 2
    finally:
        server.shutdown()


def test_a_failed_lookup_during_a_retry_is_retried_too(monkeypatch):
    monkeypatch.setattr(build_eval_set.time, "sleep", lambda s: None)
    requests = []

    def outage(request):  # HEAD ok, then the GET and the re-lookup fail, then fine
        requests.append(request.command)
        if len(requests) in (2, 3):
            request.send_error(503)
        else:
            send_body(request)

    server, url = serve(outage)
    try:
        assert HttpFile(f"{url}/f").read(10) == BODY[:10]
    finally:
        server.shutdown()


def test_headers_go_with_every_read_from_the_source_host(servers):
    hub_url, _ = servers
    assert HttpFile(f"{hub_url}/small", AUTH).read() == BODY


def test_headers_never_reach_the_host_a_read_redirects_to(servers):
    hub_url, seen_by_cdn = servers  # HEAD answered by the hub, GET redirected
    assert HttpFile(f"{hub_url}/get-redirects", AUTH).read(10) == BODY[:10]
    assert seen_by_cdn == [None]


def test_headers_never_reach_the_host_a_file_redirects_to(servers):
    hub_url, seen_by_cdn = servers
    assert HttpFile(f"{hub_url}/big", AUTH).read() == BODY
    assert seen_by_cdn and set(seen_by_cdn) == {None}
