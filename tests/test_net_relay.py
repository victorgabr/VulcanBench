"""Tests for the sandbox network relay and the omp endpoint staging helpers."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

from harness.agent.net_relay import NetRelay, bridge_wrap, endpoint_origin
from harness.agent.omp_agent import _profile_base_url, _rewrite_base_url


class _Origin(threading.Thread):
    """One-shot line server: replies with a canned response then echoes."""

    def __init__(self, response: bytes) -> None:
        super().__init__(daemon=True)
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)
        self.port = self.sock.getsockname()[1]
        self.response = response
        self.seen: list[bytes] = []

    def run(self) -> None:
        conn, _ = self.sock.accept()
        conn.sendall(self.response)
        # read the full request (until the header block ends) before closing:
        # closing after the first chunk races the proxy's split sends and the
        # relay then sees EPIPE mid-request
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = conn.recv(65536)
            if not chunk:
                break
            buf += chunk
        self.seen.append(buf)
        conn.close()
        self.sock.close()


def _start_origin(response: bytes) -> _Origin:
    origin = _Origin(response)
    origin.start()
    return origin


def _unix(path: Path) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(str(path))
    return sock


def _relay(tmp_path: Path, allow: set[str]) -> tuple[NetRelay, Path]:
    origin = _start_origin(b"pong")
    relay = NetRelay(tmp_path / "relay", ("127.0.0.1", origin.port), allow, tmp_path / "log.jsonl")
    relay.start()
    return relay, tmp_path / "relay"


def test_bridge_pipes_to_model_endpoint(tmp_path: Path) -> None:
    relay, sock_dir = _relay(tmp_path, set())
    try:
        client = _unix(sock_dir / "bridge.sock")
        client.sendall(b"GET /v1/models")
        assert client.recv(4096) == b"pong"
    finally:
        relay.close()


def test_proxy_connect_allowed_host_tunnels(tmp_path: Path) -> None:
    origin = _start_origin(b"inner")
    relay = NetRelay(tmp_path / "relay", ("127.0.0.1", 1), {"127.0.0.1"})
    relay.start()
    try:
        client = _unix(tmp_path / "relay" / "proxy.sock")
        client.sendall(f"CONNECT 127.0.0.1:{origin.port} HTTP/1.1\r\n\r\n".encode())
        head = client.recv(4096)
        assert b"200 Connection established" in head
        assert client.recv(4096) == b"inner"
    finally:
        relay.close()


def test_proxy_connect_denied_host_gets_403(tmp_path: Path) -> None:
    relay = NetRelay(tmp_path / "relay", ("127.0.0.1", 1), set(), tmp_path / "log.jsonl")
    relay.start()
    try:
        client = _unix(tmp_path / "relay" / "proxy.sock")
        client.sendall(b"CONNECT api.github.com:443 HTTP/1.1\r\n\r\n")
        assert b"403 Forbidden" in client.recv(4096)
    finally:
        relay.close()
    entry = json.loads((tmp_path / "log.jsonl").read_text().strip())
    assert entry == {
        **entry,
        "kind": "connect",
        "host": "api.github.com",
        "port": 443,
        "allowed": False,
    }


def test_proxy_absolute_form_rewritten_to_origin_form(tmp_path: Path) -> None:
    origin = _start_origin(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
    relay = NetRelay(tmp_path / "relay", ("127.0.0.1", 1), {"127.0.0.1"})
    relay.start()
    try:
        client = _unix(tmp_path / "relay" / "proxy.sock")
        client.sendall(
            f"GET http://127.0.0.1:{origin.port}/pkg HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode()
        )
        assert b"200 OK" in client.recv(4096)
    finally:
        relay.close()
    origin.join(5)
    assert origin.seen[0].startswith(b"GET /pkg HTTP/1.1")


MODELS_YML = """\
providers:
  cafezin:
    baseUrl: http://172.28.34.12:8080/v1
    api: openai-completions
    apiKey: key-a
  other:
    baseUrl: https://host.example/api/v1
    api: openai-completions
"""


def test_profile_base_url_and_origin(tmp_path: Path) -> None:
    yml = tmp_path / "models.yml"
    yml.write_text(MODELS_YML)
    assert _profile_base_url(yml, "cafezin") == "http://172.28.34.12:8080/v1"
    assert _profile_base_url(yml, "missing") is None
    assert endpoint_origin("http://172.28.34.12:8080/v1") == ("172.28.34.12", 8080)
    assert endpoint_origin("https://host.example/api") == ("host.example", 443)
    with pytest.raises(ValueError):
        endpoint_origin("not-a-url")


def test_rewrite_only_touches_provider_block(tmp_path: Path) -> None:
    yml = tmp_path / "models.yml"
    yml.write_text(MODELS_YML)
    _rewrite_base_url(yml, "cafezin", "http://127.0.0.1:3129/v1")
    text = yml.read_text()
    assert "baseUrl: http://127.0.0.1:3129/v1" in text
    assert "https://host.example/api/v1" in text  # other block untouched
    assert _profile_base_url(yml, "cafezin") == "http://127.0.0.1:3129/v1"


def test_bridge_wrap_watchers_release_pipes_and_exit(tmp_path: Path) -> None:
    """Regression: the socat watcher subshells must not keep the agent's
    stdout/stderr pipes open (a held write end deadlocked the adapter's
    readers after the agent had already settled), the bridges must actually
    be listening while the agent runs (an unreadable liveness path under
    bubblewrap's dropped capabilities killed socat instantly and every
    request failed with a connection error), and the watchers must end when
    the exec'd agent dies, zombie or not. Run under bwrap because the
    sandbox's reduced ptrace rights are exactly what broke the exe poll."""
    if shutil.which("socat") is None or shutil.which("bwrap") is None:
        pytest.skip("socat/bwrap unavailable")
    probe = subprocess.run(
        [
            "bwrap",
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--unshare-net",
            "/bin/true",
        ],
        capture_output=True,
        check=False,
    )
    if probe.returncode:
        pytest.skip("bwrap with a fresh netns unavailable")
    relay = tmp_path / "relay"
    relay.mkdir()
    listeners = []
    for name in ("proxy.sock", "bridge.sock"):
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(relay / name))
        srv.listen(1)
        listeners.append(srv)

    def socats() -> list[str]:
        found = []
        targets = {str(relay / name) for name in ("proxy.sock", "bridge.sock")}
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "ignore")
            except OSError:
                continue
            if "socat" in cmd.split("\0")[0] and any(t in cmd for t in targets):
                found.append(cmd)
        return found

    proc = subprocess.Popen(
        [
            "bwrap",
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--unshare-net",
            "/bin/sh",
            "-c",
            bridge_wrap(relay),
            "vb-agent",
            "/bin/sleep",
            "3",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        time.sleep(1.5)
        if len(socats()) < 2:
            proc.kill()
            proc.communicate()
            pytest.fail("watched socat never listened while the agent ran")
        proc.communicate(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        pytest.fail("watcher subshells kept the agent's stdout/stderr pipes open")
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if not socats():
            return
        time.sleep(0.5)
    pytest.fail("watched socat outlived the agent process")
