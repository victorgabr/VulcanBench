"""Host-side network relay for CLI-harness sandbox isolation.

The agent runs inside ``bwrap --unshare-net``: its network namespace has
only loopback. Two ``socat`` bridges inside the sandbox forward loopback
TCP ports to AF_UNIX sockets created here on the host:

- ``bridge.sock``: a raw TCP pipe to the operator's declared model
  endpoint. The staged agent config's baseUrl is rewritten to the loopback
  port fronting it, so model calls never depend on the agent runtime
  honouring proxy variables.
- ``proxy.sock``: a minimal HTTP forward proxy (CONNECT tunnels plus
  absolute-form requests). It tunnels only to allowlisted hosts. Package
  managers reach it through ``HTTP_PROXY``/``HTTPS_PROXY``; runtimes that
  ignore proxy variables (a web-fetch tool, say) attempt a direct connect,
  find no route, and fail closed.

There is deliberately no DNS in the sandbox: proxied clients hand the
hostname to the relay in the CONNECT/absolute-form line, and everything is
resolved host-side. Deny decisions are appended to ``log_path`` (JSON
lines) so a run can show what the agent tried to reach.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from contextlib import suppress
from pathlib import Path
from urllib.parse import urlsplit

_LINE = b"\r\n"

# Loopback ports the sandboxed agent sees; the socat bridges below connect
# them to the relay's AF_UNIX listeners on the host side.
PROXY_PORT = 3128
BRIDGE_PORT = 3129


def endpoint_origin(url: str) -> tuple[str, int]:
    """(host, port) of an operator-declared endpoint URL."""
    parts = urlsplit(url)
    if not parts.hostname:
        raise ValueError(f"endpoint URL {url!r} has no host")
    return parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)


def bridge_wrap(socket_dir: Path) -> str:
    """sh prelude for the confined agent: loopback up, two socat bridges, each
    watched so it dies when the agent process (the exec'd "$@") exits.

    Two hazards the wrapper must not reintroduce. First, the watcher
    subshells must not inherit the agent's stdout/stderr pipes: they outlive
    the exec'd agent by a poll interval, and a held pipe write end keeps the
    adapter's reader threads blocked forever (observed as a run that "goes
    idle on the GPU" with the agent long settled). Second, ``kill -0 $PPID``
    succeeds against ZOMBIE pids, and the exec'd agent can linger as a
    zombie while its sandbox parent dies unreaped, so liveness is read from
    ``/proc/$PPID/stat``: the loop ends when the entry disappears or its
    state turns ``Z``. The ``exe`` symlink cannot be used here: bubblewrap
    drops capabilities, and reading an ancestor's ``/proc/PID/exe`` needs
    ptrace rights the sandbox does not have, so the poll would fail at once
    and kill the bridges the agent needs.
    """
    watch = (
        'while :; do st=$(cut -d")" -f2- /proc/$PPID/stat 2>/dev/null) '
        '|| break; st=${st##*")"}; st=${st# }; st=${st%% *}; '
        '[ "$st" = Z ] && break; sleep 1; done'
    )
    bridges = []
    for port, sock in (
        (PROXY_PORT, socket_dir / "proxy.sock"),
        (BRIDGE_PORT, socket_dir / "bridge.sock"),
    ):
        bridges.append(
            f"( socat TCP-LISTEN:{port},fork,reuseaddr UNIX-CONNECT:{sock} "
            f"</dev/null >/dev/null 2>&1 & sp=$!; {watch}; "
            "kill $sp 2>/dev/null ) </dev/null >/dev/null 2>&1 &"
        )
    return "ip link set lo up 2>/dev/null; " + " ".join(bridges) + ' exec "$@"'


def _read_headers(sock: socket.socket) -> tuple[list[bytes], bytes]:
    """Read request lines up to the blank line; return them plus leftovers."""
    buf = b""
    while _LINE + _LINE not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            return [], buf
        buf += chunk
    head, rest = buf.split(_LINE + _LINE, 1)
    return head.split(_LINE), rest


def _pump(a: socket.socket, b: socket.socket) -> None:
    """Copy one direction until EOF/error."""
    try:
        while True:
            data = a.recv(65536)
            if not data:
                break
            b.sendall(data)
    except OSError:
        pass
    finally:
        with suppress(OSError):
            b.shutdown(socket.SHUT_WR)


def _tunnel(client: socket.socket, upstream: socket.socket) -> None:
    t1 = threading.Thread(target=_pump, args=(client, upstream), daemon=True)
    t2 = threading.Thread(target=_pump, args=(upstream, client), daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    for s in (client, upstream):
        with suppress(OSError):
            s.close()


class NetRelay:
    """Two AF_UNIX listeners: raw model bridge + allow-listed HTTP proxy.

    ``model_origin`` is the real ``(host, port)`` of the operator's model
    endpoint; the bridge connects every accepted client straight to it.
    ``allow_hosts`` is the proxy allow-list (case-insensitive hostnames,
    exact match). ``log_path`` (optional) records every proxy decision.
    """

    def __init__(
        self,
        socket_dir: Path,
        model_origin: tuple[str, int],
        allow_hosts: set[str],
        log_path: Path | None = None,
    ) -> None:
        self.socket_dir = socket_dir
        self.model_origin = model_origin
        self.allow_hosts = {h.lower() for h in allow_hosts}
        self.log_path = log_path
        self._listeners: list[socket.socket] = []
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()
        self._log_lock = threading.Lock()

    def start(self) -> None:
        self.socket_dir.mkdir(parents=True, exist_ok=True)
        for name, handler in (
            ("bridge.sock", self._handle_bridge),
            ("proxy.sock", self._handle_proxy),
        ):
            path = self.socket_dir / name
            if path.exists():
                path.unlink()
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            listener.bind(str(path))
            listener.listen(16)
            self._listeners.append(listener)
            thread = threading.Thread(target=self._serve, args=(listener, handler), daemon=True)
            thread.start()
            self._threads.append(thread)
        # The sandbox's socat bridges connect these paths; block until both
        # exist so the agent never sees a missing socket.
        deadline = time.monotonic() + 5.0
        while not all((self.socket_dir / n).exists() for n in ("bridge.sock", "proxy.sock")):
            if time.monotonic() > deadline or self._stop.is_set():
                self.close()
                raise TimeoutError(f"relay sockets never appeared in {self.socket_dir}")
            time.sleep(0.02)

    def close(self) -> None:
        self._stop.set()
        for listener in self._listeners:
            with suppress(OSError):
                listener.close()
        for name in ("bridge.sock", "proxy.sock"):
            with suppress(OSError):
                (self.socket_dir / name).unlink()

    def _log(self, kind: str, host: str, port: int, allowed: bool) -> None:
        if not self.log_path:
            return
        line = json.dumps(
            {"ts": time.time(), "kind": kind, "host": host, "port": port, "allowed": allowed}
        )
        with self._log_lock, self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _serve(self, listener: socket.socket, handler) -> None:
        while not self._stop.is_set():
            try:
                client, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=handler, args=(client,), daemon=True).start()

    def _handle_bridge(self, client: socket.socket) -> None:
        host, port = self.model_origin
        try:
            upstream = socket.create_connection((host, port), timeout=10)
        except OSError:
            client.close()
            return
        _tunnel(client, upstream)

    def _deny(self, client: socket.socket, why: str) -> None:
        with suppress(OSError):
            client.sendall(
                b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            )
        client.close()
        del why

    def _allowed(self, host: str) -> bool:
        return host.lower() in self.allow_hosts

    def _handle_proxy(self, client: socket.socket) -> None:
        lines, rest = _read_headers(client)
        if not lines:
            client.close()
            return
        try:
            method, target, _version = lines[0].decode("latin-1").split(" ", 2)
        except ValueError:
            client.close()
            return
        if method.upper() == "CONNECT":
            self._handle_connect(client, target, rest)
        else:
            self._handle_request(client, method, target, lines[1:], rest)

    def _handle_connect(self, client: socket.socket, target: str, rest: bytes) -> None:
        host, _, port_s = target.rpartition(":")
        port = int(port_s or 443)
        self._log("connect", host, port, self._allowed(host))
        if not self._allowed(host):
            self._deny(client, "not allowlisted")
            return
        try:
            upstream = socket.create_connection((host, port), timeout=10)
        except OSError:
            self._deny(client, "upstream failed")
            return
        try:
            client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
        except OSError:
            upstream.close()
            client.close()
            return
        if rest:
            upstream.sendall(rest)
        _tunnel(client, upstream)

    def _handle_request(
        self, client: socket.socket, method: str, target: str, headers: list[bytes], rest: bytes
    ) -> None:
        # Absolute-form request (plain HTTP): forward to origin-form upstream.
        parts = urlsplit(target)
        host = parts.hostname or ""
        port = parts.port or 80
        if not host and headers:
            for header in headers:
                name, _, value = header.decode("latin-1").partition(":")
                if name.strip().lower() == "host":
                    host, _, port_s = value.strip().rpartition(":")
                    port = int(port_s) if port_s.isdigit() else 80
                    break
        self._log("request", host, port, self._allowed(host))
        if not self._allowed(host):
            self._deny(client, "not allowlisted")
            return
        try:
            upstream = socket.create_connection((host, port), timeout=10)
            origin_line = (
                f"{method} {parts.path or '/'}{'?' + parts.query if parts.query else ''} HTTP/1.1"
            )
            upstream.sendall(origin_line.encode("latin-1") + _LINE)
            for header in headers:
                upstream.sendall(header + _LINE)
            upstream.sendall(_LINE)
            if rest:
                upstream.sendall(rest)
        except OSError:
            self._deny(client, "forward failed")
            return
        _tunnel(client, upstream)
