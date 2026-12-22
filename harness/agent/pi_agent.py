"""Pi coding agent adapter: metered API runs, or local endpoints, audited.

Pi (``@earendil-works/pi-coding-agent``) is a small open-source terminal agent
that talks to any OpenAI-compatible endpoint. VulcanBench runs it in JSON mode
against a pinned bundle and an operator-supplied provider config, so the only
moving parts are the model and Pi's own tool loop. Metered providers bill as
API spend; a ``ollama/<tag>`` spec runs against a local Ollama server with no
spend. Confinement is the macOS seatbelt or, on Linux, a bubblewrap sandbox;
without either the run is recorded unconfined.

Imported lazily by cli_agents to avoid circular adapter registration.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from harness.agent.cli_agents import (
    CliAgentOutcome,
    HarnessCapabilities,
    HarnessPreflight,
    _subscription_env,
)
from harness.agent.muse_code import boundary_profile
from harness.agent.net_relay import (
    BRIDGE_PORT,
    PROXY_PORT,
    NetRelay,
    bridge_wrap,
    endpoint_origin,
)
from harness.agent.providers import ProviderError
from harness.pricing import cost_usd
from harness.redaction import sanitize

# harness spec model ("provider/model") -> environment variables that may hold
# its API key. Pi reads the key from the variable named in models.json, which
# the adapter always exports as MUSE_API_KEY for Meta.
MODELS = {"meta/muse-wonder-1.0": ("MUSE_API_KEY", "META_MUSE_SPARK_API", "MODEL_API_KEY")}
CHILD_KEY_ENV = {"meta": "MUSE_API_KEY"}
# Specs like "ollama/<tag>" or "jaguar/<model>" reach an operator-declared
# endpoint: the models.json in VULCANBENCH_PI_CONFIG declares the provider
# block (baseUrl + api + models) and carries the key or a dummy, so no API
# key environment variable is required.
# Host data never enters the agent sandbox. The base OS stays read-only so
# node, Pi and the shell tools work; home directories, host temp/runtime
# areas, package state and every mounted data volume are masked with tmpfs,
# so the agent sees its workspace and nothing outside it. Before 2026-12-04
# the whole host was bind-mounted read-only: a model-run `find /` in a v3
# flask task spent the whole medium-scale budget crawling two 5.5 TB HDDs,
# and integrity audits kept flagging out_of_workspace reads (other runs'
# directories under ~/.cache/vulcanbench, host package trees).
SANDBOX_MASKS = ("/home", "/root", "/mnt", "/media", "/srv", "/var", "/tmp", "/run")
_DATA_FSTYPES = frozenset(
    {
        "ext2",
        "ext3",
        "ext4",
        "xfs",
        "btrfs",
        "f2fs",
        "vfat",
        "exfat",
        "ntfs",
        "ntfs3",
        "jfs",
        "reiserfs",
    }
)
DISABLED_RESOURCES = (
    "--no-session",
    "--no-context-files",
    "--no-extensions",
    "--no-skills",
    "--no-prompt-templates",
    "--offline",
)


def pinned_install() -> tuple[Path, Path, str, Path]:
    """Node executable, pinned Pi bundle, its SHA256 and the provider config dir."""
    node = Path(os.environ.get("VULCANBENCH_PI_NODE", ""))
    cli = Path(os.environ.get("VULCANBENCH_PI_CLI", ""))
    expected = os.environ.get("VULCANBENCH_PI_SHA256", "")
    config = Path(os.environ.get("VULCANBENCH_PI_CONFIG", ""))
    for label, path in (("VULCANBENCH_PI_NODE", node), ("VULCANBENCH_PI_CLI", cli)):
        if not str(path) or not path.is_absolute() or not path.is_file():
            raise ProviderError(f"Set {label} to an absolute file path")
    if not os.access(node, os.X_OK):
        raise ProviderError("VULCANBENCH_PI_NODE is not executable")
    actual = hashlib.sha256(cli.read_bytes()).hexdigest()
    if len(expected) != 64 or actual != expected:
        raise ProviderError("Pi bundle SHA256 mismatch")
    if not str(config) or not (config / "models.json").is_file():
        raise ProviderError("Set VULCANBENCH_PI_CONFIG to a directory holding models.json")
    return node.resolve(), cli.resolve(), actual, config.resolve()


def _declared_providers() -> dict[str, Any]:
    """Providers declared in the operator's models.json (local or proxied endpoints)."""
    config = Path(os.environ.get("VULCANBENCH_PI_CONFIG", ""))
    try:
        data = json.loads((config / "models.json").read_text())
    except (OSError, ValueError):
        return {}
    return data.get("providers") or {}


def _volume_masks() -> list[str]:
    """Non-root block-device mount points (data volumes) to mask.

    ``--ro-bind / /`` carries every host mount into the sandbox, so an agent
    can crawl attached volumes; tmpfs-ing each mount point hides its contents
    while the base bind keeps the OS tree. tmpfs/proc-style mounts are left
    alone: they are not host data, and masking /dev or /sys would break the
    sandbox itself."""
    try:
        lines = Path("/proc/self/mountinfo").read_text().splitlines()
    except OSError:
        return []
    masks = set()
    for line in lines:
        fields = line.split()
        if len(fields) < 6 or fields[4] == "/":
            continue
        _, sep, right = line.partition(" - ")
        if sep and right.split(" ", 1)[0] in _DATA_FSTYPES:
            mount = fields[4]
            for esc, char in (("\\040", " "), ("\\011", "\t"), ("\\012", "\n")):
                mount = mount.replace(esc, char)
            masks.add(mount)
    return sorted(masks)


def _agent_runtime_binds(node: Path, cli: Path) -> tuple[Path, Path]:
    """The only host-home paths a sandboxed Pi may read: the node binary and
    its release directory (the bundle's node_modules live alongside it)."""
    bundle = cli.parent
    for parent in cli.parents:
        if parent.parent.name == "releases":
            bundle = parent
            break
    return (node, bundle)


def _bwrap_argv(workspace: Path, scratch: Path, agent_ro_binds: tuple[Path, ...] = ()) -> list[str]:
    """Linux confinement: base OS read-only with all host data masked (see
    SANDBOX_MASKS), writes only workspace and scratch, and only the pinned
    agent runtime readable out of the masked home tree. The masks come
    before the binds so the explicit binds re-appear above them; bwrap
    creates the parents a nested bind needs."""
    argv = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
    for mask in [*SANDBOX_MASKS, *_volume_masks()]:
        if Path(mask).is_dir():
            argv += ["--tmpfs", mask]
    argv += ["--bind", str(workspace), str(workspace), "--bind", str(scratch), str(scratch)]
    for path in agent_ro_binds:
        argv += ["--ro-bind", str(path), str(path)]
    return argv


def _rewrite_models_json(models_json: Path, provider: str, new_url: str) -> None:
    """Point the staged provider block's baseUrl at the loopback bridge."""
    data = json.loads(models_json.read_text(encoding="utf-8"))
    data["providers"][provider]["baseUrl"] = new_url
    models_json.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _version(node: Path, cli: Path) -> str | None:
    try:
        proc = subprocess.run(
            [str(node), str(cli), "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            env={**_subscription_env(), "PI_OFFLINE": "1"},
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    out = proc.stdout.strip()
    return f"Pi {out}" if proc.returncode == 0 and out else None


def sandbox_context(scratch: Path) -> str:
    return (
        "Execution environment: an outer OS sandbox is active. Write temporary files inside "
        f"the workspace or $TMPDIR ({scratch / 'tmp'}). Global /tmp and /var/tmp are not "
        "available. Other runs' temporary files and the benchmark checkout are inaccessible. "
        'For mktemp, supply an explicit template such as "$TMPDIR/probe.XXXXXX".\n\n'
    )


def add_usage(message: dict[str, Any], provider: str, model: str, totals: dict[str, Any]) -> None:
    """Fold one finished assistant message's usage into the run totals."""
    if message.get("provider") != provider or message.get("model") != model:
        raise ProviderError(
            f"Pi model mismatch: {message.get('provider')!r}/{message.get('model')!r}"
        )
    usage = message.get("usage")
    if not isinstance(usage, dict):
        raise ProviderError("Pi assistant message has no usage receipt")
    receipt = {}
    for name in ("input", "output", "cacheRead", "cacheWrite", "reasoning"):
        value = usage.get(name, 0)
        if type(value) is not int or value < 0:
            raise ProviderError("Invalid Pi token count")
        receipt[name] = value
    if receipt["reasoning"] > receipt["output"]:
        raise ProviderError("Inconsistent Pi token subsets")
    totals["calls"] += 1
    for name, value in receipt.items():
        totals[name] += value
    pi_cost = (usage.get("cost") or {}).get("total")
    if isinstance(pi_cost, (int, float)):
        totals["pi_cost_usd"] += float(pi_cost)


class PiAdapter:
    harness_id = "pi"

    def capabilities(self) -> HarnessCapabilities:
        return HarnessCapabilities(
            self.harness_id,
            "Pi",
            "pi",
            True,
            True,
            True,
            True,
            False,
            "macOS seatbelt or Linux bubblewrap outer sandbox; isolated writes; read deny",
        )

    def preflight(self) -> HarnessPreflight:
        try:
            node, cli, _, _ = pinned_install()
        except ProviderError as exc:
            return HarnessPreflight(self.harness_id, False, None, False, None, detail=str(exc))
        version = _version(node, cli)
        endpoint = any(
            isinstance(cfg, dict) and cfg.get("baseUrl")
            for name, cfg in _declared_providers().items()
            if name != "meta"
        )
        has_key = any(os.environ.get(k) for keys in MODELS.values() for k in keys) or endpoint
        return HarnessPreflight(
            self.harness_id,
            bool(version),
            version,
            has_key,
            "api-key" if has_key else None,
            detail="API key present; live authentication is checked by the run",
        )

    def run_task(self, **kwargs: Any) -> CliAgentOutcome:
        return self._run(**kwargs)

    def _run(  # noqa: PLR0912, PLR0915 - one process lifecycle and receipt archive
        self,
        *,
        workspace: str | Path,
        prompt: str,
        model: str,
        priced_spec: Any,
        max_turns: int,
        collector: Any,
        stream_log_path: str | Path | None = None,
        timeout_s: float | None = None,
        network: bool = False,
        max_run_cost: float | None = None,
        effort: str | None = None,
        agent_container: Any = None,
        **kwargs: Any,
    ) -> CliAgentOutcome:
        del kwargs
        if agent_container:
            raise ProviderError("Pi runs locally under the outer sandbox, not in a container")
        provider, _, provider_model = model.partition("/")
        if effort is None:
            raise ProviderError("Pi requires an explicit thinking level")
        if timeout_s is None or timeout_s <= 0:
            raise ProviderError("Pi requires a positive wall-clock timeout")
        node, cli, bundle_sha256, config = pinned_install()
        if model not in MODELS and provider not in _declared_providers():
            raise ProviderError(
                f"Pi model {model!r} is not configured for VulcanBench: declare the "
                f"{provider!r} endpoint (baseUrl + api + models) in {config / 'models.json'}"
            )
        if model in MODELS:
            key = next((os.environ[k] for k in MODELS[model] if os.environ.get(k)), None)
            if not key:
                raise ProviderError(f"Pi needs one of {', '.join(MODELS[model])} for {model}")
        checked = self.preflight()
        # HarnessPreflight.ready means subscription-ready; Pi is API-billed by design.
        if not (checked.available and checked.authenticated):
            raise ProviderError(f"Pi preflight failed: {checked.detail}")
        config_sha256 = hashlib.sha256((config / "models.json").read_bytes()).hexdigest()
        workspace = Path(workspace).resolve()
        scratch = Path(tempfile.mkdtemp(prefix="vb-pi-session-")).resolve()
        (scratch / "tmp").mkdir()
        agent_dir = scratch / "agent"
        shutil.copytree(config, agent_dir)
        relay: NetRelay | None = None
        shell_wrap: str | None = None
        env = _subscription_env()
        env.update(
            {
                "PI_CODING_AGENT_DIR": str(agent_dir),
                "PI_OFFLINE": "1",
                "TMPDIR": str(scratch / "tmp"),
                "TMP": str(scratch / "tmp"),
                "TEMP": str(scratch / "tmp"),
            }
        )
        if model in MODELS:
            env[CHILD_KEY_ENV[provider]] = key
        if sys.platform == "darwin":
            profile = boundary_profile(workspace, scratch)
            profile_path = scratch / "boundary.sb"
            profile_path.write_text(profile)
            confinement = ["/usr/bin/sandbox-exec", "-f", str(profile_path)]
            boundary_note = (
                "macOS outer sandbox; workspace/session writes; shared-temp/checkout read deny; "
                "explicit TMPDIR context; no web tools; shell network not isolated; API key in "
                "the agent environment"
            )
            context = sandbox_context(scratch)
        elif shutil.which("bwrap"):
            confinement = _bwrap_argv(workspace, scratch, _agent_runtime_binds(node, cli))
            if os.environ.get("VULCANBENCH_PI_OPEN_NET", "").strip().lower() in {"1", "true"}:
                boundary_note = (
                    "Linux bubblewrap outer sandbox; base OS read-only; workspace/session writes only; "
                    "home, host temp/runtime and mounted data volumes masked with tmpfs; "
                    "pinned Pi runtime read-only; network shared for "
                    "local inference; explicit TMPDIR context; no web tools"
                )
            else:
                # Default posture mirrors the omp adapter: the agent's netns has
                # loopback only. The model endpoint is reachable through a raw
                # bridge the staged config points at; everything else through an
                # allow-listed proxy. An open network hands the agent the fix:
                # an audited pi sweep on shared network reached upstream PRs or
                # egressed out of policy in 13 of 14 runs.
                models_json = agent_dir / "models.json"
                base = (
                    json.loads(models_json.read_text(encoding="utf-8"))
                    .get("providers", {})
                    .get(provider, {})
                    .get("baseUrl")
                )
                if not base:
                    raise ProviderError(
                        f"network isolation: provider {provider!r} declares no baseUrl in "
                        f"{models_json}, so its endpoint cannot be bridged; fix the pinned "
                        "config or set VULCANBENCH_PI_OPEN_NET=1 for the shared-network sandbox"
                    )
                try:
                    origin = endpoint_origin(base)
                except ValueError as exc:
                    raise ProviderError(str(exc)) from exc
                allow = {
                    h.strip().lower()
                    for h in os.environ.get("VULCANBENCH_NET_ALLOW", "").split(",")
                    if h.strip()
                }
                relay = NetRelay(scratch / "relay", origin, allow, scratch / "relay-events.jsonl")
                relay.start()
                base_parts = urlsplit(base)
                _rewrite_models_json(
                    models_json,
                    provider,
                    f"{base_parts.scheme}://127.0.0.1:{BRIDGE_PORT}{base_parts.path or ''}",
                )
                confinement = [*confinement, "--unshare-net"]
                proxy_url = f"http://127.0.0.1:{PROXY_PORT}"
                for key in (
                    "HTTP_PROXY",
                    "http_proxy",
                    "HTTPS_PROXY",
                    "https_proxy",
                    "ALL_PROXY",
                    "all_proxy",
                ):
                    env[key] = proxy_url
                for key in ("NO_PROXY", "no_proxy"):
                    env[key] = "127.0.0.1,localhost"
                boundary_note = (
                    "Linux bubblewrap outer sandbox; base OS read-only; workspace/session writes only; "
                    "home, host temp/runtime and mounted data volumes masked with tmpfs; "
                    "pinned Pi runtime read-only; network isolated: "
                    f"loopback-only netns, model endpoint bridged on :{BRIDGE_PORT}, "
                    f"allow-listed proxy on :{PROXY_PORT} "
                    + (f"(allow: {', '.join(sorted(allow))}); " if allow else "(no other egress); ")
                    + "explicit TMPDIR context; no web tools"
                )
                shell_wrap = bridge_wrap(scratch / "relay")
            context = sandbox_context(scratch)
        else:
            confinement = []
            boundary_note = (
                "no OS confinement: neither seatbelt nor bubblewrap is active, the agent ran "
                "directly on the host"
            )
            context = (
                f"Execution environment: write temporary files inside the workspace or "
                f"$TMPDIR ({scratch / 'tmp'}).\n\n"
            )
        cmd = [
            *(
                confinement
                if shell_wrap is None
                else [*confinement, "/bin/sh", "-c", shell_wrap, "vb-agent"]
            ),
            str(node),
            str(cli),
            "--mode",
            "json",
            *DISABLED_RESOURCES,
            "--provider",
            provider,
            "--model",
            provider_model,
            "--thinking",
            effort,
            context + prompt,
        ]
        session_id = str(uuid.uuid4())
        collector.record(
            "cli_agent_start",
            {
                "harness": self.harness_id,
                "argv": [*cmd[:-1], "<task prompt>"],
                "harness_version": checked.version,
                "bundle_sha256": bundle_sha256,
                "provider_config_sha256": config_sha256,
                "node": str(node),
                "requested_model": model,
                "requested_effort": effort,
                "billing": "api",
                "max_run_cost_usd": max_run_cost,
                "max_turns_note": "Pi has no step cap; the wall-clock timeout bounds the run",
            },
        )
        outcome = CliAgentOutcome(
            harness=self.harness_id,
            requested_model=model,
            session_id=session_id,
            harness_version=checked.version,
            auth_method="api-key" if model in MODELS else "endpoint-configured",
            billing="api",
            cost_basis=("metered-api-pricing" if model in MODELS else "operator-endpoint-declared"),
            execution_boundary=boundary_note,
        )
        proc = subprocess.Popen(
            cmd,
            cwd=workspace,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        errors: list[str] = []
        assert proc.stdout is not None and proc.stderr is not None
        stdout, stderr = proc.stdout, proc.stderr

        def drain() -> None:
            for line in stderr:
                errors.append(line)

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()

        def kill() -> None:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)

        def on_timeout() -> None:
            outcome.timed_out = True
            kill()

        timer = threading.Timer(timeout_s, on_timeout)
        timer.daemon = True
        timer.start()
        totals: dict[str, Any] = dict(
            input=0, output=0, cacheRead=0, cacheWrite=0, reasoning=0, calls=0, pi_cost_usd=0.0
        )
        last_stop: str | None = None
        last_error = ""
        settled = False
        try:
            with Path(stream_log_path or scratch / "stdout.jsonl").open("w") as log:
                for line in stdout:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    log.write(json.dumps(sanitize(event)) + "\n")
                    log.flush()
                    kind = event.get("type")
                    if kind == "agent_settled":
                        settled = True
                    if kind != "message_end":
                        continue
                    message = event.get("message") or {}
                    if message.get("role") != "assistant":
                        continue
                    add_usage(message, provider, provider_model, totals)
                    last_stop = message.get("stopReason")
                    last_error = str(message.get("errorMessage") or "")
                    text = "".join(
                        part.get("text", "")
                        for part in message.get("content") or []
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                    if text:
                        collector.record("assistant_text", {"text": text})
                    if max_run_cost is not None:
                        spent = cost_usd(
                            priced_spec,
                            totals["input"] + totals["cacheRead"] + totals["cacheWrite"],
                            totals["output"],
                            cached_input_tokens=totals["cacheRead"],
                        )
                        if spent is not None and spent > max_run_cost:
                            outcome.cost_capped = True
                            kill()
            proc.wait()
        finally:
            timer.cancel()
            if proc.poll() is None:
                kill()
                proc.wait()
            reader.join(timeout=5)
            if relay is not None:
                relay.close()
            # the relay decision log is the audit's evidence that egress was
            # blocked, so archive it before the scratch HOME is removed
            if stream_log_path:
                archive = Path(stream_log_path).parent / "pi-session"
                archive.mkdir(exist_ok=True)
                with suppress(OSError):
                    shutil.copyfile(scratch / "relay-events.jsonl", archive / "relay-events.jsonl")
            shutil.rmtree(scratch, ignore_errors=True)
        if stream_log_path:
            archive = Path(stream_log_path).parent / "pi-session"
            archive.mkdir(exist_ok=True)
            (archive / "stderr.txt").write_text(str(sanitize("".join(errors))))
            if sys.platform == "darwin":
                (archive / "boundary.sb").write_text(profile)
        outcome.prompt_tokens = totals["input"] + totals["cacheRead"] + totals["cacheWrite"]
        outcome.completion_tokens = totals["output"]
        outcome.cached_input_tokens = totals["cacheRead"]
        outcome.reasoning_output_tokens = totals["reasoning"]
        outcome.num_turns = totals["calls"]
        outcome.reported_model = model if totals["calls"] else None
        outcome.model_identity_confidence = (
            "provider-reported" if totals["calls"] else "requested-only"
        )
        outcome.cli_reported_cost_usd = round(totals["pi_cost_usd"], 6) if totals["calls"] else None
        outcome.finished = bool(settled and last_stop == "stop" and proc.returncode == 0)
        outcome.subtype = last_stop or "no-assistant-message"
        collector.record("pi_usage", totals)
        if not (outcome.timed_out or outcome.cost_capped or outcome.finished):
            detail = last_error or "".join(errors)[-2000:]
            raise ProviderError(
                f"Pi failed, exit={proc.returncode}, stop={last_stop}: {detail[:500]}"
            )
        collector.record("cli_agent_result", outcome.summary())
        return outcome
