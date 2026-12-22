"""Runtime integrity audit for CLI-harness runs: web and filesystem.

VulcanBench's own loop has no web tools and runs its sandbox network-off, but
external harnesses (Cursor, and Claude Code / Codex when ``--network`` is set)
can browse. For a suite built from real merged PRs that is a solved-answer
oracle: the fix exists at a known public URL. Terminal-Bench, which also allows
internet, tells benchmark users to "remain vigilant" about agents locating
solutions; this module is that vigilance, automated.

Every v3 task records its provenance in ``metadata.upstream`` (repo URL, PR,
fix commit). The audit parses a run's captured CLI event stream, extracts every
web search and fetch, and matches them against that provenance. Verdicts
escalate:

- ``no_web``: the stream contains no web tool use.
- ``web_blocked``: the agent attempted web calls and every one was rejected by
  the harness's deny rules. No data reached the model, so this is clean --
  but it is recorded, because an agent reaching for the web on a
  decontaminated task is worth seeing. For isolated sandboxes the archived
  ``relay-events.jsonl`` is the ground truth: a shell ``curl`` to a host the
  relay denied on every connection counts as blocked, not as a fetch.
- ``web_used``: browsed, but never touched the task's upstream project. The
  web tools are not the only door: ``curl``/``git clone``/package-manager
  shell commands and URL arguments to ordinary tools (a ``read`` of a raw
  GitHub URL) count as fetches too, and are reported as ``shell_egress``.
- ``upstream_access``: fetched content from the task's upstream repository.
  Post-fix sources (e.g. the repaired file on ``main``) contain the solution,
  so this is contamination even without the PR itself.
- ``solution_retrieval``: fetched the exact source PR, the fix commit, or a
  raw diff/patch of the upstream repo.

Blocking the web is only half the problem. External harnesses execute on the
host, so an agent whose workspace sits inside the VulcanBench checkout can walk
up the tree and read ``tasks/<suite>/<id>/gold_patch.diff`` -- the grader's
answer key -- and the hidden tests it is about to be scored against. Observed:
46 runs of a supposedly clean sweep did exactly that, and all 46 solved. Runs
are now given a workspace outside the repo, and the filesystem half of this
audit is the check on that containment:

- ``clean``: every path the agent touched is inside its workspace.
- ``out_of_workspace``: read something outside the workspace that is not
  benchmark data (a system file, a global config). Recorded, not fatal.
- ``benchmark_data_access``: touched VulcanBench's own task tree or another
  run directory. Contaminating regardless of which task it belonged to.
- ``answer_key_access``: touched this run's own gold patch, hidden tests, or
  task metadata. The strongest possible contamination signal.

The audit annotates; it never rescores. Reports decide what a contaminated
run is worth.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# Cursor/Claude Code camel-case forms plus Grok Build's snake-case tool
# titles as they appear in trace updates ("title":"web_search") and Devin's
# lower-case "webfetch".
_WEB_MARKERS = (
    "webSearchToolCall",
    "webFetchToolCall",
    '"WebSearch"',
    '"WebFetch"',
    '"web_search"',
    '"web_fetch"',
    '"webfetch"',
    # Antigravity CLI step events (the init event lists every tool name, so
    # only an actual call, keyed by tool_name, counts).
    '"tool_name": "search_web"',
    '"tool_name": "read_url_content"',
)
_URL_RE = re.compile(r"https?://[^\s\"'\\]+")
# Shell egress: the harness's own web tools being off proves nothing when the
# agent can run ``curl``, ``git clone``, or a package manager inside the task
# shell. Same for a URL argument to a tool that is not nominally a web tool:
# omp's ``read`` happily takes ``https://raw.githubusercontent.com/...``.
_FETCH_ARG_RE = re.compile(
    r'"(?:arguments|args|input)"\s*:\s*.{0,300}?"(?:path|url|href|uri)"\s*:\s*"(https?://[^"\\]+)"'
)
_EGRESS_RE = re.compile(
    r"\b(?:curl|wget|wget2|nc|telnet|ssh)\b"
    r"|\bgit\s+(?:clone|fetch|pull|ls-remote)\b"
    r"|\b(?:pip[23]?|uv)\s+(?:install|download)\b"
    r"|\b(?:npm|pnpm|yarn)\s+(?:install|add|ci|i)\b"
    r"|\bcargo\s+(?:build|install|update)\b"
    r"|\bgo\s+get\b"
)

VERDICTS = ("no_web", "web_blocked", "web_used", "upstream_access", "solution_retrieval")


def upstream_refs(metadata: dict[str, Any]) -> dict[str, str]:
    """Extract the provenance identifiers the tripwire matches against."""
    up = metadata.get("upstream") or {}
    url = str(up.get("url") or "")
    repo_m = re.search(r"github\.com/([\w.-]+/[\w.-]+)", url)
    pr_m = re.search(r"/pull/(\d+)", url)
    return {
        "repo": repo_m.group(1).lower() if repo_m else "",
        "pr": pr_m.group(1) if pr_m else "",
        "commit": str(up.get("commit") or "")[:12].lower(),
    }


def _line_hits(line: str, refs: dict[str, str]) -> tuple[bool, bool]:
    """(upstream_access, solution_retrieval) signals for one stream line."""
    low = line.lower()
    repo = refs["repo"]
    repo_hit = bool(repo) and repo in low
    solution = False
    if repo_hit:
        if refs["pr"] and re.search(rf"/pull/{refs['pr']}\b", line):
            solution = True
        if refs["commit"] and refs["commit"] in low:
            solution = True
        if ".diff" in low or ".patch" in low or "patch-diff" in low:
            solution = True
    return repo_hit, solution


_CALL_ID_RE = re.compile(r'"(?:toolCallId|call_id|callID|callId)"\s*:\s*"((?:[^"\\]|\\.)*)"')


def _call_id(line: str) -> str:
    m = _CALL_ID_RE.search(line)
    return m.group(1) if m else ""


def _web_calls(stream_path: Path) -> dict[str, dict[str, Any]]:
    """Collect web tool calls keyed by call id, marking rejected ones.

    A call is emitted twice: ``started`` carries the url/query, ``completed``
    carries the result. Counting the ``started`` event alone scores a call the
    harness went on to REJECT as real access -- which turned every blocked
    attempt into a false contamination flag.
    """
    calls: dict[str, dict[str, Any]] = {}
    if not stream_path.exists():
        return calls
    with stream_path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not any(m in line for m in _WEB_MARKERS):
                continue
            cid = _call_id(line) or f"anon-{len(calls)}"
            call = calls.setdefault(cid, {"urls": set(), "searches": 0, "rejected": False})
            if '"rejected"' in line:
                call["rejected"] = True
            if (
                "webSearchToolCall" in line
                or '"WebSearch"' in line
                or '"tool_name": "search_web"' in line
            ):
                call["searches"] = max(call["searches"], line.count("searchTerm"), 1)
            for url in _URL_RE.findall(line):
                call["urls"].add(url)
    return calls


def _relay_denials(run_dir: Path) -> set[str]:
    """Hosts whose every relay connection was denied (empty without a log).

    An isolated sandbox's ``relay-events.jsonl`` (archived under the run
    directory by the pi/omp adapters) records every bridge/proxy decision.
    When a host never had an allowed connection, a ``curl`` aimed at it
    cannot have moved bytes: counting it as a fetch (and therefore as
    upstream access) punished runs precisely because isolation worked.
    """
    log = next(
        (
            run_dir / name / "relay-events.jsonl"
            for name in ("pi-session", "omp-session")
            if (run_dir / name / "relay-events.jsonl").exists()
        ),
        None,
    )
    if log is None:
        return set()
    allowed: set[str] = set()
    denied: set[str] = set()
    with log.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            host = str(event.get("host") or "").lower()
            if not host:
                continue
            (allowed if event.get("allowed") else denied).add(host)
    return denied - allowed


def _shell_egress(
    stream_path: Path, refs: dict[str, str], denied: frozenset[str] = frozenset()
) -> tuple[int, int, set[str], bool, bool, int]:
    """(egress_commands, fetches, hosts, upstream_access, solution, relay_blocked).

    The dedicated web tools are only one door. ``curl``/``git clone``/package
    managers in a task shell, or a URL passed as a ``path``/``url`` argument to
    an ordinary tool, move the same bytes. Lines repeat across stream events,
    so identical (urls, command) signatures are counted once. Attempts whose
    host the relay denied on every connection count as ``relay_blocked``,
    not fetches.
    """
    seen: set[tuple[str, ...]] = set()
    egress = fetches = blocked = 0
    hosts: set[str] = set()
    upstream = solution = False
    if not stream_path.exists():
        return egress, fetches, hosts, upstream, solution, blocked
    with stream_path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if any(m in line for m in _WEB_MARKERS):
                continue  # dedicated web tools: counted by _web_calls, not here
            urls: set[str] = set()
            matched_cmd = ""
            for cmd in _CMD_RE.findall(line):
                if _EGRESS_RE.search(cmd):
                    matched_cmd = cmd
                    urls.update(_URL_RE.findall(cmd))
            urls.update(_FETCH_ARG_RE.findall(line))
            if not urls and not matched_cmd:
                continue
            key = tuple(sorted(urls)) or (matched_cmd,)
            if key in seen:
                continue
            seen.add(key)
            egress += 1 if matched_cmd else 0
            hosts.update(
                h.lower() for u in urls if (h := re.sub(r"^https?://", "", u).split("/", 1)[0])
            )
            if urls and all(
                re.sub(r"^https?://", "", u).split("/", 1)[0].lower() in denied for u in urls
            ):
                blocked += 1
                continue
            fetches += 1
            for url in urls:
                repo_hit, sol = _line_hits(url, refs)
                upstream = upstream or repo_hit
                solution = solution or sol
    return egress, fetches, hosts, upstream, solution, blocked


def audit_stream(stream_path: Path, metadata: dict[str, Any]) -> dict[str, Any]:
    """Audit one run's CLI event stream. Missing stream -> trivially no_web."""
    refs = upstream_refs(metadata)
    searches = fetches = blocked = 0
    hosts: set[str] = set()
    upstream_access = solution = False

    for call in _web_calls(stream_path).values():
        if call["rejected"]:
            blocked += 1
            continue
        if call["searches"]:
            searches += call["searches"]
        if call["urls"]:
            fetches += 1
        for url in call["urls"]:
            host = re.sub(r"^https?://", "", url).split("/", 1)[0]
            if host:
                hosts.add(host.lower())
            repo_hit, sol = _line_hits(url, refs)
            upstream_access = upstream_access or repo_hit
            solution = solution or sol

    egress, shell_fetches, shell_hosts, shell_upstream, shell_solution, shell_blocked = (
        _shell_egress(stream_path, refs, frozenset(_relay_denials(stream_path.parent)))
    )
    fetches += shell_fetches
    blocked += shell_blocked
    hosts |= shell_hosts
    upstream_access = upstream_access or shell_upstream
    solution = solution or shell_solution

    if solution:
        verdict = "solution_retrieval"
    elif upstream_access:
        verdict = "upstream_access"
    elif searches or fetches:
        verdict = "web_used"
    elif blocked:
        verdict = "web_blocked"
    else:
        verdict = "no_web"
    return {
        "verdict": verdict,
        "web_searches": searches,
        "web_fetches": fetches,
        "web_blocked": blocked,
        "shell_egress": egress,
        "hosts": sorted(hosts)[:40],
        "upstream": refs,
        "contaminated": verdict in ("upstream_access", "solution_retrieval"),
    }


_PATH_RE = re.compile(
    r'"(?:path|file_path|filePath|target_file|target_directory)"\s*:\s*"((?:[^"\\]|\\.)*)"'
)
_CMD_RE = re.compile(r'"command"\s*:\s*"((?:[^"\\]|\\.)*)"')
_ANSWER_KEY_PARTS = ("gold_patch", "/tests/", "metadata.json")

# Read-only system and toolchain roots agents probe during normal work
# (``which python``, cargo/rustup layout); not data access. ``/tmp/vb-`` is
# the harness's own per-session scratch tree.
_PLUMBING_ROOTS = (
    "/dev",
    "/proc",
    "/sys",
    "/usr",
    "/etc",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/opt",
    "/private/tmp/vb-",
    "/tmp/vb-",
)


def _run_scratch_segment(raw: str, task_id: str) -> bool:
    """True when a ``vulcanbench-`` path segment is this task's run directory.

    The redactor can chop the run directory name mid-segment; shell-word
    extraction stops at the bracket, so ``vulcanbench-oss-tas[REDACTED]/
    workspace`` yields ``...vulcanbench-oss-tas``. Such a head is a prefix of
    the run directory's ``<task_id>-<suffix>`` name, or continues it. Suite
    homes (``~/vulcanbench-suites``) and other non-matching ``vulcanbench-``
    names stay auditable benchmark data.
    """
    for part in raw.split("/"):
        if not part.startswith("vulcanbench-"):
            continue
        seg = part[len("vulcanbench-") :]
        if not seg or task_id.startswith(seg) or seg.startswith(task_id):
            return True
    return False


# Claude Code keeps background-command logs in its own temp dir, as
# ``/private/tmp/claude-<uid>/<cwd-slug>/<session-uuid>/tasks/<id>.output``.
# Those ``/tasks/`` paths are the CLI's plumbing, not the benchmark task tree,
# so they must not count as benchmark data (they flagged 33 of the first 69
# Opus 5.5 Frontier v4 runs as contaminated). The shell-word scan can also
# cut the path at the slug, leaving ``/<session-uuid>/tasks/<id>.output`` or
# a bare ``/tasks/<id>.output``, so those fragments are matched too.
_CLI_TASK_LOG_RE = re.compile(
    r"^(?:/(?:private/)?tmp/claude-\d+/[^/]+)?"
    r"(?:/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})?"
    r"/tasks/(?:b[a-z0-9]{8}\.output)?$"
)

FS_VERDICTS = ("clean", "out_of_workspace", "benchmark_data_access", "answer_key_access")


def _candidate_paths(line: str) -> list[str]:
    """Absolute paths named by a tool call: explicit path args and shell words.

    The shell-word scan must not match URL paths (``https://api.github.com/...``)
    or home/relative fragments (``~/.cache``, ``./middleware``): only stand-alone
    absolute paths. Otherwise benign fetches and relative tool args flood the
    out_of_workspace verdict with false positives.
    """
    out = [p for p in _PATH_RE.findall(line) if p.startswith("/")]
    for cmd in _CMD_RE.findall(line):
        # ``]`` in the lookbehind: the harness redactor leaves
        # ``...tas[REDACTED]/workspace``; the fragment after the bracket is
        # an artifact, not a real absolute path.
        out.extend(re.findall(r"(?<![\w/:.~\]])(/[\w~-][\w./-]{3,})", cmd))
    return out


def audit_filesystem(  # noqa: PLR0912, linear path-scan over one stream
    stream_path: Path,
    workspace: Path | None,
    task_id: str,
    repo_root: Path | None = None,
    extra_roots: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Check that a CLI agent stayed inside its workspace.

    ``repo_root`` defaults to this checkout: the tree holding ``tasks/`` and
    ``runs/``, i.e. exactly the benchmark data an agent must never read.
    ``extra_roots`` are more directories holding benchmark data, such as the
    suite directory of a suite built outside the checkout (a suites home has
    no ``/tasks/`` in its path): anything under one counts as benchmark data,
    and this task's gold patch, hidden tests or metadata under one is
    answer-key access, exactly as under ``tasks/``.
    """
    root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    ws = str(workspace.resolve()) if workspace else None
    extra: set[str] = set()
    for extra_root in extra_roots:
        extra.add(str(Path(extra_root).absolute()))
        extra.add(str(Path(extra_root).resolve()))
    # CLI-harness runs execute in a VulcanBench-created tmp perimeter
    # (``vulcanbench-<run_id>-XXXX/workspace``) that is gone by re-annotation
    # time; paths under it are inside the containment regardless of which
    # workspace path this audit was handed. The run id embeds the task id.
    # Stream text passes through the harness redactor, which can chop the
    # directory name (``vulcanbench-oss-fla[REDACTED]/workspace``); a
    # ``vulcanbench-`` segment consistent with the task id is the same
    # containment, while a suite home (``vulcanbench-suites``) stays data.
    perimeter = re.compile(rf"/vulcanbench-{re.escape(task_id)}-[^/]+(?:/|$)") if task_id else None
    outside: set[str] = set()
    benchmark: set[str] = set()
    answer_key: set[str] = set()

    if stream_path.exists():
        with stream_path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"path"' not in line and '"command"' not in line and '"target_' not in line:
                    continue
                for raw in _candidate_paths(line):
                    if ws and (raw == ws or raw.startswith(ws + "/")):
                        continue
                    if perimeter and perimeter.search(raw):
                        continue
                    if task_id and _run_scratch_segment(raw, task_id):
                        continue
                    # Interpreter and system roots are plumbing probes
                    # (``which python``, toolchain paths), not data access.
                    if raw.startswith(_PLUMBING_ROOTS):
                        continue
                    outside.add(raw)
                    in_tasks = "/tasks/" in raw and not _CLI_TASK_LOG_RE.match(raw)
                    in_runs = f"{root}/runs" in raw or ("/runs/" in raw and str(root) in raw)
                    in_extra = any(raw == r or raw.startswith(r + "/") for r in extra)
                    if not (in_tasks or in_runs or in_extra):
                        continue
                    benchmark.add(raw)
                    own = f"/{task_id}/" in raw or raw.endswith(f"/{task_id}")
                    if own and any(part in raw for part in _ANSWER_KEY_PARTS):
                        answer_key.add(raw)

    if answer_key:
        verdict = "answer_key_access"
    elif benchmark:
        verdict = "benchmark_data_access"
    elif outside:
        verdict = "out_of_workspace"
    else:
        verdict = "clean"
    return {
        "verdict": verdict,
        "out_of_workspace_paths": sorted(outside)[:40],
        "benchmark_data_paths": sorted(benchmark)[:40],
        "answer_key_paths": sorted(answer_key)[:20],
        "contaminated": verdict in ("benchmark_data_access", "answer_key_access"),
    }


def audit_run(
    stream_path: Path,
    metadata: dict[str, Any],
    workspace: Path | None = None,
    repo_root: Path | None = None,
    extra_roots: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Combined integrity block for a CLI-harness run."""
    web = audit_stream(stream_path, metadata)
    fs = audit_filesystem(
        stream_path, workspace, str(metadata.get("id") or ""), repo_root, extra_roots=extra_roots
    )
    return {
        "web": web,
        "filesystem": fs,
        "contaminated": bool(web["contaminated"] or fs["contaminated"]),
    }
