"""Claim-stream SOURCES — turn a git repo's history into ClaimStreams.

`stream.py` is the substrate (source-agnostic timelines); this is the source
layer. It walks each tracked file oldest->newest (two subprocesses per file,
batched), parses each version into a `{field: value}` picture, and hands the
per-version snapshots to `ClaimStream.from_snapshots`.

Three field kinds, the ones a repo actually versions:

  dependencies   lockfiles FIRST (package-lock / poetry / uv / Cargo / yarn —
                 the richest trajectories: a re-pin is a natural zombie),
                 then requirements.txt / package.json / pyproject.toml /
                 Cargo.toml -> field = package, value = pinned version.
  config         *.json config files -> field = dotted key path, value = leaf.
  agent_rules    AGENTS.md / CLAUDE.md -> field = rule term, value = its
                 definition (exact markdown extraction, no model).

Everything here is offline and replayable (git only) — the `transform`
verb's engine.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .gitwalk import walk_file_history
from .stream import ClaimStream, Snapshot, norm_key_repo

# --- parsers: one version's text -> {field: value} --------------------------

_REQ = re.compile(r"^\s*([A-Za-z0-9._-]+)\s*(?:\[[^\]]*\])?\s*"
                  r"(==|~=|>=|<=|!=|>|<|===)\s*([^\s;#]+)")


def parse_requirements(text: str) -> Dict[str, str]:
    """requirements.txt -> {package: version}. Only pinned/bounded lines;
    `-r`, comments, blanks, and bare (unversioned) names are skipped."""
    out: Dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "-", "http")):
            continue
        m = _REQ.match(line)
        if m:
            out[m.group(1).lower()] = m.group(3)
    return out


def parse_package_json(text: str) -> Dict[str, str]:
    """package.json -> {package: version}; devDependencies prefixed `dev:`
    so a package in both scopes stays two distinct fields."""
    try:
        j = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return {}
    out: Dict[str, str] = {}
    for scope, prefix in (("dependencies", ""), ("devDependencies", "dev:"),
                          ("peerDependencies", "peer:")):
        block = j.get(scope)
        if isinstance(block, dict):
            for name, ver in block.items():
                if isinstance(ver, str):
                    out[f"{prefix}{name}"] = ver
    return out


def _flatten(obj, prefix="") -> Dict[str, str]:
    out: Dict[str, str] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_flatten(v, f"{prefix}{k}."))
    elif isinstance(obj, list):
        out[prefix.rstrip(".")] = json.dumps(obj, sort_keys=True)
    else:
        out[prefix.rstrip(".")] = json.dumps(obj)
    return out


def parse_json_config(text: str) -> Dict[str, str]:
    """Structured config -> {dotted.key.path: json-encoded leaf}."""
    try:
        return _flatten(json.loads(text))
    except (json.JSONDecodeError, ValueError):
        return {}


def parse_agent_rules(text: str) -> Dict[str, str]:
    """Agent-rule markdown -> {claim term: definition}, deterministic.

    Delegates to the package's markdown rule extractor, so a rule's
    supersession across commits becomes a value change on that term's field.
    """
    from .mdrules import extract_markdown_claims, strip_code_fences
    out: Dict[str, str] = {}
    for term, defn in extract_markdown_claims(strip_code_fences(text)):
        out[term] = defn
    return out


# --- lockfiles: the richest trajectories (re-pins = natural zombies) --------

def parse_package_lock(text: str) -> Dict[str, str]:
    """package-lock.json (v1/v2/v3) -> {install path: resolved version}.

    v2/v3: the `packages` map, keyed by `node_modules/...` install path —
    kept (minus the leading `node_modules/`) so nested duplicate installs
    stay distinct fields. v1: the recursive `dependencies` tree, keyed the
    same way. The root package entry ("") is skipped (package.json owns it).
    """
    try:
        j = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return {}
    out: Dict[str, str] = {}
    pkgs = j.get("packages")
    if isinstance(pkgs, dict):                     # lockfileVersion 2/3
        for path, info in pkgs.items():
            if not path or not isinstance(info, dict):
                continue
            ver = info.get("version")
            if isinstance(ver, str):
                out[path.removeprefix("node_modules/")] = ver
        return out

    def _walk(deps: dict, prefix: str) -> None:    # lockfileVersion 1
        for name, info in deps.items():
            if not isinstance(info, dict):
                continue
            ver = info.get("version")
            if isinstance(ver, str):
                out[f"{prefix}{name}"] = ver
            sub = info.get("dependencies")
            if isinstance(sub, dict):
                _walk(sub, f"{prefix}{name}/node_modules/")
    deps = j.get("dependencies")
    if isinstance(deps, dict):
        _walk(deps, "")
    return out


def _toml_load(text: str) -> Optional[dict]:
    import tomllib
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return None


def _toml_package_array(text: str) -> Dict[str, str]:
    """TOML lockfiles with a [[package]] array (poetry.lock / uv.lock /
    Cargo.lock) -> {name: version}. A name locked at several versions at
    once (Cargo allows it) becomes ONE field whose value is the sorted
    version set — a set change is the claim event."""
    j = _toml_load(text)
    if j is None:
        return {}
    vers: Dict[str, List[str]] = {}
    for p in j.get("package", []):
        name, ver = p.get("name"), p.get("version")
        if isinstance(name, str) and isinstance(ver, str):
            vers.setdefault(name, []).append(ver)
    return {n: ", ".join(sorted(vs)) for n, vs in vers.items()}


_YARN_HEADER = re.compile(r'^"?([^\s"]+?)@')          # first selector's name
_YARN_VERSION = re.compile(r'^\s+version:?\s+"?([^\s"]+)"?\s*$')


def parse_yarn_lock(text: str) -> Dict[str, str]:
    """yarn.lock (classic v1 and berry) -> {package: version(s)}.

    Header lines name the selectors ("pkg@^1.0.0", scoped "@org/pkg@..."
    or berry "pkg@npm:^1.0.0"); the indented `version` line resolves them.
    Several simultaneous resolutions of one name fold to a sorted set."""
    vers: Dict[str, set] = {}
    current: Optional[str] = None
    for line in text.splitlines():
        if line and not line[0].isspace() and not line.startswith("#"):
            head = line.rstrip(":").split(",")[0].strip().strip('"')
            at = head.rfind("@")
            current = head[:at] if at > 0 else None
        elif current:
            m = _YARN_VERSION.match(line)
            if m:
                vers.setdefault(current, set()).add(m.group(1))
    return {n: ", ".join(sorted(vs)) for n, vs in vers.items()}


# --- TOML manifests (pyproject.toml / Cargo.toml) ----------------------------

def parse_pyproject(text: str) -> Dict[str, str]:
    """pyproject.toml -> {package: constraint}. Covers PEP 621
    `[project] dependencies` + `optional-dependencies` (fields prefixed
    `<group>:`) and `[tool.poetry.*dependencies]`. Unversioned deps are
    skipped, mirroring parse_requirements."""
    j = _toml_load(text)
    if j is None:
        return {}
    out: Dict[str, str] = {}

    def _pep508(items, prefix=""):
        for dep in items or []:
            m = _REQ.match(dep) if isinstance(dep, str) else None
            if m:
                out[f"{prefix}{m.group(1).lower()}"] = m.group(3)

    proj = j.get("project", {})
    _pep508(proj.get("dependencies"))
    for group, items in (proj.get("optional-dependencies") or {}).items():
        _pep508(items, prefix=f"{group}:")
    poetry = j.get("tool", {}).get("poetry", {})
    blocks = [("", poetry.get("dependencies"))]
    for group, g in (poetry.get("group") or {}).items():
        blocks.append((f"{group}:", (g or {}).get("dependencies")))
    for prefix, block in blocks:
        for name, spec in (block or {}).items():
            if isinstance(spec, dict):
                spec = spec.get("version")
            if isinstance(spec, str):
                out[f"{prefix}{name.lower()}"] = spec
    return out


def parse_cargo_toml(text: str) -> Dict[str, str]:
    """Cargo.toml -> {crate: version requirement}; dev-/build-/workspace
    dependency tables prefixed so one crate in two scopes stays two fields.
    Table specs use their `version` key; path/git-only deps are skipped."""
    j = _toml_load(text)
    if j is None:
        return {}
    out: Dict[str, str] = {}
    scopes = [("dependencies", ""), ("dev-dependencies", "dev:"),
              ("build-dependencies", "build:")]
    for block, prefix in scopes:
        for name, spec in (j.get(block) or {}).items():
            if isinstance(spec, dict):
                spec = spec.get("version")
            if isinstance(spec, str):
                out[f"{prefix}{name}"] = spec
    for name, spec in (j.get("workspace", {}).get("dependencies") or {}).items():
        if isinstance(spec, dict):
            spec = spec.get("version")
        if isinstance(spec, str):
            out[f"workspace:{name}"] = spec
    return out


# filename -> (parser, category). Extend freely; unknown files are ignored.
PARSERS: Dict[str, tuple] = {
    # lockfiles first — the richest trajectories (re-pins = natural zombies)
    "package-lock.json": (parse_package_lock, "dependencies"),
    "poetry.lock": (_toml_package_array, "dependencies"),
    "uv.lock": (_toml_package_array, "dependencies"),
    "Cargo.lock": (_toml_package_array, "dependencies"),
    "yarn.lock": (parse_yarn_lock, "dependencies"),
    # manifests
    "requirements.txt": (parse_requirements, "dependencies"),
    "package.json": (parse_package_json, "dependencies"),
    "pyproject.toml": (parse_pyproject, "dependencies"),
    "Cargo.toml": (parse_cargo_toml, "dependencies"),
    # agent-rule files
    "AGENTS.md": (parse_agent_rules, "agent_rules"),
    "CLAUDE.md": (parse_agent_rules, "agent_rules"),
}


def _walk_history_batched(repo_path: str,
                          file_path: str) -> List[tuple]:
    """[(commit, unix_ts, content)] oldest->newest — the same contract (and
    the same commit list / content bytes) as `gitwalk.walk_file_history`,
    but TWO subprocesses per file instead of O(commits): one `git log` for
    the commit list, one `git cat-file --batch` fed `commit:path` requests
    for every version's content (the 10k-commit perf path). A commit where
    the path is absent (pre-rename) answers `missing` and is skipped,
    byte-for-byte the `git show` behavior."""
    import subprocess
    log = subprocess.run(
        ["git", "-C", repo_path, "log", "--reverse", "--follow",
         "--format=%H %ct", "--", file_path],
        capture_output=True, text=True)
    if log.returncode != 0 or not log.stdout:
        return []
    commits: List[tuple] = []
    for line in log.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            commits.append((parts[0], int(parts[1])))
    if not commits:
        return []
    req = "".join(f"{c}:{file_path}\n" for c, _ in commits)
    batch = subprocess.run(
        ["git", "-C", repo_path, "cat-file", "--batch"],
        input=req.encode(), capture_output=True)
    if batch.returncode != 0:
        return walk_file_history(repo_path, file_path)   # fallback
    out: List[tuple] = []
    buf, pos = batch.stdout, 0
    for commit, ts in commits:
        nl = buf.index(b"\n", pos)
        header = buf[pos:nl].split()
        pos = nl + 1
        if len(header) != 3:                  # `<name> missing` etc.
            continue
        size = int(header[2])
        body = buf[pos:pos + size]
        pos += size + 1                       # + trailing LF
        if header[1] == b"blob":
            out.append((commit, ts, body.decode("utf-8", "replace")))
    return out


def _snapshots(repo_path: str, file_path: str,
               parser: Callable[[str], Dict[str, str]]) -> List[Snapshot]:
    """Walk a file's history -> version snapshots for from_snapshots."""
    snaps: List[Snapshot] = []
    for idx, (commit, ts, content) in enumerate(
            _walk_history_batched(repo_path, file_path)):
        # git ts is unix seconds; ISO keeps parity with the corpus `ts` surface
        iso = _iso(ts)
        snaps.append((idx, iso, commit, parser(content)))
    return snaps


def _iso(unix_ts: int) -> str:
    import datetime
    return datetime.datetime.fromtimestamp(
        int(unix_ts), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_stream(repo_path: str, file_path: str,
                parser: Optional[Callable[[str], Dict[str, str]]] = None,
                category: Optional[str] = None,
                entity: Optional[str] = None) -> Optional[ClaimStream]:
    """One file's git history -> one ClaimStream (None if no history)."""
    if parser is None:
        parser, cat = PARSERS.get(Path(file_path).name, (None, None))
        if parser is None:
            raise ValueError(f"no parser registered for {file_path!r}; "
                             f"pass parser= explicitly")
        category = category or cat
    snaps = _snapshots(repo_path, file_path, parser)
    if not snaps:
        return None
    # repo values are separator-significant (versions/paths/timestamps): use
    # the repo comparison key so distinct pins stay distinct claim surfaces.
    return ClaimStream.from_snapshots(entity or file_path,
                                      category or "config", snaps,
                                      key_fn=norm_key_repo)


def git_repo_streams(repo_path: str,
                     files: Optional[List[str]] = None) -> List[ClaimStream]:
    """Every recognized versioned file in `repo_path` -> its ClaimStream.

    With no `files`, discovers TRACKED files anywhere in the tree whose
    basename is registered in PARSERS (`git ls-files`) — monorepos keep
    their lockfiles in subdirectories. Files with no change-bearing history
    yield no stream. Explicit `files` are repo-root-relative paths.
    """
    if files is not None:
        names = files
    else:
        import subprocess
        ls = subprocess.run(["git", "-C", repo_path, "ls-files"],
                            capture_output=True, text=True)
        tracked = ls.stdout.splitlines() if ls.returncode == 0 else []
        names = sorted(p for p in tracked if Path(p).name in PARSERS)
        if not names:                       # bare/odd repos: root-level try
            names = list(PARSERS)
    streams: List[ClaimStream] = []
    for name in names:
        try:
            s = file_stream(repo_path, name)
        except ValueError:
            continue
        if s is not None and s.fields:
            streams.append(s)
    return streams
