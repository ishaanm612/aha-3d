"""Allowlisted filesystem and command checks for the hands-free orchestrator."""
from __future__ import annotations

import os
import shlex
from pathlib import Path


DENIED_SUBSTRINGS = (
    'sudo ',
    ' git push',
    'git push ',
    'rm -rf /',
    'rm -rf ~',
    'curl ',
    'wget ',
    ' ssh ',
    'scp ',
)


def blender_bin() -> str:
    return os.environ.get('RENDER_BLENDER') or os.environ.get('BLENDER_BIN') or 'blender'


def under_any(path: Path, roots: list[Path]) -> bool:
    target = path.resolve()
    for root in roots:
        try:
            target.relative_to(root.resolve())
            return True
        except ValueError:
            continue
    return False


def resolve_read(repo: Path, run_dir: Path, work_dir: Path, rel_or_abs: str) -> Path:
    raw = Path(rel_or_abs)
    if raw.is_absolute():
        path = raw.resolve()
    elif str(rel_or_abs).startswith('workspace/'):
        path = (work_dir / Path(*raw.parts[1:])).resolve()
    elif str(rel_or_abs).startswith('iterations/'):
        path = (run_dir / rel_or_abs).resolve()
    else:
        repo_path = (repo / raw).resolve()
        work_path = (work_dir / raw).resolve()
        if work_path.exists() and not repo_path.exists():
            path = work_path
        else:
            path = repo_path
    if not under_any(path, [repo, run_dir]):
        raise PermissionError(f'read_file denied outside repo/run dir: {path}')
    return path


def resolve_write(repo: Path, run_dir: Path, work_dir: Path, write_roots: list[Path], rel_or_abs: str) -> Path:
    raw = Path(rel_or_abs)
    if raw.is_absolute():
        path = raw.resolve()
    elif str(rel_or_abs).startswith('workspace/'):
        path = (work_dir / Path(*raw.parts[1:])).resolve()
    elif str(rel_or_abs).startswith('iterations/'):
        path = (run_dir / rel_or_abs).resolve()
    else:
        path = (repo / raw).resolve()
    allowed = list(write_roots) + [run_dir]
    if not under_any(path, allowed):
        raise PermissionError(f'write_file denied outside claimed/work roots: {path}')
    return path


def parse_cmd(cmd: str | list) -> list[str]:
    if isinstance(cmd, list):
        return [str(x) for x in cmd]
    return shlex.split(cmd)


def _token_for_match(token: str, repo: Path) -> str:
    """Normalize argv token for prefix matching (repo-relative when possible)."""
    bbin = blender_bin()
    if token in (bbin, 'blender') or Path(token).name == 'blender':
        return 'blender'
    p = Path(token)
    if p.is_absolute():
        try:
            return str(p.resolve().relative_to(repo.resolve()))
        except ValueError:
            return token
    return token


def _prefix_token_matches(got: str, want: str) -> bool:
    if want.endswith('/'):
        return got == want.rstrip('/') or got.startswith(want) or got.startswith(want.rstrip('/') + '/')
    return got == want


def argv_allowed(argv: list[str], prefixes: list[list[str]], repo: Path) -> bool:
    if not argv:
        return False
    joined = ' ' + ' '.join(argv) + ' '
    lowered = joined.lower()
    for bad in DENIED_SUBSTRINGS:
        if bad in lowered:
            return False

    matched_argv = [_token_for_match(t, repo) for t in argv]
    for prefix in prefixes:
        if len(matched_argv) < len(prefix):
            continue
        if all(_prefix_token_matches(matched_argv[i], prefix[i]) for i in range(len(prefix))):
            return True
    return False


def materialize_argv(argv: list[str]) -> list[str]:
    """Replace symbolic blender token with configured binary for execution."""
    out = list(argv)
    if out and out[0] in ('blender', '$BLENDER_BIN', '${BLENDER_BIN}', '$RENDER_BLENDER'):
        out[0] = blender_bin()
    return out
