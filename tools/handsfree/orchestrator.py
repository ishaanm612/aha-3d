"""DeepSeek OpenRouter tool-calling repair turn (allowlisted tools only)."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from . import allowlist
from . import openrouter

SYSTEM_CONTRACT = """You are the aha3d hands-free repair orchestrator (DeepSeek via OpenRouter).
You edit claimed scene paths and re-run allowlisted commands only. You do NOT register formal acceptance.

Hard constraints (AGENTS contract):
- Confirm an active task claim before writes; do not touch unclaimed paths.
- One GPU job at a time; prefer scripts already used for this scene.
- Pi3X geometry is reference material, not the authored room.
- Preserve source materials, requested camera/timing, and existing local data.
- Whole-body translation may improve contact/penetration; do NOT modify joint poses to remove collisions; do NOT run human 6D leg repair / leg IK; do NOT invent finger MoCap.
- Write short findings into the current iteration notes under the run workspace.
- When finished with this repair turn, call submit_done with a short summary of changes.

Tools: read_file, write_file, list_dir, run_cmd (allowlisted argv prefixes only), submit_done.
Denied: git push, sudo, arbitrary network tools, destructive rm outside the work dir, unlisted binaries.
"""

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        'type': 'function',
        'function': {
            'name': 'read_file',
            'description': 'Read a text file under the repo or this handsfree run directory.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {'type': 'string', 'description': 'Repo-relative, workspace/, iterations/, or absolute path under allowed roots.'},
                    'max_chars': {'type': 'integer', 'description': 'Optional truncate length (default 40000).'},
                },
                'required': ['path'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'write_file',
            'description': 'Write text under claimed paths or the handsfree workspace/iterations tree.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {'type': 'string'},
                    'content': {'type': 'string'},
                },
                'required': ['path', 'content'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'list_dir',
            'description': 'List a directory under the repo or run directory.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {'type': 'string'},
                    'glob': {'type': 'string', 'description': 'Optional glob within the directory (e.g. *.png).'},
                },
                'required': ['path'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'run_cmd',
            'description': 'Run an allowlisted command (argv array preferred). Prefixes: python3 tools/, python3 runs/<scene>/_tools/, blender -b, ffmpeg, ffprobe, python3 tools/task_claim.py list.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'argv': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Command argv.'},
                    'cmd': {'type': 'string', 'description': 'Shell-style string if argv not provided.'},
                    'timeout_sec': {'type': 'integer'},
                },
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'submit_done',
            'description': 'End this repair turn so the driver can re-assemble evidence and re-critique.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'summary': {'type': 'string'},
                },
                'required': ['summary'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'submit_pipeline_done',
            'description': 'End the pipeline phase; delivery stills should exist so the driver can enter critique.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'summary': {'type': 'string'},
                    'stills_dir': {'type': 'string', 'description': 'Optional path to stills used for critique.'},
                },
                'required': ['summary'],
            },
        },
    },
]

STOP_TOOLS = frozenset({'submit_done', 'submit_pipeline_done'})


def _tool_call_id(tc: dict) -> str:
    return tc.get('id') or tc.get('tool_call_id') or 'tool'


def _parse_args(tc: dict) -> dict:
    fn = tc.get('function') or {}
    raw = fn.get('arguments') or '{}'
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {'_raw': raw, '_error': 'invalid JSON arguments'}


class RepairContext:
    def __init__(
        self,
        *,
        repo: Path,
        run_dir: Path,
        work_dir: Path,
        iter_dir: Path,
        write_roots: list[Path],
        cmd_prefixes: list[list[str]],
        default_timeout: int,
    ):
        self.repo = repo
        self.run_dir = run_dir
        self.work_dir = work_dir
        self.iter_dir = iter_dir
        self.write_roots = write_roots
        self.cmd_prefixes = cmd_prefixes
        self.default_timeout = default_timeout
        self.tool_log: list[dict[str, Any]] = []
        self.done_summary: str | None = None
        self.done_kind: str | None = None
        self.done_meta: dict[str, Any] = {}


def execute_tool(ctx: RepairContext, name: str, args: dict) -> dict[str, Any]:
    if name in STOP_TOOLS:
        ctx.done_summary = str(args.get('summary') or '')
        ctx.done_kind = name
        ctx.done_meta = {k: v for k, v in args.items() if k != 'summary'}
        return {'ok': True, 'summary': ctx.done_summary, 'kind': name, **ctx.done_meta}

    if name == 'read_file':
        path = allowlist.resolve_read(ctx.repo, ctx.run_dir, ctx.work_dir, str(args['path']))
        if not path.is_file():
            return {'ok': False, 'error': f'missing file: {path}'}
        text = path.read_text(errors='replace')
        max_chars = int(args.get('max_chars') or 40000)
        truncated = len(text) > max_chars
        return {'ok': True, 'path': str(path), 'truncated': truncated, 'content': text[:max_chars]}

    if name == 'write_file':
        path = allowlist.resolve_write(
            ctx.repo, ctx.run_dir, ctx.work_dir, ctx.write_roots, str(args['path'])
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(args.get('content') or ''))
        return {'ok': True, 'path': str(path), 'bytes': path.stat().st_size}

    if name == 'list_dir':
        path = allowlist.resolve_read(ctx.repo, ctx.run_dir, ctx.work_dir, str(args['path']))
        if not path.is_dir():
            return {'ok': False, 'error': f'not a directory: {path}'}
        pattern = args.get('glob') or '*'
        entries = sorted(path.glob(pattern))[:200]
        return {
            'ok': True,
            'path': str(path),
            'entries': [
                {'name': e.name, 'is_dir': e.is_dir(), 'size': (e.stat().st_size if e.is_file() else None)}
                for e in entries
            ],
        }

    if name == 'run_cmd':
        raw = args.get('argv') if args.get('argv') is not None else args.get('cmd')
        if raw is None:
            return {'ok': False, 'error': 'run_cmd requires argv or cmd'}
        argv = allowlist.parse_cmd(raw)
        if not allowlist.argv_allowed(argv, ctx.cmd_prefixes, ctx.repo):
            return {'ok': False, 'error': f'command not allowlisted: {argv}'}
        exec_argv = allowlist.materialize_argv(argv)
        timeout = int(args.get('timeout_sec') or ctx.default_timeout)
        t0 = time.time()
        try:
            proc = subprocess.run(
                exec_argv,
                cwd=str(ctx.repo),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                'ok': False,
                'error': f'timeout after {timeout}s',
                'argv': exec_argv,
                'stdout': (exc.stdout or '')[-4000:] if isinstance(exc.stdout, str) else '',
                'stderr': (exc.stderr or '')[-4000:] if isinstance(exc.stderr, str) else '',
            }
        return {
            'ok': proc.returncode == 0,
            'returncode': proc.returncode,
            'argv': exec_argv,
            'elapsed_sec': round(time.time() - t0, 2),
            'stdout': (proc.stdout or '')[-8000:],
            'stderr': (proc.stderr or '')[-8000:],
        }

    return {'ok': False, 'error': f'unknown tool: {name}'}


def run_repair_turn(
    *,
    model: str,
    critique: dict,
    scene: str,
    claimed_paths: list[str],
    ctx: RepairContext,
    max_tool_calls: int,
    timeout_sec: int,
) -> dict[str, Any]:
    findings = critique.get('findings') or []
    user = {
        'scene': scene,
        'claimed_paths': claimed_paths,
        'run_dir': str(ctx.run_dir),
        'workspace': str(ctx.work_dir),
        'iteration_dir': str(ctx.iter_dir),
        'critique_verdict': critique.get('verdict'),
        'critique_summary': critique.get('summary'),
        'findings': findings,
        'uncertainties': critique.get('uncertainties') or [],
        'instruction': (
            'Repair the reconstruction so a subsequent visual critique can accept it. '
            'Inspect evidence, edit under claimed paths / workspace only, re-run allowlisted '
            'assemble/render commands if needed, then submit_done.'
        ),
    }
    return run_tool_loop(
        model=model,
        system=SYSTEM_CONTRACT,
        user=user,
        ctx=ctx,
        max_tool_calls=max_tool_calls,
        timeout_sec=timeout_sec,
        tools=TOOL_SCHEMAS,
        stop_tools=frozenset({'submit_done'}),
    )


def run_tool_loop(
    *,
    model: str,
    system: str,
    user: dict[str, Any],
    ctx: RepairContext,
    max_tool_calls: int,
    timeout_sec: int,
    tools: list[dict[str, Any]] | None = None,
    stop_tools: frozenset[str] | None = None,
) -> dict[str, Any]:
    stop_tools = stop_tools or STOP_TOOLS
    messages: list[dict[str, Any]] = [
        {'role': 'system', 'content': system},
        {'role': 'user', 'content': json.dumps(user, indent=2)},
    ]
    transcript: list[dict[str, Any]] = []
    tool_calls_used = 0
    stop_reason = 'tool_cap'

    while tool_calls_used < max_tool_calls:
        resp = openrouter.chat_completions(
            model=model,
            messages=messages,
            tools=tools or TOOL_SCHEMAS,
            tool_choice='auto',
            timeout=timeout_sec,
        )
        choice = (resp.get('choices') or [{}])[0]
        message = choice.get('message') or {}
        transcript.append({'assistant': message, 'usage': resp.get('usage')})
        messages.append({k: message[k] for k in message if k in ('role', 'content', 'tool_calls')})

        tool_calls = message.get('tool_calls') or []
        if not tool_calls:
            stop_reason = 'no_tool_calls'
            break

        for tc in tool_calls:
            tool_calls_used += 1
            fn = (tc.get('function') or {})
            name = fn.get('name') or ''
            args = _parse_args(tc)
            result = execute_tool(ctx, name, args)
            entry = {'tool': name, 'arguments': args, 'result': result}
            ctx.tool_log.append(entry)
            transcript.append({'tool_result': entry})
            messages.append({
                'role': 'tool',
                'tool_call_id': _tool_call_id(tc),
                'name': name,
                'content': json.dumps(result)[:12000],
            })
            if name in stop_tools:
                stop_reason = name
                break
            if tool_calls_used >= max_tool_calls:
                stop_reason = 'tool_cap'
                break
        if stop_reason != 'tool_cap' and ctx.done_summary is not None:
            break
        if tool_calls_used >= max_tool_calls:
            stop_reason = 'tool_cap'
            break

    return {
        'model': model,
        'stop_reason': stop_reason,
        'tool_calls_used': tool_calls_used,
        'done_summary': ctx.done_summary,
        'done_kind': ctx.done_kind,
        'done_meta': ctx.done_meta,
        'tool_log': ctx.tool_log,
        'transcript': transcript,
    }
