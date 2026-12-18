#!/usr/bin/env python3
"""Hands-free OpenRouter repair loop: baseline stills → Kimi critique → DeepSeek tools.

Stops on operational critique verdict accepted|rejected, or max_iters / error.
Does NOT register formal WORKFLOW_ACCEPTANCE; that stays a separate step.

Usage:
  source ./agent_model.local.sh
  export AHA3D_HANDSFREE=1
  # optional: source kimodo_blender/env.local.sh  # RENDER_BLENDER
  python3 tools/handsfree/run.py --scene fencing --config configs/handsfree.example.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from handsfree import allowlist, ingest, pipeline  # noqa: E402
from handsfree.orchestrator import RepairContext, run_repair_turn  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def run_id() -> str:
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')


def load_config(path: Path) -> dict[str, Any]:
    cfg = json.loads(path.read_text())
    if int(cfg.get('schema_version') or 0) != 1:
        raise SystemExit(f'unsupported handsfree schema_version in {path}')
    return cfg


def ensure_claim(repo: Path, scene: str, claimed_paths: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, str(repo / 'tools/task_claim.py'), 'list', '--compact'],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(f'task_claim list failed: {proc.stderr or proc.stdout}')
    claims = json.loads(proc.stdout or '[]')
    wanted = {str(Path(p)) for p in claimed_paths}
    for claim in claims:
        if claim.get('status') != 'active':
            continue
        if claim.get('scene') and claim.get('scene') != scene:
            continue
        have = {str(Path(p)) for p in (claim.get('paths') or [])}
        if wanted.issubset(have) or (not wanted and claim.get('scene') == scene):
            return claim
        # Accept claim that covers the scene delivery/runs trees even if list differs slightly.
        if claim.get('scene') == scene and have.intersection(wanted):
            missing = wanted - have
            if missing:
                raise SystemExit(
                    f'active claim for scene={scene} missing paths: {sorted(missing)}; have={sorted(have)}'
                )
            return claim
    raise SystemExit(
        f'no active task_claim covering scene={scene} paths={claimed_paths}; '
        'claim before hands-free writes'
    )


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + '\n')


def select_stills(stills_dir: Path, frames: list[int], glob_pat: str) -> list[Path]:
    if not stills_dir.is_dir():
        raise FileNotFoundError(f'stills dir missing: {stills_dir}')
    chosen: list[Path] = []
    for frame in frames:
        candidates = [
            stills_dir / f'overview_{frame:04d}.png',
            stills_dir / f'frame_{frame:04d}.png',
            stills_dir / f'source_{frame:04d}.png',
        ]
        hit = next((p for p in candidates if p.is_file()), None)
        if hit is not None:
            chosen.append(hit)
    if chosen:
        return chosen
    # Fall back to glob order.
    matches = sorted(stills_dir.glob(glob_pat))
    if not matches:
        raise FileNotFoundError(f'no stills matching {glob_pat} under {stills_dir}')
    return matches[: max(1, len(frames) or 5)]


def run_baseline(repo: Path, cfg: dict, iter_dir: Path) -> dict[str, Any]:
    baseline = cfg.get('baseline') or {}
    kind = baseline.get('kind') or 'fencing_assemble_stills'
    if kind != 'fencing_assemble_stills':
        raise SystemExit(f'unsupported baseline.kind: {kind}')

    blender = allowlist.blender_bin()
    script = repo / baseline['assemble_script']
    room = repo / baseline['room']
    foconi = repo / baseline['foconi']
    massialas = repo / baseline['massialas']
    out_blend = repo / baseline['out_blend']
    stills_dir = repo / baseline['stills_dir']
    cameras = repo / baseline.get('cameras', 'runs/fencing/room/room_cameras.npz')
    for path in (script, room, foconi, massialas, cameras):
        if not path.exists():
            raise FileNotFoundError(f'baseline input missing: {path}')

    argv = [
        blender, '-b',
        '--python-exit-code', '1',
        '-P', str(script),
        '--',
        str(room), str(foconi), str(massialas), str(out_blend), str(stills_dir), str(cameras),
    ]
    log_path = iter_dir / 'baseline.log'
    t0 = time.time()
    proc = subprocess.run(argv, cwd=str(repo), capture_output=True, text=True, check=False)
    log_path.write_text(
        f'argv: {argv}\nreturncode: {proc.returncode}\n\nSTDOUT:\n{proc.stdout}\n\nSTDERR:\n{proc.stderr}\n'
    )
    if proc.returncode != 0:
        raise RuntimeError(f'baseline assemble failed rc={proc.returncode}; see {log_path}')
    return {
        'kind': kind,
        'argv': argv,
        'elapsed_sec': round(time.time() - t0, 2),
        'out_blend': str(out_blend),
        'stills_dir': str(stills_dir),
        'log': str(log_path),
    }


def run_critique(
    repo: Path,
    *,
    images: list[Path],
    out: Path,
    critique_model: str,
    prompt_path: Path | None,
    timeout: int,
) -> dict[str, Any]:
    # Force Kimi (or configured critique model) for this subprocess.
    env = os.environ.copy()
    env['AHA3D_AGENT_MODEL'] = critique_model
    # Avoid falling back to a different primary mid-critique unless needed.
    if not env.get('AHA3D_AGENT_FALLBACK_MODEL'):
        env['AHA3D_AGENT_FALLBACK_MODEL'] = critique_model

    cmd = [
        sys.executable,
        str(repo / 'tools/openrouter_image_review.py'),
        '--images', *[str(p) for p in images],
        '--out', str(out),
        '--timeout', str(timeout),
        '--labels', *[p.name for p in images],
    ]
    if prompt_path is not None:
        cmd.extend(['--prompt', str(prompt_path)])
    proc = subprocess.run(cmd, cwd=str(repo), env=env, capture_output=True, text=True, check=False)
    (out.parent / 'critique_invoke.log').write_text(
        f'cmd: {cmd}\nmodel: {critique_model}\nrc: {proc.returncode}\n\nSTDOUT:\n{proc.stdout}\n\nSTDERR:\n{proc.stderr}\n'
    )
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError(f'critique failed rc={proc.returncode}; see {out.parent / "critique_invoke.log"}')
    return json.loads(out.read_text())


def copy_stills(images: list[Path], dest_dir: Path) -> list[str]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for src in images:
        dst = dest_dir / src.name
        shutil.copy2(src, dst)
        copied.append(str(dst))
    return copied


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/handsfree.example.json')
    p.add_argument('--scene', type=str, default=None, help='Override config scene id')
    p.add_argument('--video', type=Path, default=None, help='Source video to ingest into references/<scene>/')
    p.add_argument('--no-normalize-video', action='store_true', help='Skip 1280x720@30 ffmpeg normalization on ingest')
    p.add_argument('--skip-pipeline', action='store_true', help='Skip full-pipeline bootstrap/orchestrator phase')
    p.add_argument('--max-iters', type=int, default=None)
    p.add_argument('--skip-baseline', action='store_true', help='Reuse existing stills (smoke / resume)')
    p.add_argument('--run-id', type=str, default=None)
    p.add_argument('--orchestrator-model', type=str, default=None)
    p.add_argument('--critique-model', type=str, default=None)
    args = p.parse_args()

    cfg = load_config(args.config.resolve() if args.config.is_absolute() else (ROOT / args.config))
    scene = args.scene or cfg['scene']
    claimed_paths = list(cfg.get('claimed_paths') or [f'deliveries/{scene}', f'runs/{scene}', f'scenes/{scene}'])
    max_iters = int(args.max_iters if args.max_iters is not None else cfg.get('max_iters', 8))
    max_tools = int(cfg.get('max_tool_calls_per_iter', 24))
    timeout_sec = int(cfg.get('timeout_sec', 600))
    skip_baseline = bool(args.skip_baseline or cfg.get('skip_baseline'))

    orch_model = (
        args.orchestrator_model
        or os.environ.get('AHA3D_ORCHESTRATOR_MODEL')
        or cfg.get('orchestrator_model')
        or 'deepseek/deepseek-v3.2'
    )
    critique_model = (
        args.critique_model
        or os.environ.get('AHA3D_AGENT_MODEL')
        or cfg.get('critique_model')
        or 'moonshotai/kimi-k3'
    )
    # Hands-free mode prefers Kimi for critique even if shell default is Qwen.
    if os.environ.get('AHA3D_HANDSFREE') == '1':
        critique_model = (
            args.critique_model
            or os.environ.get('AHA3D_AGENT_MODEL_HANDSFREE')
            or cfg.get('critique_model')
            or 'moonshotai/kimi-k3'
        )

    claim = ensure_claim(ROOT, scene, claimed_paths)
    rid = args.run_id or run_id()
    run_dir = ROOT / 'runs' / scene / 'handsfree' / rid
    work_dir = run_dir / 'workspace'
    work_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'iterations').mkdir(parents=True, exist_ok=True)

    frozen = {
        **cfg,
        'scene': scene,
        'run_id': rid,
        'created_at': utc_now(),
        'claim': {'task_id': claim.get('task_id'), 'owner': claim.get('owner'), 'paths': claim.get('paths')},
        'models': {'orchestrator': orch_model, 'critique': critique_model},
        'cli': {
            'max_iters': max_iters,
            'skip_baseline': skip_baseline,
            'skip_pipeline': bool(args.skip_pipeline),
            'video': str(args.video) if args.video else None,
            'config': str(args.config),
        },
        'blender': allowlist.blender_bin(),
    }
    write_json(run_dir / 'config.json', frozen)

    write_roots = [ROOT / r for r in (cfg.get('allowlist') or {}).get('write_roots', claimed_paths)]
    write_roots.append(work_dir)
    cmd_prefixes = (cfg.get('allowlist') or {}).get('cmd_prefixes') or [
        ['python3', 'tools/'],
        ['blender', '-b'],
        ['ffmpeg'],
        ['ffprobe'],
        ['python3', 'tools/task_claim.py', 'list'],
    ]
    cmd_prefixes = pipeline.merge_pipeline_prefixes(cmd_prefixes, cfg, scene)
    prompt_path = None
    if cfg.get('critique_prompt'):
        prompt_path = ROOT / cfg['critique_prompt']

    receipt: dict[str, Any] = {
        'schema_version': 1,
        'scene': scene,
        'run_id': rid,
        'run_dir': str(run_dir),
        'started_at': utc_now(),
        'status': 'running',
        'models': frozen['models'],
        'ingest': None,
        'pipeline': None,
        'iterations': [],
    }

    try:
        ingest_info: dict[str, Any] | None = None
        if args.video is not None:
            ingest_info = ingest.place_video(
                repo=ROOT,
                scene=scene,
                video=args.video,
                normalize=not args.no_normalize_video,
                run_dir=run_dir,
            )
            receipt['ingest'] = ingest_info
            write_json(run_dir / 'receipt.json', {**receipt, 'updated_at': utc_now()})

        if pipeline.pipeline_enabled(cfg, video_arg=args.video, skip_pipeline=bool(args.skip_pipeline)):
            pipe_res = pipeline.run_pipeline_phase(
                repo=ROOT,
                scene=scene,
                cfg=cfg,
                run_dir=run_dir,
                work_dir=work_dir,
                write_roots=write_roots,
                cmd_prefixes=cmd_prefixes,
                orch_model=orch_model,
                critique_model=critique_model,
                ingest_info=ingest_info,
                timeout_sec=timeout_sec,
            )
            receipt['pipeline'] = pipe_res
            write_json(run_dir / 'receipt.json', {**receipt, 'updated_at': utc_now()})

        for i in range(1, max_iters + 1):
            iter_dir = run_dir / 'iterations' / f'{i:02d}'
            iter_dir.mkdir(parents=True, exist_ok=True)
            iter_rec: dict[str, Any] = {'iter': i, 'dir': str(iter_dir)}

            if skip_baseline and i == 1:
                baseline_meta = {'kind': 'skipped', 'reason': 'skip_baseline'}
            else:
                baseline_meta = run_baseline(ROOT, cfg, iter_dir)
            write_json(iter_dir / 'baseline.json', baseline_meta)
            iter_rec['baseline'] = baseline_meta

            stills_dir = ROOT / (cfg.get('baseline') or {}).get('stills_dir', f'deliveries/{scene}/stills')
            images = select_stills(
                stills_dir,
                list(cfg.get('still_frames') or [1, 199, 398, 596, 794]),
                str(cfg.get('still_glob') or 'overview_*.png'),
            )
            copied = copy_stills(images, iter_dir / 'stills')
            iter_rec['stills'] = copied

            critique_path = iter_dir / 'critique.json'
            critique = run_critique(
                ROOT,
                images=images,
                out=critique_path,
                critique_model=critique_model,
                prompt_path=prompt_path,
                timeout=min(timeout_sec, 300),
            )
            verdict = str(critique.get('verdict') or '').lower().strip()
            iter_rec['verdict'] = verdict
            iter_rec['critique_summary'] = critique.get('summary')
            receipt['iterations'].append(iter_rec)
            write_json(run_dir / 'receipt.json', {**receipt, 'status': 'running', 'updated_at': utc_now()})

            if verdict == 'accepted':
                receipt.update(status='accepted', finished_at=utc_now(), exit_code=0)
                write_json(run_dir / 'receipt.json', receipt)
                print(json.dumps({'status': 'accepted', 'run_dir': str(run_dir), 'iter': i}, indent=2))
                return 0
            if verdict == 'rejected':
                receipt.update(status='rejected', finished_at=utc_now(), exit_code=1)
                write_json(run_dir / 'receipt.json', receipt)
                print(json.dumps({'status': 'rejected', 'run_dir': str(run_dir), 'iter': i}, indent=2))
                return 1
            if verdict != 'needs_repair':
                raise RuntimeError(f'unexpected critique verdict: {verdict!r}')

            if i >= max_iters:
                receipt.update(status='exhausted', finished_at=utc_now(), exit_code=1)
                write_json(run_dir / 'receipt.json', receipt)
                print(json.dumps({'status': 'exhausted', 'run_dir': str(run_dir), 'iter': i}, indent=2))
                return 1

            # Repair turn with DeepSeek tool loop; driver will re-baseline + critique next iter.
            ctx = RepairContext(
                repo=ROOT,
                run_dir=run_dir,
                work_dir=work_dir,
                iter_dir=iter_dir,
                write_roots=write_roots,
                cmd_prefixes=cmd_prefixes,
                default_timeout=timeout_sec,
            )
            notes = iter_dir / 'notes.md'
            notes.write_text(
                f'# Iteration {i} repair notes\n\nCritique: {critique.get("summary")}\n\n'
                f'Findings:\n```json\n{json.dumps(critique.get("findings") or [], indent=2)}\n```\n'
            )
            repair = run_repair_turn(
                model=orch_model,
                critique=critique,
                scene=scene,
                claimed_paths=claimed_paths,
                ctx=ctx,
                max_tool_calls=max_tools,
                timeout_sec=timeout_sec,
            )
            write_json(iter_dir / 'orchestrator.json', {
                'model': repair['model'],
                'stop_reason': repair['stop_reason'],
                'tool_calls_used': repair['tool_calls_used'],
                'done_summary': repair['done_summary'],
            })
            write_json(iter_dir / 'tool_log.json', {'tool_log': repair['tool_log']})
            write_json(iter_dir / 'transcript.json', {'transcript': repair['transcript']})
            iter_rec['repair'] = {
                'stop_reason': repair['stop_reason'],
                'tool_calls_used': repair['tool_calls_used'],
                'done_summary': repair['done_summary'],
            }
            # After first iter, always re-run baseline so critique sees repairs.
            skip_baseline = False

        receipt.update(status='exhausted', finished_at=utc_now(), exit_code=1)
        write_json(run_dir / 'receipt.json', receipt)
        print(json.dumps({'status': 'exhausted', 'run_dir': str(run_dir)}, indent=2))
        return 1

    except Exception as exc:  # noqa: BLE001 - top-level receipt
        receipt.update(status='error', error=str(exc), finished_at=utc_now(), exit_code=2)
        write_json(run_dir / 'receipt.json', receipt)
        print(json.dumps({'status': 'error', 'run_dir': str(run_dir), 'error': str(exc)}, indent=2))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
