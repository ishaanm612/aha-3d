"""Hands-free full-pipeline phase (video ingest → bootstrap helpers → DeepSeek stage runner)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import helpers
from .orchestrator import RepairContext, TOOL_SCHEMAS, run_tool_loop

PIPELINE_SYSTEM_CONTRACT = """You are the aha3d hands-free pipeline orchestrator (DeepSeek via OpenRouter).
Your job is to take an ingested source video under references/<scene>/ and run or complete the
allowlisted reconstruction stages until delivery stills exist for visual critique.

Hard constraints (AGENTS contract):
- Confirm an active task claim before writes; write only under claimed scene paths or workspace/.
- One GPU job at a time; prefer existing scripts under tools/ and runs/<scene>/_tools/.
- Pi3X geometry is reference material, not the authored room.
- Preserve source materials, requested camera/timing, and existing local data.
- Whole-body translation and yaw/centerline alignment are allowed; do NOT modify joint poses to hide collisions; do NOT run human 6D leg repair / leg IK.
- Any auto-generated review or lifecycle artifact must keep `"handsfree_provisional": true`.
- When delivery stills are ready for critique, call `submit_pipeline_done` with a concise summary.
"""


def pipeline_enabled(cfg: dict[str, Any], *, video_arg: Path | None = None, skip_pipeline: bool = False) -> bool:
    """Return True when the pipeline phase should run before the critique loop."""
    if skip_pipeline:
        return False
    if video_arg is not None:
        return True
    pipe_cfg = cfg.get('pipeline') or {}
    return bool(pipe_cfg.get('enabled', False))


def merge_pipeline_prefixes(
    base_prefixes: list[list[str]],
    cfg: dict[str, Any],
    scene: str,
) -> list[list[str]]:
    """Combine allowlist prefixes with pipeline-specific prefixes without duplicates."""
    pipe_cfg = cfg.get('pipeline') or {}
    extra = list(pipe_cfg.get('cmd_prefixes') or []) + [
        ['python3', 'tools/'],
        ['python3', f'runs/{scene}/_tools/'],
        ['blender', '-b'],
        ['ffmpeg'],
        ['ffprobe'],
        ['python3', 'tools/task_claim.py', 'list'],
    ]
    merged: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for pref in list(base_prefixes) + extra:
        key = tuple(str(x) for x in pref)
        if key not in seen:
            seen.add(key)
            merged.append([str(x) for x in pref])
    return merged


def bootstrap_helpers(
    *,
    repo: Path,
    scene: str,
    cfg: dict[str, Any],
    ingest_info: dict[str, Any] | None,
    run_dir: Path,
    critique_model: str,
) -> dict[str, Any]:
    """Run deterministic bootstrap helpers (keyframes, optional box proposal, provisional lifecycle)."""
    pipe_dir = run_dir / 'pipeline'
    pipe_dir.mkdir(parents=True, exist_ok=True)
    pipe_cfg = cfg.get('pipeline') or {}

    working_video: Path | None = None
    if ingest_info and ingest_info.get('working_video'):
        working_video = Path(ingest_info['working_video'])
    elif pipe_cfg.get('video'):
        cand = Path(pipe_cfg['video'])
        working_video = cand if cand.is_absolute() else (repo / cand)
    else:
        default_ref = repo / 'references' / scene / 'source.mp4'
        if default_ref.is_file():
            working_video = default_ref

    summary: dict[str, Any] = {
        'schema_version': 1,
        'handsfree_provisional': True,
        'scene': scene,
        'working_video': str(working_video) if working_video else None,
        'keyframes': [],
        'lifecycles': {},
        'actor_boxes': None,
    }

    if working_video is None or not working_video.is_file():
        (pipe_dir / 'bootstrap.json').write_text(json.dumps(summary, indent=2) + '\n')
        return summary

    kf_frames = pipe_cfg.get('keyframe_indices')
    kf_stamps = pipe_cfg.get('keyframe_timestamps_sec') or [0.0, 1.0, 2.0]
    try:
        kfs = helpers.extract_keyframes(
            working_video,
            pipe_dir / 'keyframes',
            frames=[int(x) for x in kf_frames] if kf_frames else None,
            timestamps_sec=[float(x) for x in kf_stamps] if not kf_frames else None,
        )
        summary['keyframes'] = [str(p) for p in kfs]
    except Exception as exc:  # noqa: BLE001
        summary['keyframe_error'] = str(exc)
        kfs = []

    actor_ids = list(pipe_cfg.get('actor_ids') or ['actor_1', 'actor_2'])
    for aid in actor_ids:
        lc_out = pipe_dir / f'lifecycle_{aid}.json'
        try:
            lc = helpers.write_provisional_lifecycle(
                video=working_video,
                actor_id=str(aid),
                out=lc_out,
            )
            summary['lifecycles'][str(aid)] = {
                'path': str(lc_out),
                'frames': len(lc.get('time_seconds') or []),
                'handsfree_provisional': True,
            }
        except Exception as exc:  # noqa: BLE001
            summary['lifecycles'][str(aid)] = {'error': str(exc)}

    if bool(pipe_cfg.get('propose_boxes', False)) and kfs:
        boxes_out = pipe_dir / 'actor_boxes.json'
        try:
            boxes = helpers.propose_actor_boxes(
                repo,
                images=kfs[:3],
                out=boxes_out,
                actor_ids=actor_ids,
                critique_model=critique_model,
            )
            summary['actor_boxes'] = {
                'path': str(boxes_out),
                'n_actors': len(boxes.get('actors') or []),
                'handsfree_provisional': True,
            }
        except Exception as exc:  # noqa: BLE001
            summary['actor_boxes_error'] = str(exc)

    (pipe_dir / 'bootstrap.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def run_pipeline_phase(
    *,
    repo: Path,
    scene: str,
    cfg: dict[str, Any],
    run_dir: Path,
    work_dir: Path,
    write_roots: list[Path],
    cmd_prefixes: list[list[str]],
    orch_model: str,
    critique_model: str,
    ingest_info: dict[str, Any] | None = None,
    max_tool_calls: int | None = None,
    timeout_sec: int = 600,
) -> dict[str, Any]:
    """Execute bootstrap helpers + optional DeepSeek pipeline tool loop before critique."""
    pipe_dir = run_dir / 'pipeline'
    pipe_dir.mkdir(parents=True, exist_ok=True)
    pipe_cfg = cfg.get('pipeline') or {}

    stills_rel = (cfg.get('baseline') or {}).get('stills_dir', f'deliveries/{scene}/stills')
    stills_dir = repo / stills_rel
    still_glob = str(cfg.get('still_glob') or 'overview_*.png')

    bootstrap = bootstrap_helpers(
        repo=repo,
        scene=scene,
        cfg=cfg,
        ingest_info=ingest_info,
        run_dir=run_dir,
        critique_model=critique_model,
    )

    if bool(pipe_cfg.get('skip_if_stills_exist', False)) and helpers.stills_ready(stills_dir, still_glob):
        result = {
            'status': 'reused_stills',
            'stills_dir': str(stills_dir),
            'bootstrap': bootstrap,
        }
        (pipe_dir / 'pipeline_result.json').write_text(json.dumps(result, indent=2) + '\n')
        return result

    cap = int(
        max_tool_calls
        if max_tool_calls is not None
        else pipe_cfg.get('max_tool_calls', cfg.get('max_tool_calls_per_iter', 24))
    )
    if cap <= 0 or pipe_cfg.get('mode') == 'bootstrap_only':
        result = {
            'status': 'bootstrap_only',
            'stills_dir': str(stills_dir),
            'bootstrap': bootstrap,
        }
        (pipe_dir / 'pipeline_result.json').write_text(json.dumps(result, indent=2) + '\n')
        return result

    merged_prefixes = merge_pipeline_prefixes(cmd_prefixes, cfg, scene)
    ctx = RepairContext(
        repo=repo,
        run_dir=run_dir,
        work_dir=work_dir,
        iter_dir=pipe_dir,
        write_roots=write_roots,
        cmd_prefixes=merged_prefixes,
        default_timeout=timeout_sec,
    )
    user_payload = {
        'scene': scene,
        'run_dir': str(run_dir),
        'workspace': str(work_dir),
        'pipeline_dir': str(pipe_dir),
        'ingest': ingest_info,
        'bootstrap': bootstrap,
        'stages': pipe_cfg.get('stages') or helpers.default_pipeline_stages(),
        'target_stills_dir': str(stills_dir),
        'instruction': (
            'Run or verify the scene pipeline stages using allowlisted commands until '
            'delivery stills exist under target_stills_dir, then call submit_pipeline_done.'
        ),
    }
    loop_out = run_tool_loop(
        model=orch_model,
        system=PIPELINE_SYSTEM_CONTRACT,
        user=user_payload,
        ctx=ctx,
        max_tool_calls=cap,
        timeout_sec=timeout_sec,
        tools=TOOL_SCHEMAS,
        stop_tools=frozenset({'submit_pipeline_done', 'submit_done'}),
    )
    (pipe_dir / 'orchestrator.json').write_text(
        json.dumps(
            {
                'model': loop_out['model'],
                'stop_reason': loop_out['stop_reason'],
                'tool_calls_used': loop_out['tool_calls_used'],
                'done_summary': loop_out['done_summary'],
                'done_meta': loop_out['done_meta'],
            },
            indent=2,
        )
        + '\n'
    )
    (pipe_dir / 'tool_log.json').write_text(json.dumps({'tool_log': loop_out['tool_log']}, indent=2) + '\n')
    (pipe_dir / 'transcript.json').write_text(json.dumps({'transcript': loop_out['transcript']}, indent=2) + '\n')

    result = {
        'status': 'completed' if loop_out['stop_reason'] in ('submit_pipeline_done', 'submit_done') else loop_out['stop_reason'],
        'model': loop_out['model'],
        'stop_reason': loop_out['stop_reason'],
        'tool_calls_used': loop_out['tool_calls_used'],
        'done_summary': loop_out['done_summary'],
        'bootstrap': bootstrap,
    }
    (pipe_dir / 'pipeline_result.json').write_text(json.dumps(result, indent=2) + '\n')
    return result
