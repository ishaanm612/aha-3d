"""Deterministic helpers for provisional pipeline artifacts (keyframes, boxes, lifecycle)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .ingest import file_sha256, probe_video


BOX_PROMPT = """You are proposing SAM3 prompt boxes for aha3d hands-free reconstruction.
Look at the keyframe image(s). Return ONLY JSON:
{
  "schema_version": 1,
  "handsfree_provisional": true,
  "actors": [
    {"id": "<short_id>", "box": [x0, y0, x1, y1], "prompt_frame": <int>, "note": "<why>"}
  ],
  "summary": "<one sentence>"
}
Boxes are XYXY in pixel coordinates of the 1280x720 raster. Prefer one box per visible person.
If actor ids are provided in the user text, use those ids.
"""


def extract_keyframes(
    video: Path,
    out_dir: Path,
    *,
    frames: list[int] | None = None,
    timestamps_sec: list[float] | None = None,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    if frames:
        for fi in frames:
            out = out_dir / f'frame_{fi:06d}.png'
            cmd = [
                'ffmpeg', '-y', '-i', str(video),
                '-vf', f"select=eq(n\\,{fi})",
                '-vsync', 'vfr', '-frames:v', '1',
                str(out),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not out.is_file():
                raise RuntimeError(f'keyframe extract failed frame={fi}: {proc.stderr[-800:]}')
            paths.append(out)
        return paths
    stamps = timestamps_sec or [0.0, 1.0, 2.0]
    for i, t in enumerate(stamps):
        out = out_dir / f'key_{i:02d}_{t:.2f}s.png'
        cmd = [
            'ffmpeg', '-y', '-ss', str(t), '-i', str(video),
            '-frames:v', '1', str(out),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out.is_file():
            raise RuntimeError(f'keyframe extract failed t={t}: {proc.stderr[-800:]}')
        paths.append(out)
    return paths


def propose_actor_boxes(
    repo: Path,
    *,
    images: list[Path],
    out: Path,
    actor_ids: list[str] | None = None,
    critique_model: str | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    """Call openrouter_image_review-style vision with a box-JSON prompt."""
    env = os.environ.copy()
    model = critique_model or env.get('AHA3D_AGENT_MODEL') or 'moonshotai/kimi-k3'
    env['AHA3D_AGENT_MODEL'] = model
    prompt_file = out.parent / 'box_prompt.txt'
    extra = ''
    if actor_ids:
        extra = 'Use these actor ids in order left-to-right if possible: ' + ', '.join(actor_ids)
    prompt_file.write_text(BOX_PROMPT + '\n' + extra + '\n')
    cmd = [
        sys.executable,
        str(repo / 'tools/openrouter_image_review.py'),
        '--images', *[str(p) for p in images],
        '--out', str(out),
        '--prompt', str(prompt_file),
        '--timeout', str(timeout),
        '--labels', *[p.name for p in images],
    ]
    proc = subprocess.run(cmd, cwd=str(repo), env=env, capture_output=True, text=True, check=False)
    log = out.parent / 'box_proposal.log'
    log.write_text(f'cmd={cmd}\nrc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}\n')
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError(f'box proposal failed; see {log}')
    data = json.loads(out.read_text())
    # openrouter_image_review wraps reviewer JSON; accept either nested or top-level actors.
    if 'actors' not in data and isinstance(data.get('findings'), list):
        # Model may have followed critique schema; fail clearly.
        raise RuntimeError(f'box proposal returned critique schema without actors; see {out}')
    data['handsfree_provisional'] = True
    data['image_delivery'] = data.get('image_delivery') or {}
    out.write_text(json.dumps(data, indent=2) + '\n')
    return data


def video_time_seconds(probe: dict[str, Any], *, fps: float = 30.0) -> list[float]:
    duration = float(probe.get('duration') or 0)
    if duration <= 0:
        # Fallback: assume short clip
        n = 30
    else:
        n = max(1, int(round(duration * fps)))
    return [i / fps for i in range(n)]


def write_provisional_lifecycle(
    *,
    video: Path,
    actor_id: str,
    out: Path,
    terminal_exit_frame: int | None = None,
    evidence_frames: list[int] | None = None,
    reviewer: str = 'handsfree-orchestrator',
    reason: str = 'Provisional full-clip active lifecycle for hands-free bootstrap; not source-reviewed exit truth.',
) -> dict[str, Any]:
    probe = probe_video(video)
    width = int(probe.get('width') or 1280)
    height = int(probe.get('height') or 720)
    fps = float(probe.get('fps') or 30.0) or 30.0
    times = video_time_seconds(probe, fps=fps)
    if evidence_frames is None:
        evidence_frames = [0, max(0, len(times) // 2), max(0, len(times) - 1)]
    payload = {
        'schema_version': 1,
        'handsfree_provisional': True,
        'source_video_sha256': file_sha256(video),
        'actor_id': actor_id,
        'time_seconds': times,
        'image_size': [width, height],
        'terminal_exit_frame': terminal_exit_frame,
        'reviewer': reviewer,
        'reason': reason,
        'evidence_frames': evidence_frames,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + '\n')
    return payload


def default_pipeline_stages() -> list[str]:
    return [
        'normalize_video',
        'extract_keyframes',
        'propose_actor_boxes',
        'pi3x_reconstruct',
        'scene_ground',
        'author_room_blender',
        'write_provisional_lifecycle',
        'world_pipeline_prepare',
        'human_experiments_execute',
        'assemble_stills',
        'submit_pipeline_done',
    ]


def stills_ready(stills_dir: Path, glob_pat: str = 'overview_*.png') -> bool:
    if not stills_dir.is_dir():
        return False
    return any(stills_dir.glob(glob_pat))
