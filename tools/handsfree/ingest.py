"""Place and optionally normalize a source video under references/<scene>/."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


def file_sha256(path: Path, *, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def probe_video(path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            'ffprobe', '-v', 'error',
            '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height,r_frame_rate,avg_frame_rate',
            '-show_entries', 'format=duration',
            '-of', 'json',
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {'error': proc.stderr[-1000:], 'returncode': proc.returncode}
    data = json.loads(proc.stdout or '{}')
    streams = data.get('streams') or [{}]
    s0 = streams[0] if streams else {}
    rate = s0.get('avg_frame_rate') or s0.get('r_frame_rate') or '0/1'
    try:
        num, den = rate.split('/')
        fps = float(num) / float(den) if float(den) else 0.0
    except Exception:  # noqa: BLE001
        fps = 0.0
    return {
        'width': int(s0.get('width') or 0),
        'height': int(s0.get('height') or 0),
        'fps': fps,
        'duration': float((data.get('format') or {}).get('duration') or 0),
        'raw': data,
    }


def needs_normalize(probe: dict[str, Any], *, width: int = 1280, height: int = 720, fps: float = 30.0) -> bool:
    if probe.get('error'):
        return True
    return not (
        int(probe.get('width') or 0) == width
        and int(probe.get('height') or 0) == height
        and abs(float(probe.get('fps') or 0) - fps) < 0.05
    )


def place_video(
    *,
    repo: Path,
    scene: str,
    video: Path,
    dest_name: str = 'source.mp4',
    normalize: bool = True,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Copy or symlink video into references/<scene>/; optionally normalize to 1280x720@30."""
    video = video.expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f'--video not found: {video}')

    ref_dir = repo / 'references' / scene
    ref_dir.mkdir(parents=True, exist_ok=True)
    dest = ref_dir / dest_name
    refs_root = (repo / 'references').resolve()

    action = 'reuse'
    if dest.exists() and dest.resolve() == video.resolve():
        action = 'already_at_dest'
    elif dest.exists() and file_sha256(dest) == file_sha256(video):
        action = 'already_same_hash'
    else:
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        try:
            video.relative_to(refs_root)
            dest.symlink_to(video)
            action = 'symlink'
        except ValueError:
            shutil.copy2(video, dest)
            action = 'copy'

    probe = probe_video(dest)
    normalized_path = None
    normalize_cmd = None
    if normalize:
        norm_name = dest.stem + '_1280x720_30.mp4'
        # If dest already looks normalized, keep it as the working source.
        if not needs_normalize(probe):
            normalized_path = dest
        else:
            out = ref_dir / norm_name
            proc = None
            for enc in ('libx264', 'libopenh264', 'mpeg4'):
                normalize_cmd = [
                    'ffmpeg', '-y', '-i', str(dest),
                    '-vf', 'scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2',
                    '-r', '30',
                    '-c:v', enc, '-pix_fmt', 'yuv420p',
                    '-an',
                    str(out),
                ]
                proc = subprocess.run(normalize_cmd, capture_output=True, text=True, check=False)
                if proc.returncode == 0 and out.is_file():
                    break
            if proc is None or proc.returncode != 0:
                raise RuntimeError(f'ffmpeg normalize failed: {(proc.stderr if proc else "")[-2000:]}')
            normalized_path = out
            probe = probe_video(out)

    result = {
        'schema_version': 1,
        'scene': scene,
        'source_input': str(video),
        'source_sha256': file_sha256(video),
        'placed': str(dest),
        'placed_sha256': file_sha256(dest),
        'place_action': action,
        'normalize': bool(normalize),
        'normalize_cmd': normalize_cmd,
        'working_video': str(normalized_path or dest),
        'working_sha256': file_sha256(normalized_path or dest),
        'probe': {k: probe[k] for k in ('width', 'height', 'fps', 'duration') if k in probe},
        'handsfree_provisional': False,
    }
    if run_dir is not None:
        pipe = run_dir / 'pipeline'
        pipe.mkdir(parents=True, exist_ok=True)
        (pipe / 'ingest.json').write_text(json.dumps(result, indent=2) + '\n')
    return result
