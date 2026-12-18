#!/usr/bin/env python3
"""OpenRouter vision critique for aha3d delivery/evidence images.

Orchestrator owns deterministic pipeline stages. This helper calls
AHA3D_AGENT_MODEL (fallback AHA3D_AGENT_FALLBACK_MODEL) for image critique.
It does not satisfy formal acceptance review_contract (codex_exec_images);
record the JSON as operational critique evidence beside deliveries.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_PROMPT = """You are the aha3d visual reviewer (Kimi/Qwen). Critique the attached
reconstruction images. Focus on: floor contact / penetration, pose plausibility,
actor identity vs fencing source (left=foconi, right=massialas), piste placement,
and anything nonsensical.

Return ONLY JSON with schema_version=1:
{
  "reviewer": "<model id>",
  "verdict": "accepted" | "rejected" | "needs_repair",
  "summary": "<one short paragraph>",
  "findings": [{"id": "...", "severity": "blocking"|"nonblocking", "views": ["..."], "observation": "...", "resolution_needed": "..."}],
  "uncertainties": [{"observation": "...", "impact": "blocking"|"nonblocking"}]
}
Reject or needs_repair if feet emerge from the floor/piste or a body pose is nonsensical.
"""


def encode_image(path: Path) -> dict:
    mime = mimetypes.guess_type(path.name)[0] or 'image/png'
    data = base64.b64encode(path.read_bytes()).decode('ascii')
    return {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{data}'}}


def chat(base: str, key: str, model: str, content: list, timeout: int) -> str:
    body = json.dumps({
        'model': model,
        'messages': [{'role': 'user', 'content': content}],
        'temperature': 0.2,
    }).encode()
    req = urllib.request.Request(
        base.rstrip('/') + '/chat/completions',
        data=body,
        headers={
            'Authorization': f'Bearer {key}',
            'Content-Type': 'application/json',
            'HTTP-Referer': 'https://github.com/KevinXu02/aha-3d',
            'X-Title': 'aha3d-image-review',
        },
        method='POST',
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.load(resp)
    return payload['choices'][0]['message']['content']


def parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith('```'):
        text = text.strip('`')
        if text.startswith('json'):
            text = text[4:]
        text = text.strip()
    start, end = text.find('{'), text.rfind('}')
    if start < 0 or end <= start:
        raise ValueError('Reviewer returned no JSON object')
    return json.loads(text[start:end + 1])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', nargs='+', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--prompt', type=Path, help='Optional extra prompt file')
    p.add_argument('--timeout', type=int, default=180)
    p.add_argument('--labels', nargs='*', help='Optional labels aligned with --images')
    args = p.parse_args()

    base = os.environ.get('OPENAI_BASE_URL') or os.environ.get('CURSOR_OPENAI_BASE_URL')
    key = os.environ.get('OPENAI_API_KEY') or os.environ.get('OPENROUTER_API_KEY')
    primary = os.environ.get('AHA3D_AGENT_MODEL') or os.environ.get('OPENAI_MODEL')
    fallback = os.environ.get('AHA3D_AGENT_FALLBACK_MODEL')
    if not base or not key or not primary:
        raise SystemExit('Source agent_model.local.sh (.env) so OPENAI_BASE_URL, API key, and AHA3D_AGENT_MODEL are set')

    images = [path.resolve() for path in args.images]
    for path in images:
        if not path.is_file():
            raise SystemExit(f'Missing image: {path}')
    labels = list(args.labels) if args.labels else [path.name for path in images]
    if len(labels) != len(images):
        raise SystemExit('--labels count must match --images')

    prompt = DEFAULT_PROMPT
    if args.prompt:
        prompt = args.prompt.read_text() + '\n\n' + prompt
    content = [{'type': 'text', 'text': prompt + '\nImage order:\n' + '\n'.join(f'- {lab}: {path}' for lab, path in zip(labels, images))}]
    for path in images:
        content.append(encode_image(path))

    errors = []
    used = None
    raw = None
    for model in [primary] + ([fallback] if fallback and fallback != primary else []):
        try:
            raw = chat(base, key, model, content, args.timeout)
            used = model
            break
        except Exception as exc:  # noqa: BLE001 - surface provider/model failures to orchestrator
            detail = str(exc)
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    detail = f'HTTP {exc.code}: {exc.read().decode("utf-8", "replace")[:500]}'
                except Exception:  # noqa: BLE001
                    detail = f'HTTP {exc.code}'
            errors.append(f'{model}: {detail}')
    if raw is None:
        raise SystemExit('All reviewer models failed: ' + '; '.join(errors))

    review = parse_json(raw)
    review['image_delivery'] = {
        'method': 'openrouter_chat_completions_images',
        'provider': os.environ.get('AHA3D_AGENT_PROVIDER', 'openrouter'),
        'model': used,
        'fallback_attempted': bool(errors),
        'errors': errors,
        'images': {lab: str(path) for lab, path in zip(labels, images)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(review, indent=2) + '\n')
    print(json.dumps({'status': 'ok', 'out': str(args.out), 'model': used, 'verdict': review.get('verdict')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
