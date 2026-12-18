"""Minimal OpenRouter chat + tool-calling client (stdlib urllib)."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


def api_key() -> str:
    key = os.environ.get('OPENAI_API_KEY') or os.environ.get('OPENROUTER_API_KEY')
    if not key:
        raise RuntimeError('Set OPENROUTER_API_KEY or OPENAI_API_KEY (source agent_model.local.sh)')
    return key


def base_url() -> str:
    base = os.environ.get('OPENAI_BASE_URL') or os.environ.get('CURSOR_OPENAI_BASE_URL') or 'https://openrouter.ai/api/v1'
    return base.rstrip('/').removesuffix('/cursor')


def chat_completions(
    *,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict | None = None,
    temperature: float = 0.2,
    timeout: int = 300,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        'model': model,
        'messages': messages,
        'temperature': temperature,
    }
    if tools:
        body['tools'] = tools
        if tool_choice is not None:
            body['tool_choice'] = tool_choice
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        base_url() + '/chat/completions',
        data=data,
        headers={
            'Authorization': f'Bearer {api_key()}',
            'Content-Type': 'application/json',
            'HTTP-Referer': 'https://github.com/KevinXu02/aha-3d',
            'X-Title': 'aha3d-handsfree',
        },
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode('utf-8', 'replace')[:800]
        raise RuntimeError(f'OpenRouter HTTP {exc.code}: {detail}') from exc
