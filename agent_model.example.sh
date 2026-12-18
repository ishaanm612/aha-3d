#!/usr/bin/env bash
# Copy to agent_model.local.sh (gitignored) and source after checkout:
#   source ./agent_model.local.sh
# Orchestrator (Cursor or hands-free DeepSeek) runs deterministic pipeline tools.
# AHA3D_AGENT_MODEL / FALLBACK handle image critique via OpenRouter.
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ -f "$ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env"
  set +a
fi
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://openrouter.ai/api/v1}"
export CURSOR_OPENAI_BASE_URL="${CURSOR_OPENAI_BASE_URL:-https://openrouter.ai/api/v1/cursor}"

# Hands-free OpenRouter loop (tools/handsfree/run.py):
#   AHA3D_ORCHESTRATOR_MODEL — DeepSeek tool-calling repair agent
#   AHA3D_AGENT_MODEL — Kimi vision critique (set to Kimi when hands-free is on)
export AHA3D_ORCHESTRATOR_MODEL="${AHA3D_ORCHESTRATOR_MODEL:-deepseek/deepseek-v3.2}"
export OPENAI_MODEL="${OPENAI_MODEL:-qwen/qwen3.8-flash}"
export AHA3D_AGENT_MODEL="${AHA3D_AGENT_MODEL:-qwen/qwen3.8-flash}"
export AHA3D_AGENT_FALLBACK_MODEL="${AHA3D_AGENT_FALLBACK_MODEL:-moonshotai/kimi-k3}"
export AHA3D_AGENT_PROVIDER="${AHA3D_AGENT_PROVIDER:-openrouter}"

# Optional Blender binary for baseline assemble/stills (also accepts RENDER_BLENDER).
# export BLENDER_BIN="${BLENDER_BIN:-blender}"

if [[ -n "${OPENROUTER_API_KEY:-}" && -z "${OPENAI_API_KEY:-}" ]]; then
  export OPENAI_API_KEY="$OPENROUTER_API_KEY"
fi

# Hands-free critique mode (source after the defaults above when running the loop):
#   export AHA3D_HANDSFREE=1
#   export AHA3D_AGENT_MODEL=moonshotai/kimi-k3
if [[ "${AHA3D_HANDSFREE:-0}" == "1" ]]; then
  export AHA3D_AGENT_MODEL="${AHA3D_AGENT_MODEL_HANDSFREE:-moonshotai/kimi-k3}"
  export AHA3D_ORCHESTRATOR_MODEL="${AHA3D_ORCHESTRATOR_MODEL:-deepseek/deepseek-v3.2}"
fi
