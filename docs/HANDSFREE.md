# Hands-free OpenRouter repair loop

Operational visual gate + allowlisted DeepSeek tool repairs. **Not** formal
acceptance registration ([WORKFLOW_ACCEPTANCE](WORKFLOW_ACCEPTANCE.md)).

## What it stops on

| Status | Meaning |
| --- | --- |
| `accepted` | Kimi critique `verdict: accepted` — exit 0 |
| `rejected` | Critique `verdict: rejected` — exit 1 |
| `exhausted` | `needs_repair` through `max_iters` — exit 1 |
| `error` | Claim missing, baseline/critique/API failure — exit 2 |

Formal `indoor acceptance` / Gallery selection remains a separate manual or CLI
step after you trust the operational verdict.

## Setup

```bash
source ./agent_model.local.sh   # or copy from agent_model.example.sh
export AHA3D_HANDSFREE=1        # forces Kimi critique + DeepSeek orchestrator defaults
# Optional Blender path for assemble baseline:
source kimodo_blender/env.local.sh   # sets RENDER_BLENDER
```

Env vars:

| Variable | Role | Default (hands-free) |
| --- | --- | --- |
| `AHA3D_ORCHESTRATOR_MODEL` | DeepSeek tool-calling repair | `deepseek/deepseek-v3.2` |
| `AHA3D_AGENT_MODEL` / `AHA3D_AGENT_MODEL_HANDSFREE` | Vision critique | `moonshotai/kimi-k3` |
| `OPENROUTER_API_KEY` / `OPENAI_API_KEY` | OpenRouter auth | from `.env` |
| `RENDER_BLENDER` / `BLENDER_BIN` | Baseline assemble | `blender` |

Claim writable scene paths first (`tools/task_claim.py`). The driver refuses to
start without an active claim covering the config `claimed_paths`.

## Run

```bash
python3 tools/handsfree/run.py \
  --scene fencing \
  --config configs/handsfree.example.json
```

Useful flags:

- `--video /path/to/clip.mp4` — copy/symlink into `references/<scene>/source.mp4`, normalize to 1280x720@30, and run the full-pipeline bootstrap + DeepSeek pipeline phase before critique
- `--skip-pipeline` — skip the pipeline phase even when `--video` or `pipeline.enabled` is set
- `--max-iters N` — override config (default 8)
- `--skip-baseline` — reuse existing delivery stills (smoke / resume)
- `--orchestrator-model` / `--critique-model` — pin OpenRouter ids
- `--run-id` — stable subdirectory name under `runs/<scene>/handsfree/`

Each run writes:

```
runs/<scene>/handsfree/<run_id>/
  config.json
  workspace/
  pipeline/{ingest.json,bootstrap.json,pipeline_result.json,...}
  iterations/NN/{stills/,critique.json,baseline.json,orchestrator.json,...}
  receipt.json
```

## Loop

1. Verify active claim
2. Deterministic baseline (fencing: assemble + overview stills via Blender `-P`)
3. Critique stills with `tools/openrouter_image_review.py` (Kimi)
4. `accepted` / `rejected` → receipt and exit
5. `needs_repair` → DeepSeek tool loop (`read_file`, `write_file`, `list_dir`,
   `run_cmd` allowlist, `submit_done`), then next iteration re-baselines

Allowlisted `run_cmd` prefixes are listed in the config. Denied by default:
`git push`, `sudo`, arbitrary network CLIs, unlisted binaries.

## Smoke

```bash
source ./agent_model.local.sh && export AHA3D_HANDSFREE=1
python3 tools/handsfree/run.py --scene fencing \
  --config configs/handsfree.example.json \
  --max-iters 1 --skip-baseline
```

One critique against existing `deliveries/fencing/stills/overview_*.png`; no
repair turn when `max_iters=1` and the verdict is `needs_repair` (`exhausted`).
