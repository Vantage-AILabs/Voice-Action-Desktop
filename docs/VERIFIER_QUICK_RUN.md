# V3.3 quick run — read-only actual repository integration

## Fast validation

```bash
python -m unittest discover -s tests/integration -p 'test_v33*.py' -v
python -m unittest discover -s tests/integration -p 'test_v32_policy.py' -v
```

Tests use controlled fixtures or fake models; success is **not** equivalent to real Qwen or speech accuracy.

## Required real artifacts

- `--base-verifier-dir`: extracted role-blend checkpoint containing `model.safetensors`, `tokenizer/`, `encoder_config/`
- `--v31-overlay`: V3.1 `task_head_overlay.safetensors`, whose SHA256 is `7d757eed618dd7c6cbd603b0fb16dfe33e2a9ae492f30f07ce1659eba5f8cbf0`
- `--v31-calibration`: V3.1 `calibration_v3_1.json`, *synthetic-profile only*
- `--registry`: JSON registry snapshot with `workspace_version` and `entities`
- `--qwen-adapter-dir`: **actual** released Qwen 4B LoRA adapter directory. GPU and download access for the Qwen3-4B base are needed.

```bash
python scripts/run_project_v33.py \
  --project-root . \
  --registry examples/verifier_v33/registry.json \
  --base-verifier-dir /path/to/verifier-role-blend-a050-d8470acf \
  --v31-overlay /path/to/v3_1/task_head_overlay.safetensors \
  --v31-calibration research/verifier/reports/v3_1/calibration.json \
  --qwen-adapter-dir /path/to/extracted-qwen4b-lora-adapter \
  --input-text 'Open Notepad' \
  --output-json ./v33_real_qwen_observation.json
```

If the Qwen adapter is omitted, the pipeline correctly reports NLU unavailable; do not present this as a Qwen E2E success. Example registry is a fixture: choose an approved snapshot for your target, do not infer real Windows filesystem existence. `--virtual-inventory-json examples/verifier_v33/virtual_inventory.json` is allowed **only for explicitly synthetic tests**.

## Outputs and success gates

Inspect `nlu_result.backend`, `action_proposal`, `resolver_evidence`, `verifier_result.{q_sem,q_task,status}`, `decision`, `research_v33`, and `execution_authorized`. The task score can be null when no independent OS evidence exists. This is intentional.

All observations are `review`, `blocked` or `unsupported`; `research_v33` is *not* an execution token. Real full voice-to-action is incomplete until actual Qwen+ASR, OS preflight, policy and independent evaluation pass.
