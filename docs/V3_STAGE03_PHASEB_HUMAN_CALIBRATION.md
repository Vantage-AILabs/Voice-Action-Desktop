# V3 Stage 03 — Phase B: human-domain evidence + offline calibration

**Status: tools implemented and unit-tested; real human collection and Windows-calibration results pending.**

This is **not** a replacement for R2 or a continuation of failed R3/R3.1/R3.2 FIND_FILE retraining. The R2 encoder, Q_sem/Q_task weights, the current Windows confirmation process and release flags remain unchanged. These tools run only on the user's local Windows machine and local, gitignored experiment artifacts. They never issue `execute()`, never auto-confirm, and never turn a model's own text into a human label.

## Why Phase B cannot reuse 640 positive synthetic records

Stage02 read-only has only artificial examples, 200 scored positives per backend and no independently verified negative task labels. The Stage03 pilot audited one Qwen OPEN_APP success and no T36 cases. This cannot establish risk/coverage or choose release thresholds. Phase B collects *authored* (not templated) commands, asks a person to independently judge the proposal and grounds any task result separately. For Q_task, a rejected/skipped/no-action observation is **UNKNOWN**, not FALSE; a task-negative must be an executed Windows operation with independently verified failed postcondition. The initial collection mode does **not** execute anything, so its Q_task labels must stay NULL even if neural Q_task scores exist. FIND_FILE, NO_ACTION and OOS remain neural Q_task NULL.

## PowerShell 5.1: get started (repo root)

Switch to the Phase B branch in GitHub Desktop, Fetch origin, keep old models configured and leave the Stage02 workspaces untouched.

```powershell
$python = "$env:LOCALAPPDATA\VoiceActionAssistant\runtime\Scripts\python.exe"
$scratch = (& $python -m scripts.v3_stage03_human_collect init-scratch | ConvertFrom-Json).scratch
$evidence = 'artifacts/local/v3/stage03/human-evidence-v1'
Write-Host "Safe temporary fixture: $scratch"

# Load Qwen and the locked R2 verifier ONCE; prompts repeat until family ID EXIT.
& $python -m scripts.v3_stage03_human_collect session `
  --backend qwen --scratch $scratch --out $evidence

# Later: independently review the SAME goal family using T36. Use the SAME
# family ID so its fixed split is identical, but enter the human text yourself.
& $python -m scripts.v3_stage03_human_collect session `
  --backend t36 --scratch $scratch --out $evidence
```

At every interactive prompt:

1. Choose a **stable, descriptive family ID** for a related command family (e.g., `my-report-copy-01`). Related paraphrases must reuse the **same family**. A deterministic SHA-256 assignment chooses `temperature_calibration` (50%), `policy_tuning` (25%), or `final_test` (25%) **before** the model is called. Use fresh families for genuinely different intents/scenarios. If the same wording appears under another family the collector rejects it.
2. Identify the original intent from the available eight intents **before inference**. Type a command **you actually wrote**, not one copied from a generator, previous Stage02 template or these instructions. The scratch contains `notes.txt`, `report.txt`, `draft.txt`, `meeting.txt` and `Inbox`, `Archive`, `Reports` folders only; write natural commands referring to these names or approve a separate *safe* scratch location in a future tool.
3. Type `YES` to attest original human authorship. Observe actual proposed intent, aligned slots, resolved arguments and live R2 scores. Manually answer `y` only if BOTH intent AND all arguments are exactly correct. Answer `n` for wrong target/intent/slot; `skip` saves nothing. An intent mismatch cannot be labeled a true positive.
4. At the **family prompt**, type `EXIT` to stop. You may run another session later; labels append under `artifacts/local`, not Git-tracked. The script refuses a repeated goal/backend or cross-family goal reuse.

**Important:** The console never prints or stores an execution/confirmation token. Only `DesktopService.prepare()` is called; its pending review is canceled. Qwen and T36 each use the same selected model and the original R2 verifier; the R2 checkpoint hash is verified (`7332cb41790fa7baa93289855d2c35d939c5fad36f806b0096a06758da8f7732`). If saved models are missing or wrong, collection stops instead of falling back. Saved GUI roots are **overridden** to the disposable TEMP workspace. No personal files are executed or modified by these scripts. Real-world data with personal content should not be entered into this local research harness.

## Offline fit: after human labels, no final test peeking

```powershell
& $python -m scripts.v3_stage03_offline_calibration fit `
  --human-evidence $evidence `
  --out artifacts/local/v3/stage03/phaseb-fit-01
```

- Verifies schema/provenance, disjoint families, unique case IDs, R2 model SHA, neural score range, actual independent Windows task gold, and masked guard/search intents.
- Separately for **Qwen vs T36** and **Q_sem vs Q_task**, checks a conservative minimum of 40 scored observations, at least 10 of each class, and at least 10 families in *both* calibration and policy splits. These are minimum **technical gates**, not proof of statistical representativeness.
- Where eligible, fits **only scalar temperature** by minimizing binary NLL on `temperature_calibration`. It then chooses a diagnostic threshold from 0.50–0.99 **only on `policy_tuning`**, requiring at least 15 accepted examples, ≥20% coverage and ≤5% observed false accept among accepted examples. Small denominators and user-selected confirmations are still a limitation.
- Writes `STAGE03_CALIBRATION_CANDIDATE.json` under a **new** output directory. The final-test labels/metrics are not used for fitting. If data are insufficient, returns `COLLECT_MORE_INDEPENDENT_EVIDENCE` with per-head counts. An exploratory semantic temperature may be fitted before any task outcomes exist, but **no production policy or task-head validation is authorized**.

## Locked final test: separate, explicit step AFTER fitting

Use only after collecting sufficient disjoint human evidence and reviewing the frozen candidate; replace `phaseb-fit-01` with the actual candidate folder and use a **new** final output folder.

```powershell
& $python -m scripts.v3_stage03_offline_calibration final-test `
  --human-evidence $evidence `
  --candidate artifacts/local/v3/stage03/phaseb-fit-01/STAGE03_CALIBRATION_CANDIDATE.json `
  --out artifacts/local/v3/stage03/phaseb-final-01
```

Final-test consumes **locked** temperature and threshold parameters; SHA-256 of calibration and policy files must match the fit-time digests. It never refits and never auto-promotes. `task_head_validated=false` and `production_deployment_authorized=false` remain hard-coded. Selection bias and confidence intervals require separate expert interpretation. The final-test command is allowed for explicit research exploration even if there are too few task outcomes, but will label such heads `NOT_FULLY_EVALUABLE`, never pass them.

## What remains for full Stage 03 completion

- Real human-authored, **independently** reviewed commands with both correct and deliberately challenging incorrect proposals, for both backends; family-disjoint splits from the beginning.
- Genuine independently verified **positive AND negative Windows postconditions** for the original five executable intents; neither mere model score nor missing postcondition is gold. This tool does **not** manufacture or perform them.
- Human/speech domain diversity; a single operator and a four-file scratch folder cannot establish broad population safety. Check per-intent, source-domain and class denominators before publishing any accuracy or risk claim.
- Separate deployment review to decide whether a risk/coverage policy may be enabled. This implementation changes no deployed models, files, or thresholds.

## Repository files

- `scripts/v3_stage03_human_collect.py`: safe scratch, stable family splits, real-model observation, human-only labels, append-only evidence
- `scripts/v3_stage03_offline_calibration.py`: disjoint validation, research-only temperature fit and policy diagnostics, independent sealed final test
- `tests/calibration_lab/test_v3_stage03_phaseb.py`: fast non-GPU contract tests

Never `git add artifacts/local` or commit real user utterances, local file paths, model weights, or session logs.
