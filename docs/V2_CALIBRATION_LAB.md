# V2 Verifier Calibration Lab — automated, strictly non-executing

**Isolated branch:** feature/verifier-calibration-lab, branched from
feature/voice-assistant-v2-product-research. No changes to main, frozen V1,
V2 base branch, model checkpoints or existing teammates' experiments.

## Why this exists

The real Windows command "copy file loka into dist" was safely clarified to
loca.txt and **executed successfully** with verified copy postconditions.
However, the V3.1/V3.3 Verifier emitted null scores after clarification:
the original proposal was incomplete and manually changed proposals are never
given the stale original verifier score. This is an integration/evidence
problem, **not proof that a trained model failed inference**.

Rather than manually clicking Confirm for hundreds of commands, run a **batch,
non-executing research replay**. The lab tests eight parser/resolver/dialogue
intent paths but is not allowed to copy files, open apps or advance to executor.

## One-click Windows usage

1. Check out the independent calibration branch; leave V1/V2 installations
   and checkpoints alone.
2. Install Python 3.11 and minimal requirements (only once):
   
       py -3.11 -m pip install numpy jsonschema rapidfuzz

3. Double-click **scripts/windows/RUN_CALIBRATION_LAB.cmd**. No model weights, mouse clicks
   per command, microphone recording or confirmation tokens are necessary for
   the default tests.
4. Reports appear in a fresh, unique ignored folder:

       artifacts/local/calibration_lab/runs/<run_id>/
         BATCH_REPORT.md
         BATCH_SUMMARY.json
         fixture/REPORT.md
         fixture/summary.json
         fixture/observations.jsonl
         fixture/observations.csv
         fixture/manifest.json

Every invocation creates a NEW run. It never overwrites an old report.
No personal file or folder actions are performed. These folders are Git-ignored.

## What the default test really measures

- **Eight intents:** OPEN_APP, COPY_FILE, MOVE_FILE, RENAME_FILE,
  CREATE_FOLDER, FIND_FILE, NO_ACTION, OOS.
- **18 authored synthetic text commands**, including missing apps,
  a missing source (loka), two duplicate dist destinations and missing folder.
- The one-click runner performs five replay passes: **90 observations**,
  through the repo's actual parser normalization, Resolver, shared policy,
  and read-only dialogue decision routines.
- Reports include per-intent proposal agreement, intent/slot agreement,
  route/clarification, error types and per-call timings; no Verifier weights
  or probabilities are made up. Fixture echo metrics of 100% are deliberately
  **not** model-accuracy measurements.
- More fixture examples may be added to cases.jsonl. They are never
  automatically treated as real samples or used for training/calibration.
- The registry is synthetic://... and never an approved Windows directory;
  the lab does not import DesktopService or ConfirmedExecutor.

## Optional: real local Qwen or DistilBERT NLU in the same unattended batch

To avoid repeatedly selecting models, make a **one-time** copy of:

    configs/calibration_lab/local_config.example.json

as the private Git-ignored file:

    artifacts/local/calibration_lab/local_config.json

Fill in the *existing extracted release* paths, and set enabled=true for
qwen and/or distilbert. Then simply double-click scripts/windows/RUN_CALIBRATION_LAB.cmd again.

For each enabled model, the lab loads the real local NLU release ONCE and
predicts all 18 text commands without manual confirmation, then produces
its own independent proposal/intent/slot report. Qwen requires CUDA and
its local cached base+adapter; DistilBERT may run on CPU. Nothing downloads
weights, touches the microphone or runs desktop actions. Raw local model
predictions are saved to local_nlu_predictions.jsonl; keep them PRIVATE.

Direct CLI for a particular local model:

    py -3.11 -m scripts.calibration_lab infer --backend distilbert --model-dir "C:\path\to\T36" --out artifacts/local/calibration_lab/direct-t36

    py -3.11 -m scripts.calibration_lab infer --backend qwen --model-dir "C:\path\to\adapter" --base-model-dir "C:\path\to\Qwen-base" --out artifacts/local/calibration_lab/direct-qwen

Do not reuse an existing output folder. If a model fails loading, the batch
continues to the next component, records only the error TYPE, and preserves
previous reports. This is automated **text** inference; not actual audio WER.

## Optional: replay *real* saved Whisper/NU predictions

Use an external predictions.jsonl file with exactly one row per fixture ID:

    {"id":"copy-report","asr_text":"Copy report.pdf to Archive","intent":"COPY_FILE","slots":[{"role":"SOURCE","value":"report.pdf"},{"role":"DESTINATION","value":"Archive"}],"producer":"real_model"}

Then:

    py -3.11 -m scripts.calibration_lab replay --predictions "C:\private\predictions.jsonl" --out artifacts/local/calibration_lab/imported-run

These inputs are validated; mismatched transcript slot spans are blocked.
Only manually verified independent goals can be treated as a ground truth.
The lab still never executes an action. Keep any imported real speech
transcripts, file paths and raw local reports private.

## Verifier calibration: strict evidence gate, not a mock training success

Set verifier_calibration.enabled=true and scored_jsonl in private local_config
**only after** a genuine upstream scoring/evidence export exists. Every JSONL
row must contain:

    {"request_id":"unique-request","family_id":"independent-family-001","split":"fit","head":"q_task","model_fingerprint":"sha256-valid-model-release","logit":0.42,"label":1,"provenance":"real_asr_human_labeled","approval_basis":"independent_human_gold"}

Head: q_sem or q_task. Splits: fit, temperature_calibration, holdout.
Labels: known binary 0 or 1 only. Unknown labels are NOT negative examples.
Every request/head ID must be unique; family IDs must be split-disjoint; all
rows share one immutable model fingerprint. At minimum, for **each head and
each label**: fit >=100 requests/30 families, temperature >=50/15 families,
holdout >=50/15 families. These are provisional evidence sufficiency checks,
NOT statistical proof of deployment safety.

Direct audit:

    py -3.11 -m scripts.calibration_lab calibrate --scored "C:\private\labeled_scores.jsonl" --out artifacts/local/calibration_lab/calibration-audit-001

With sufficient, claimed independently labeled real evidence, the script
fits a deterministic **temperature only** against temperature_calibration
and audits independent holdout Brier/ECE/diagnostic wrong accepts at 0.9.
These thresholds are for research ONLY; they do NOT adjust runtime policy,
retrain the task head, replace the Verifier overlay or grant file authority.
Insufficient data produces "blocked_insufficient_support"; bad provenance
or family leakage is rejected without a fake calibration.

**Training a new Verifier task head** is a distinct later step. The repo's
src/verifier/task_training.py already has an offline task-head fit routine,
but valid real scored/feature-labeled batches and frozen model lineage must
exist first. No program should auto-fit arbitrary unlabeled replays. This is
an explicit G5/G6 gate and remains unfinished.

## Re-scoring after clarification and final GUI

The current desktop runtime deliberately drops old Q_sem/Q_task after a
manual correction (not_scored_after_clarification). A later G4/G6 change will
derive a freshly bound complete proposal, run research-only re-scoring with
read-only trusted workspace evidence where supported, and then compare scores
with independent labels. Verifier scores must never bypass executor checks.
This branch's lab diagnoses and collects evidence; it does NOT silently
change production behavior.

Smart single-option preview (without a separate redundant question), optional
strict mode, voice answers ("option one/two", "yes/no") and easier confirmation
display belong to G4/G7. These are not yet implemented by the lab.

## GitHub CI

.github/workflows/verifier-calibration-lab.yml executes fixture replay and
unit safety tests on Ubuntu and Windows, and uploads ONLY synthetic fixture
reports. CI has no real model weights, no genuine ASR microphone, and no real
Windows approved workspace or executor.

**Interpretation:** all CI green means the offline test harness works.
It is *not* a Verifier accuracy, training or deployment validation result.
