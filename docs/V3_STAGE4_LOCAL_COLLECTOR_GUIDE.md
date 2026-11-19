> **Superseded for FULL studies (2026-11-19):** This document describes the earlier interactive small-batch/pilot workflow. The user explicitly chose **no pilot**. Use **[V3_STAGE4_FULL_EXECUTION_GUIDE.md](V3_STAGE4_FULL_EXECUTION_GUIDE.md)** and \`scripts/v3_stage4_full.py\` for the full eight-intent, unlimited human-authored CSV corpus, deterministic grouped split freeze, both real frozen backends and independent complete review. This earlier document is retained only as a historical or low-level reference; it is **not** the current default execution plan. No 2/8/20-case pilot is required.

# V3 Stage 4 — Local human-goal collection, real frozen model inference and human review

**Track:** Research R3 | **Windows / Python 3.11** | **Status:** TOOLING READY; real original-goal corpus, human review and model-output evidence NOT yet supplied
**Branch:** \`v3\`
**Script:** \`scripts/v3_stage4_collect.py\` and \`scripts/v3_stage4_review.py\`

This is a no-execution research workflow. It reuses your existing, saved **Approvals** and **Model Lab** settings but does **not** call \`DesktopService.prepare\`, create an executor, show execution confirmations, or modify files in the approved workspace. It uses \`DesktopDryRun\` to call the genuine local Qwen or T36 NLU backend, followed by the real resolver, and archives the resulting potential proposal for a separate human reviewer.

## Before you begin
1. Use the repository **\`v3\` branch** from source with Python 3.11 and the same model dependencies you used to launch the daily app. This tool is a Python CLI and is **not yet included as a button in the old packaged EXE**.
2. Open your existing Windows desktop app and verify **Approvals** (only safe disposable workspace roots and explicitly approved apps) and **Model Lab** saved **Qwen adapter + complete Qwen base**, **DistilBERT T36-B** releases. You may close the GUI before running this script.
3. Ask one operator to invent/supply a genuine **independently intended** text request. They must explicitly identify the correct intended target among the approved names before model inference. Never infer a gold label by inspecting the model response. The script rejects ambiguous entity selection.
4. This initial pilot captures **human-authored text, not voice**: \`asr_producer=stage4-human-authored-text-not-asr\`. Consequently it does not measure Whisper WER, ASR corruption, public SLURP, or real spoken task accuracy. Optional volunteer voice capture is a separate future workflow requiring consent.
5. Keep the entire \`artifacts/local/v3/gold/\` folder private, local and untracked by Git. Do not upload absolute workspace paths, original utterances, model responses, reviewer notes or audio to the public GitHub repository.

## Step 1 — Capture and SHA-freeze the original goals BEFORE looking at any prediction

From the repository root in PowerShell:

\`\`\`powershell
py -3.11 -m scripts.v3_stage4_collect capture --out artifacts/local/v3/gold/pilot-001 --max-cases 8
\`\`\`

The wizard prompts in plain language for the original command, one of the eight Desktop intent labels, its intended \`verifier_reserve\`/\`model_selection\`/\`temperature_calibration\`/\`policy_selection\`/\`held_out_test\` split, a **global paraphrase/family ID**, source-rights/ownership declaration, and expected postcondition. For actions it shows currently **approved** app/file/folder names and asks you to select an actual approved **number**, not a guessed/misrecognized or fuzzy-resolved ID. It will never silently select the nearest app.

Start with a few distinct \`verifier_reserve\` pilot cases. Do not count pilot cases as held-out evaluation unless splitting was decided before development. If two commands are paraphrases or come from the same speaker/session/workspace context, reuse the same leakage family/group and **keep them in the same split**.

Outputs:
\`\`\`text
artifacts/local/v3/gold/pilot-001/
  original_goals.jsonl       # private human-authored source
  frozen/
    goals.jsonl              # unchanged, SHA-256 locked BEFORE prediction
    manifest.json            # original bytes hash, split counts, provenance
\`\`\`

The script refuses overwriting an existing session, repeated IDs and exact-text/family collisions across splits, and a changed approved workspace during capture. The \`captured_before_prediction\` flag describes the tool's ordering; **independent chronology/provenance still needs review**.

## Step 2 — Run actual selected model(s) in a strictly read-only pipeline
Use the **same frozen goals and unchanged approvals/workspace snapshot**:

\`\`\`powershell
py -3.11 -m scripts.v3_stage4_collect infer --frozen artifacts/local/v3/gold/pilot-001/frozen --out artifacts/local/v3/gold/pilot-001/inference --backends qwen,distilbert
\`\`\`

You may explicitly choose \`--backends qwen\` or \`--backends distilbert\` if only one selected release can load. There is **no automatic Qwen→T36 fallback**.

The script checks the model files exist and computes SHA-256 for the Qwen adapter and all local Qwen base \`*.safetensors\` shards or the T36 model + portable inference code. The \`nlu_model_sha256\` field is the SHA-256 of a **canonical list of those individual file hashes**, not a hash of concatenated model bytes; individual constituent checksums are retained in the local inference manifest. It also pins resolver/runtime source code and the current approved registry fingerprint. Large Qwen base-shard hashing may take time/disk I/O; no weights are uploaded.

The model is run in \`DesktopDryRun\`, **without Verifier scores or an executor**. A malformed/unavailable proposal appears under \`ineligible_cases.jsonl\` rather than being silently dropped or mislabeled. When at least one valid proposal is produced, the tool calls the existing Stage-4 queue preparation to create two blinded queues.

Outputs:
\`\`\`text
artifacts/local/v3/gold/pilot-001/inference/
  inference_manifest.json         # full local release/code/registry pin, actual run counts
  real_responses.jsonl            # actual nonexecuting model + resolver observations
  ineligible_cases.jsonl          # failed/unresolved proposals, never hidden
  review_queues/
    semantic_review_queue.jsonl   # observed text + proposal; NO original goal
    task_review_queue.jsonl       # observed text + proposal + locked original goal
    manifest.json                 # SHA-locked queues, zero human labels
\`\`\`

Never copy older synthetic Balanced/Stress proxy queues here or edit the responses to force a successful result. These files are **real NLU inference on human-authored TEXT**, not genuine ASR evidence, not approved \`Q_task\` labels, and not Windows action verification.

## Step 3 — Two actual independent human reviewers
Each person runs one review pass with their own **pseudonymous** identifier. The semantic review exposes **only recognized/observed text** and proposed arguments. The task review additionally exposes the original frozen human goal. The wizard asks **0** = wrong, **1** = correct, or **s** = skip/unknown, then requires an evidence reason.

Example commands:

\`\`\`powershell
# Reviewer A: semantic, blinded to the original goal
py -3.11 -m scripts.v3_stage4_review review --queues artifacts/local/v3/gold/pilot-001/inference/review_queues --head sem --reviewer reviewer-A --out artifacts/local/v3/gold/pilot-001/sem-A.jsonl

# Reviewer B independently checks the SAME semantic cases
py -3.11 -m scripts.v3_stage4_review review --queues artifacts/local/v3/gold/pilot-001/inference/review_queues --head sem --reviewer reviewer-B --out artifacts/local/v3/gold/pilot-001/sem-B.jsonl

# Independently repeat for task correctness, where the original goal is shown
py -3.11 -m scripts.v3_stage4_review review --queues artifacts/local/v3/gold/pilot-001/inference/review_queues --head task --reviewer reviewer-A --out artifacts/local/v3/gold/pilot-001/task-A.jsonl
py -3.11 -m scripts.v3_stage4_review review --queues artifacts/local/v3/gold/pilot-001/inference/review_queues --head task --reviewer reviewer-B --out artifacts/local/v3/gold/pilot-001/task-B.jsonl

# Merge all first-round votes in order
py -3.11 -m scripts.v3_stage4_review merge --inputs artifacts/local/v3/gold/pilot-001/sem-A.jsonl artifacts/local/v3/gold/pilot-001/sem-B.jsonl artifacts/local/v3/gold/pilot-001/task-A.jsonl artifacts/local/v3/gold/pilot-001/task-B.jsonl --out artifacts/local/v3/gold/pilot-001/reviews-first-round.jsonl

# Audit agreement, unresolved skips and disagreements
py -3.11 -m scripts.v3_verifier_gold review-audit --queues-dir artifacts/local/v3/gold/pilot-001/inference/review_queues --reviews artifacts/local/v3/gold/pilot-001/reviews-first-round.jsonl --out artifacts/local/v3/gold/pilot-001/review-audit-first.json
\`\`\`

If the first two reviewers disagree on a case/head, use a *distinct third human* only for disputed entries:

\`\`\`powershell
py -3.11 -m scripts.v3_stage4_review review --queues artifacts/local/v3/gold/pilot-001/inference/review_queues --head task --reviewer reviewer-C --adjudicate-from artifacts/local/v3/gold/pilot-001/reviews-first-round.jsonl --out artifacts/local/v3/gold/pilot-001/task-C.jsonl
\`\`\`

If task disagreements were found, repeat the merge with \`task-C.jsonl\` appended last and call \`review-audit\` on the resulting new, never-before-used output. For any semantic disagreement, repeat the same procedure with \`--head sem\` instead. **Do not use a third reviewer as a substitute for the first two**, and do not run an empty adjudication file when none is needed. A skipped item stays unknown; \`null\` must never be changed into \`0\`.

### Acceptance / research interpretation
- Local program path + fixture-based CI regression: can be complete now, **without any personal research corpus**.
- Frozen original goals and actual per-request model outputs: **only complete after the operator runs the two commands with their own model weights**.
- Human-reviewed \`y_sem\`/\`y_task\`: **only complete when independent people have reviewed and adjudicated the data**. Two pseudonymous IDs alone are not evidence of distinct people.
- Calibration and live task confidence: **NOT ALLOWED** until actual human-reviewed positive/negative support per backend/profile/split, independent heldout and complete source/model provenance satisfy \`docs/V3_VERIFIER_EVIDENCE_PROTOCOL.md\`; until then \`Q_task=null\`.
- These pilot results **do not alter the frozen Smoke/Balanced/Stress 18/256/800 baselines**, and the daily Desktop GUI is not affected.
