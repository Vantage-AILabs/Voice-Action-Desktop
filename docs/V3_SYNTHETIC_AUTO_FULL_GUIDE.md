# V3 — Automatic full Synthetic Desktop V2 evaluation (no human CSV)

Date: 2026-11-20 | Branch: \`v3\` | Research: **synthetic-only**, NOT Stage-4 independent human gold.

## Why this path exists

The operator has **no independently human-written command corpus** and explicitly does not want manually editing thousands of \`human_goals.csv\` rows or a small pilot. That CSV belongs only to a later genuine human-original-goal study and **is not used here**. Do not fabricate human-written rows, reviewer votes or Q_task labels from generated text.

The repository already contains:
- \`data/synthetic/Voice_Assistant_Dataset_V2/original_goals.jsonl\`: **1,520 generated scenarios**, two synthetic human-like text variants each = **3,040 independent input rows per backend**, but not 3,040 independently authored users or real-ASR observations.
- \`semantic_pairs.jsonl\`: **6,080 programmatically labelled semantic contrast candidates** (3,040 synthetic \`y_sem=1\` and 3,040 synthetic \`y_sem=0\`). These are **not** 6,080 new NLU requests. Do not use them as true Verifier head scores or human Q_task.
- \`dialogue_cases.jsonl\`: **360 scripted clarification examples**, not task-completion labels.
- \`manifest.json\`: original source checksums and split metadata; \`validate_dataset.py\` read-only checks.
The V2 synthetic generator has narrow wording templates and fictional app/file/folder names, so this evaluation is distinct from the earlier 18/256/800 Balanced/Stress synthetics but is **not** independent natural-language generalization or speech evidence.

## Run on your own Windows PC with GitHub Desktop

In GitHub Desktop, choose the Voice Assistant repository and \`v3\` under Current Branch. Click **Fetch origin**, then **Pull origin** if shown. Choose **Repository → Show in Explorer** and open PowerShell in that directory (type \`powershell\` into the Explorer address bar). The existing saved desktop Model Lab releases are used. Qwen requires your installed CUDA-compatible GPU and full local Qwen base + adapter; T36 can use its selected CPU/GPU release.

### 1. Verify the entire existing generated corpus automatically

\`\`\`powershell
py -3.11 -m scripts.v3_synthetic_auto --verify-data-only
\`\`\`

Expected counts from the frozen source: 1,520 generated goals, 3,040 text inputs per backend, 6,080 synthetic semantic candidate contrasts and 360 dialogue cases. This command does not load the models or change any file.

### 2. Automatically run **all 3,040 text inputs on BOTH local models**

\`\`\`powershell
py -3.11 -m scripts.v3_synthetic_auto --out artifacts/local/v3/synthetic/full-v2-001 --backends qwen,distilbert
\`\`\`

**No \`human_goals.csv\`, no manual command entry, and no synthetic proxy pretending to be a human label.** This reads the committed source, builds an isolated **fictional synthetic Registry** from the source slots (not your actual 23 approved Windows objects), pins existing base/adapter/T36 model-file hashes and evaluates **3,040 synthetic text inputs on Qwen + 3,040 on DistilBERT**.

Inference uses \`UnifiedNLURuntime\` and \`DesktopDryRun\` with no Verifier and no executor. It does not perform any file operation or open Windows apps. Each result records NLU availability, generated-reference intent/slot/proposal agreement and safety-related NO_ACTION/OOS violations with the complete attempted-denominator. The source's 6,080 semantic contrast pairs are not counted as actual NLU observations. **\`q_sem\`, \`q_task\` and \`y_task\` remain null**, and all results stay \`calibration_eligible=false\`.

Output is local, not pushed to GitHub:

\`\`\`text
artifacts/local/v3/synthetic/full-v2-001/
    RUN_LOCK.json          # frozen source/weight checksums and provenance
    observations.jsonl     # 6,080 actual attempted local NLU observations
    FINAL_REPORT.json      # whole-run counts, error/accuracy metrics by producer
\`\`\`

Model-unavailable requests are counted, not silently discarded. This evaluation is *source-only Python CLI* and does not appear as a button in the previously built GUI EXE.

### Recover a stopped full run without discarding previous completed outputs

If inference stopped (for example CUDA or a local file issue), fix the underlying issue **without changing weights or source data**, and rerun:

\`\`\`powershell
py -3.11 -m scripts.v3_synthetic_auto --out artifacts/local/v3/synthetic/full-v2-001 --backends qwen,distilbert --resume
\`\`\`

The script validates the same original source and per-backend model release checksums before continuing. Previously completed case IDs are not rerun. If the model files were changed, use a **new** output directory rather than relabeling the old run.

## What to inspect, and what to send back

**Only one report is essential:** \`artifacts/local/v3/synthetic/full-v2-001/FINAL_REPORT.json\`.
Look for \`all_requested_cases_completed=true\`, \`observations=6080\`, per-backend \`expected_total=3040\`, \`unavailable_model_proposals\`, \`unconditional_intent_accuracy\` and \`wrong_executable_candidate_on_synthetic_nonaction\`. \`os_mutations_performed=0\` must remain true.

Share a small **redacted** excerpt of \`metrics\` from \`FINAL_REPORT.json\` for assessment. Do not upload local model-folder paths or private Windows workspaces. Do not manually edit observations or model release hashes.

## Scientific interpretation, with open Stage-4 gate

- This route makes meaningful progress on reproducible **synthetic-domain model robustness** and is a complementary dataset to earlier 256/800 runs.
- It is **not** a replacement for human-authored original goals + genuine observed model mistakes + two independent human judgments for both \`y_sem\` and \`y_task\`. A human-verifier gold dataset cannot be inferred by copying this synthetic corpus into a \`human_goals.csv\` file or changing its metadata.
- Stage 4 remains **OPEN** for genuine task-head human gold; live Q_task training and deployment calibration remain **NOT APPROVED** until independently human-authored data and review/split/class support exist. An honest future human study could be organized by the team without editing all rows manually, but actual user intentions and independent reviewer evidence must exist.
