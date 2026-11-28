# V3 Stage 01 — Complete 6,080 Dual-Head Verifier evaluation in Google Colab

**Operator-selected execution venue:** Google Colab with GPU rather than 3–4+ hours of Qwen inference on the Windows machine. **No new training.** All 6,080 text cases, not 80/10-case pilot. Evidence remains **Synthetic Desktop V2** by source, and reports every original split without fitting thresholds on final_test.

**Notebook already uploaded and verified in user's Google Drive:**
- [Open the full Colab notebook](https://colab.research.google.com/drive/1r2tZT9Cqs1LgMK4xwrtDd5c8KlLBsg4g)
- [Drive file](https://drive.google.com/file/d/1r2tZT9Cqs1LgMK4xwrtDd5c8KlLBsg4g/view)
- Google Drive path: \`MyDrive/Colab Notebooks/V3_STAGE01_FULL_6080_VERIFIER_COLAB_20261120.ipynb\`.
- Uploaded notebook bytes \`SHA256:d6d18bbe19780708082599b6696300f752bdbc431920280a336fb7cc97931829\`. Colab execution not yet performed; notebooks cannot run remotely without user's GPU selection, authentication and session.

## Inputs already in private Google Drive — do NOT re-train or re-upload

| Model | File/Drive ID |
|---|---|
| Qwen QLoRA adapter | \`qwen4b_lora_adapter_release.zip\` / \`1hGVBnBZC6ZTymglk-MVg-a7czWornWLJ\` |
| DistilBERT T36 release | \`T36_B_Viterbi_Model_Release.zip\` / \`16BhXHnq3qziBrLwB1e3OMsKT_A5kn3g3\` |
| Full trained Q_sem/Q_task Verifier | \`V3_FULL_DualHead_Colab_20261120_R1_portable.zip\` / \`1kJ7EvXUtpSeHYl2YTdr_CaNntwxWVDXv\` |
| Qwen base | Public HF \`Qwen/Qwen3-4B-Instruct-2507\`, downloaded into the ephemeral GPU Colab runtime |
| Generated source V2 + scoring logic | Exact private GitHub \`v3\` commit \`5d31b76c3b7444ecdef8000a520963d5e3b4d85f\` |

Because the source repository is private, Colab needs a GitHub fine-grained personal access token scoped to **this one repository / Contents: Read only**, supplied via Colab Secrets as \`GITHUB_TOKEN\` or entered securely via hidden \`getpass\`. The notebook NEVER stores the token in Drive or prints it. Google Drive authorization is required. Optional \`HF_TOKEN\` if the public Qwen model download is rate-limited. Select a **GPU runtime**, ideally L4 or A100; T4 may work with Qwen 4-bit.

## What it does (and does not do)

The notebook carries a SHA-verified embedded Python runner that uses the exact current \`scripts.v3_verifier_benchmark._one_observation\` and \`_summarize\` code. For each of 1,520 original goal families × 2 variants × 2 backends, it runs actual frozen Qwen/T36 inference, Resolver and full trained Verifier, recording real model proposal, entity resolution, 12 numeric features + masks, BOTH raw logits and calibrated synthetic-domain Q_sem/Q_task; model source manifest and release SHA locks. **6,080 new full-model inference observations** are required, because the earlier completed 6,080-case *NLU-only* archive omitted the complete selected proposals. Original NLU archive is not required as input; no old results are overwritten.

No sound/audio inference, no new training, no Windows OS mutations and no auto execution. \`task_head_enabled=true\` for eligible observations; the separate legacy \`task_head_validated=false\` field means only that domain-general Windows validation is **not established**, not that Q_task is turned off. Sources must not be mislabeled as independent human original task outcomes.

**Preserve all six splits:** verifier_fit, verifier_reserve, model_select, temperature_calibration, policy_tuning, final_test. Only final_test is untouched heldout; other scores are diagnostic. Intent counts, abstentions and missingness are explicitly reported. Unsupported FIND_FILE/NO_ACTION/OOS keep unknown/unscored rather than fabricated task labels.

## Where output will appear

**Automatic, incremental Drive output** (created when the operator starts the run):

\`\`\`text
MyDrive/
  Whisper-Powered-Voice-to-Action-Desktop-Assistant/
    02-experiments/verifier/02-runs/
      V3_FULL_VERIFIER_6080_COLAB_20261120_R1/
        RUN_LOCK.json      # persistent code/model/source provenance
        CASES.jsonl        # new 6,080 actual model+Verifier traces, per-row saved
        FINAL_REPORT.json  # only on all-case completion
      V3_FULL_VERIFIER_6080_COLAB_20261120_R1_RESULTS_READY_FOR_WINDOWS.zip
\`\`\`

If Colab crashes, reopen same notebook and **Run all**; RUN_LOCK+CASES resume avoids recomputing already recorded observations. A fresh Colab runtime may re-download the several-GB public Qwen base.

**Windows local import into existing private ignored artifact path**:

\`\`\`text
<repo-root>\artifacts\local\v3\verifier\benchmark-full-colab-20261120-R1\
  RUN_LOCK.json
  CASES.jsonl
  FINAL_REPORT.json
  README_IMPORT_WINDOWS.txt
\`\`\`

Download the \`RESULTS_READY_FOR_WINDOWS.zip\` from Drive and extract into that folder. **The private \`artifacts/local\` folder is Git-ignored; copying there registers it in the local project, not GitHub.** Keep a Drive ZIP backup; after inspection commit only a sanitized summary + hashes to \`docs/\` on the \`v3\` branch, avoiding raw private contents.

## Stage 01 completion gate

1. Actual Colab \`FINAL_REPORT.json\` confirms **all 6,080** and SHA of \`CASES.jsonl\` is verified.
2. Distinct Qwen/T36 per-split metrics, Q_sem/Q_task score coverage, Brier, ECE, F1, NLL, false accepts and selected failure examples are reviewed.
3. Only then proceed to Stage 02 controlled Windows task evidence and later decision policy / clarification updates. **Do not claim that Colab GPU run has been performed merely because notebook/runner was delivered.**
