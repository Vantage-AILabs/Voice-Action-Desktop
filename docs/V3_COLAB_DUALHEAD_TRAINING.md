# V3 Full Dual-Head Verifier — Google Colab training (2026-11-20)

This is the current, directly runnable **Google Drive / Colab** path for training both Verifier heads without waiting for the ongoing local Qwen/T36 synthetic comparison.

- **Notebook stored in user's Google Drive:** [V3_FULL_DualHead_Verifier_Colab_OneClick_20261120.ipynb](https://drive.google.com/file/d/1EeVSDEqJSl94PEdUlHF4FwgyZSNpo-k3/view)
- **Open in Google Colab:** https://colab.research.google.com/drive/1EeVSDEqJSl94PEdUlHF4FwgyZSNpo-k3
- **Source notebook type:** ordinary `.ipynb` in `MyDrive/Colab Notebooks/`. It is self-contained and embeds the exact original Synthetic Desktop V2 files with frozen hashes, so no GitHub PAT or manual dataset CSV is required.
- **Frozen base checkpoint:** `MyDrive/Whisper-Powered-Voice-to-Action-Desktop-Assistant/03-releases/verifier-role-blend-a050-d8470acf/` (full `model.safetensors` SHA-256 `531e3fdb4d8628c4c133abec3985b3ee61a7bef147c68350f552a544df73376e`); automatically selected, SHA-verified and copied to Colab scratch space.
- **Output release (will be created by COLAB after user runs):** `MyDrive/Whisper-Powered-Voice-to-Action-Desktop-Assistant/02-experiments/verifier/02-runs/V3_FULL_DualHead_Colab_20261120_R1/`. The notebook also exports a portable ZIP alongside.
- **Training:** all 3,360 fit examples from 2,560 existing fit semantic pairs plus 800 virtual-resource failure cases (7,980 total input examples across all six existing splits). Independent DistilBERT encoder + **BOTH** Semantic and Task Heads are trainable. Encoder LR `2e-5`, head/fusion LR `1e-4`, effective batch 16, 5 full epochs with epoch-wise Drive optimizer/weight resume. Masked BCE excludes unknown task labels. Model Selection only on `model_select`. Calibration and proxy-risk thresholds separately fit on their designated splits, and `final_test` is held out.
- **Hard output validation:** `TRAINING_COMPLETE.json` and `TWO_HEAD_RELOAD_VERIFIED.json` are only produced on full completion. The latter checks that *all three* encoder, sem head and task head changed from the original base; then reloads the actual full `model.safetensors` into a fresh Verifier of the repository's exact architecture and confirms both logits match and finite sem/task synthetic scores result. `FINAL_REPORT.json`, tokenizer, encoder config and full checkpoint can be used in subsequent application integration.
- **Evaluation boundary:** 1,520 original *programmatically generated* goals and 6,080 *programmatic* semantic candidate contrasts. Synthetic original-goal/task comparison plus injected virtual-resource failures create **synthetic proxy** `y_task` examples. Not the currently running actual local Qwen/T36 predictions, real ASR audio, independently human reviewed labels, real workspace outcomes, or deployment-grade Q_task calibration. It DOES train an actual full neural checkpoint, but DOES NOT by itself modify the installed Windows program or authorize file operations. The existing app still needs an explicit runtime/producer-evidence integration and calibration safety decision before live Q_task is used.

## Operator
1. Open the Colab link, Runtime > Change runtime type > GPU (T4 or better).
2. Runtime > Run all, and authorize Drive mount to the same Google account.
3. Let the 5-epoch optimizer run and then check the **last cell** prints **COMPLETE**.
4. Send back `FINAL_REPORT.json` and `TWO_HEAD_RELOAD_VERIFIED.json`. Do not claim results exist merely because the Notebook was uploaded.

No V2/main code, Windows NLU model releases, approved user workspace, or in-progress local Qwen/T36 `artifacts/local/v3/synthetic/full-v2-001` is modified.