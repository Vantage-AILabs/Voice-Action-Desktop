# NLU project status — T36 research snapshot (2026-11-08)

## Selected text-only model
- Architecture: DistilBERT Base Uncased shared encoder + Intent CE head (8 intents) + BIO slot CE head (11 tags / 5 slot roles).
- Train dataset: `T34_augmented_6k` (synthetic). 2,250 optimizer steps, batch 16, seed 2026, AdamW lr 2e-5.
- Decoder: WordPiece-aware BIO Viterbi. Experimental C boundary-pointer is NOT in the selected B inference path.
- This stage DOES NOT prove spoken end-to-end desktop performance or safety; no T21 gate in this evaluation.
- Recovery update (2026-11-11): the T36-B Viterbi portable model release is now stored in the verified Google Drive model-release folder below as `T36_B_Viterbi_Model_Release.zip` (~245 MB). The original 2026-11-08 observation that weights were only in ephemeral Colab storage is superseded. The notebook and lightweight schemas are versioned in Git; the model weights stay in Drive.

## Selected B + WordPiece Viterbi results (inspected synthetic evaluation only)
| Dataset | Correct/Total | Joint exact | Remaining joint errors |
|---|---:|---:|---:|
| model_select | 955/1000 | 95.50% | 45 |
| T27 diagnostic | 666/800 | 83.25% | 134 |
| T32 heldout synthetic | 519/640 | 81.09% | 121 |
| T33 novel destination | 586/640 | 91.56% | 54 |
| T34 novel entity | 528/640 | 82.50% | 112 |

T33 DESTINATION 4+ exact: 89.06%. T34 DESTINATION 4+ exact: 80.75%.
T27 unsafe intent proposals (non-action -> executable): 16.
These are NOT independent blind test sets and must not be pooled or presented as real-world success rates.

## Intent schema
OPEN_APP, FIND_FILE, CREATE_FOLDER, COPY_FILE, MOVE_FILE, RENAME_FILE, NO_ACTION, OOS.
Slot roles APP, SOURCE, DESTINATION, NEW_NAME, QUERY. BIO token labels.

## Data provenance
Synthetic source datasets are embedded in standalone notebook T36 v10 and were exported into independent JSONL files with SHA256 manifest.
Selected training file: `train_T34_augmented_B_selected_6000.jsonl`.
Selection: `dev_original_model_select_1000.jsonl`.
Diagnostic: T27 (800), T32 (640), T33 (640), T34 (640).
Dataset files and weights belong in Google Drive, not normal Git history. Do NOT train on the diagnostic sets and claim blind results.

## Persistent Drive structure
Project root: https://drive.google.com/drive/folders/13Ak-aOQ-3lzk9ws8SAIdVI8JGcfw9Ka4
Current NLU data folder: https://drive.google.com/drive/folders/1KEXTnsx7KZLpf4PVcr2KBToKh5e5LZqi
Historical NLU data folder: https://drive.google.com/drive/folders/1LrdBXu1DSdNhCJFMNB_X9Zxtop44w-4M
Diagnostic NLU data folder: https://drive.google.com/drive/folders/1ehUwerkBWZjsOtyunGwAltnEcDHEdX4n
Selected model releases: https://drive.google.com/drive/folders/10KTBK3e75t_sxlGaebb1Ny7TqkEtMxIo

## Restore instructions
1. Recover synthetic JSONL from the T36 embedded data source. Validate manifest SHA256.
2. Run the selected-B standalone recovery notebook on GPU; it trains only B and exports model.pt, tokenizer, encoder config, runtime, metrics.
3. Upload release to the verified project Drive release folder; check size and integrity.
4. Add reproducible code and notebook to `research/notebooks/nlu/` and `src/nlu/` in a reviewed PR; do NOT commit 200+ MB weights.
5. Run external adapted benchmarks from held-out source splits, keeping original vs synthetic-derived labels separate.

Note: all results and dataset transformations are research snapshots, not frozen certified product tests.
