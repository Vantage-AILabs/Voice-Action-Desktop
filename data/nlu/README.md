# NLU dataset storage contract

Data files are stored in Google Drive, with Git for reproducible code, metadata, and small checked-in examples only.

- Selected training: `train_T34_augmented_B_selected_6000.jsonl` (synthetic).
- Selection/dev: `dev_original_model_select_1000.jsonl`.
- Diagnostic synthetic sets: T27, T32, T33, T34; these are NOT independent blind tests.
- Original synthetic fit and T31/T32 variants: historical, overlapping.
- Trained checkpoint is not a dataset and belongs in `03-releases/nlu`.

Every dataset release needs sample counts, 8-intent distribution, role distribution, span-offset validation, SHA256, source notebook/commit hash, and split provenance. Never blend synthetic and original benchmark samples without labeling provenance.
