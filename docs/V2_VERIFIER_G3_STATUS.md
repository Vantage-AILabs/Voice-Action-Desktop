# G3 — Verifier diagnostic integration and Windows snapshot safety

**V2 only:** `feature/voice-assistant-v2-product-research`.  
**Expected outcome:** model scores are observable and clearly labeled as synthetic research, while real local paths are checked independently before any executable preview.

## What is implemented

1. `src/desktop_app/verifier_diagnostics.py` records the precise Verifier reason/status, `q_sem`, `q_task`, missing feature names, feature schema, producer, checkpoint/calibration identifiers and explicit deployment/safety scope.
2. `src/desktop_app/verifier_evidence.py` reads current, approved Windows workspace state without altering it. It checks approved file/folder IDs, current types, proposed destination absence, approved-root containment and file size limit. For app launch it checks only the app approval snapshot, **not** current installed-app inventory; the executor performs the latter. For FIND_FILE it validates a scoped filename query, **not** that a match already exists.
3. `DesktopService.prepare` includes both read-only evidence and Verifier reason in the response and trace; a blocked snapshot prevents the creation of an executable review.
4. `DesktopService.answer_clarification` gives manually completed proposals new read-only checks and a new separate executor preview. **The original Verifier score is never re-used** after the proposal changes.
5. The Assistant UI displays a one-line Verifier status/reason and real snapshot state, with full JSON details below.
6. The same token/phrase-confirmation `ConfirmedExecutor` and native Windows rechecks remain mandatory. A positive read-only snapshot is **not** Windows authorization.

## What is deliberately NOT claimed

- V3.1/V3.3 task head is calibrated only for synthetic text/virtual inventory. **Real Windows `q_task` can legitimately be null**; do not treat it as probability zero or a trained live OS task score.
- `q_sem` measures compatibility with recognized text, not guaranteed user intent or correctness of missing ASR words.
- We have **not trained a new Verifier**, imported a GPU checkpoint in CI, or independently validated any live auto-accept policy. Existing V3.2 risk/coverage evidence does not support automatic acceptance. The training/evaluation work belongs to G5/G6.
- Hosted GitHub CI exercises mocked/fake models and disposable workspaces. It does not prove that the user's local GPU, microphone, Verifier files, Windows GUI, or all desktop commands succeed.
- To promote any reduced-confirmation policy, a *new independent real-world evaluation* and trusted bounded policy are mandatory. Until then every actionable command still receives an exact preview and typed confirmation.

## Quick real-machine acceptance test (disposable data only)

1. Check out the V2 branch and use the newest successful Windows CI package. Keep your previous V1 installation and model folders untouched. The CI archive does not contain large pretrained model weights; use saved Model Lab release paths.
2. In Approvals, approve a **disposable** folder containing `a.txt` and an empty subfolder `dest`.
3. In Model Lab, verify Qwen or DistilBERT and Verifier show Loaded. Use Assistant mode `qwen_only` or `distilbert_only`; load configured models for daily use.
4. Enter `copy a.txt to dest` and preview. Expect a deterministic preview and a read-only snapshot status `snapshot_passed`. Expect Verifier status and an explicit reason if either score is absent. **No file is copied before exact CONFIRM.**
5. Enter an incorrect confirmation. Expect blocked and `dest/a.txt` still absent. Re-preview, type the exact displayed phrase if you wish to test a real copy, then check the postconditions.
6. Manually create `dest/a.txt` and preview again. Expect `target_already_exists` with no executable review (never overwrite test data).
7. Try incomplete `copy a.txt`. Expect targeted destination clarification. Respond `dest`, inspect fresh review and diagnostics; still no file operation without confirmation.
8. Run `FIND_FILE` and `NO_ACTION` smoke commands; these must never claim calibrated live `Q_task` or auto authorization. Try `compare_no_execute` with both NLU models; no action preview is allowed.
9. Save console/UI observations and timestamps **without storing or publishing private speech recordings or sensitive file paths**.

A pass on these manual checks is required for G4's real-machine acceptance and is separate from the automated G3 unit/CI gate.

## Machine-readable interfaces

- `response['verification']`: score/state explanation and synthetic training scope.
- `response['read_only_os_snapshot']`: current filesystem read-only facts; never an execution authority.
- `response['trace']['verification_diagnostics']`, `response['trace']['read_only_os_snapshot']`: same in-memory evidence.
- `response['review']`: only after deterministic executor preflight; always requires exact typed confirmation.
- No new model checkpoint, DataSet split, or V1 branch is modified by G3.
