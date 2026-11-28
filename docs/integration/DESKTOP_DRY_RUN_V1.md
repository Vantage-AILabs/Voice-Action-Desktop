# Desktop integration dry-run v1

This branch now has an observational adapter for **ASRResult → UnifiedNLURuntime
(Qwen primary / T36 fallback) → Resolver → ActionProposal → Semantic Verifier →
Rules Policy**. It deliberately **does not execute desktop actions** or convert a
semantic logit into an execution permission.

## Run with a text fixture (not an ASR evaluation)

From the repository root, with the portable T36 release extracted locally:

    python -m scripts.smoke_desktop_pipeline --text "Open Chrome" --request-id smoke-1 --t36-release-dir "C:\models\t36"

To score with the selected semantic verifier release (weights, encoder config and tokenizer must be together):

    python -m scripts.smoke_desktop_pipeline --text "Open Chrome" --request-id smoke-2 --t36-release-dir "C:\models\t36" --verifier-release-dir "C:\models\verifier-role-blend-a050-d8470acf"

The verifier's model.safetensors is checked against the pinned SHA-256 before loading.
Omit --verifier-release-dir to run the pipeline without scoring. Without either
NLU model, the command reports nlu_unavailable; it does not invent a parse.

## Run with real Control750 output

Use the saved JSON from scripts.asr.control750_runtime.run(audio_path):

    python -m scripts.smoke_desktop_pipeline --asr-json "artifacts/local/asr/CONTROL750_REQUEST_ID/result.json" --t36-release-dir "C:\models\t36" --verifier-release-dir "C:\models\verifier-role-blend-a050-d8470acf"

The ASR runtime is Windows/CUDA-specific and manages microphone/audio files
separately. This runner consumes its exported ASRResult; it does not import or
initialize the ASR model automatically.

## Tests (offline and without model weights)

    python -m unittest discover -s tests/integration -v

## Important boundaries

- The original NLU parser normalizer loses source model character offsets.
  This adapter reconstructs offsets **only when each value appears exactly once**
  and all spans are non-overlapping; otherwise the verifier is not called.
- The verifier only returns an **uncalibrated** semantic_logit today. Do not
  treat it as a probability or feed it into an unvalidated decision threshold.
- Verifier scoring requires exact resolver evidence from the *same* request,
  stable request IDs and producer IDs.
- CREATE_FOLDER without an explicit destination returns a request for location
  clarification, never a guessed default directory.
- No trusted file-system hard checks or workspace fingerprint validation against
  the OS occur here. The runner NEVER sends checked_fingerprint to policy and
  ALWAYS returns execution_authorized=false. Valid complete actions therefore
  report hard_checks_required; that is intentional, not a model failure.
- The demo registry uses demo:// locations. Do not use it to execute actions.
- Real checkpoints, independent Reserve data, q_task support checks and policy
  calibration remain separate acceptance gates.
