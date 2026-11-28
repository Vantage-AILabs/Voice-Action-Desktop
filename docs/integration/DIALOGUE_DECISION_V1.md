# Decision Engine and Dialogue Manager V1 — non-executing

This is a **backend** feature, not a finished UI, TTS system, or voice
executor. The existing Whisper > Qwen > Resolver > Verifier > Policy dry-run
remains non-executing. Never derive confidence from lexical top_score or
uncalibrated verifier logits.

## Offline demonstration (no GPU, model weights or Windows needed)

From the repository root:

    .\.venv\Scripts\python.exe -m scripts.smoke_dialogue

It runs three SYNTHETIC calibrated confidence cases:
- High: ready; **no needless confirmation**; execution_authorized=false.
- Uncertain: asks "Did you mean Google Chrome?" and accepts Yes/No, but
  a Yes only returns revalidate, not an OS execution.
- Low: asks to repeat.
- No calibration: blocked; it does not ask everybody to confirm.

Unit regression tests:

    .\.venv\Scripts\python.exe -m unittest discover -s tests/integration -v

## Actual model dry-run: optional dialogue preview

    $qpy = "D:\AI_Models\Qwen4B\venv\Scripts\python.exe"
    & $qpy -m scripts.smoke_desktop_pipeline `
      --text "open app chat gpt" `
      --registry "artifacts\local\registry\windows_apps.json" `
      --qwen-adapter-dir "D:\AI_Models\Qwen4B\adapter" `
      --verifier-release-dir "D:\AI_Models\Verifier\release" `
      --windows-preflight --dialogue-preview

Because the current Verifier is uncalibrated, a completed OPEN_APP with
successful preflight yields dialogue_decision.route=blocked and reason_code
calibration_unavailable_not_blanket_confirmation. This prevents accidental
mass confirmation prompts while calibration is unavailable.

For unresolved app_id, the dialogue preview requests which application.
For ambiguous file/folder IDs, a grounded registry with canonical locations
yields choose and numbered choices; missing details request clarification.
Actual user file/folder registry and voice sessions are not integrated yet.

## Dialogue response contract

DialogueManager holds a single pending request with request ID, proposal
fingerprint, workspace version, 60s expiration, and two failed-reply limit.
It recognizes strict voice Yes/No and option numbers 1..5, and consumes
free-form answers to missing-field questions. No OS operation can be performed
by this manager. Any Yes or selected entity yields revalidate; any new
entity text yields reparse. Both require a fresh NLU, resolver, trusted
checks and policy decision before considering any execution.

The reply is a *new audio utterance* with its own ASR request ID. The future
session controller must bind it to the original pending request, and reject
unrelated, expired and stale replies. Voice Yes alone is not adequate for
high-risk filesystem mutations. No state persists across process restart.

## Next steps

Implement real verifier calibration/support checks and a trusted mapping
from calibrated scores to bands per intent/risk profile. Connect live voice
replies and the approved App Permissions UI later. Until then, the source
code deliberately never sets execution_authorized=true or calls the OS
executor. Even a simulated high band is **not** an execution token.
