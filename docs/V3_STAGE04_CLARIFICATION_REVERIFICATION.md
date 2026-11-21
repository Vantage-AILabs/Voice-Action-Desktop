# Stage 04 — Fresh verifier diagnostics after clarification (bounded fix)

**Scope: one implementation fix, no new benchmark cycle.** Based on the frozen v3 app. Stage 03 synthetic runs and deferred independent-domain calibration do not block this implementation. The R2 model weights, training code, default decision thresholds, model release metadata, and FIND_FILE behavior remain unchanged.

## The original bug

The existing DesktopService flow correctly revalidated the original request, grounded each explicitly chosen field, repeated the Windows read-only preflight, and requested a fresh per-action manual confirmation. But after completing a clarified proposal, it always returned `not_scored_after_clarification` even if enough fresh information was available for a new R2 observation.

**Never reuse** the old verifier result against a changed proposal. The R2 scorer binds a precise request ID, model-input transcript, parsed slot spans, resolved registry proof and proposal fingerprint.

## The bounded fix

1. The original request and dialogue remain bound to the original fingerprint, workspace version, TTL and explicitly chosen candidate IDs.
2. The manually revised proposal is produced by the existing `complete_proposal`; native OS safety preflight must pass.
3. For the **five existing R2 intents only**, Stage04 attempts fresh `observe(...)` on a **new request ID** and the explicitly disclosed composite transcript `<original command> <clarification answer(s)>`. If an option number was selected, the text includes that *approved registry candidate's name*, not the literal number. No model is retrained or modified.
4. A fresh research score is displayed **only if** the new NLU+Resolver returns *exactly* the finalized intent, all arguments, completed status and current workspace version; the verifier must be bound to that fresh request+proposal fingerprint, have valid finite probabilities, and retain `task_head_validated=false` and the research-only status.
5. If NLU fails to reproduce the exact action, a score is missing/invalid, or the fresh observation raises a diagnostic error, the changed proposal remains **UNKNOWN** (`Q_sem=Q_task=None`). No earlier confidence is reused. This is a best-effort reliability improvement, not a claim that a composite utterance reflects the actual user's speech.
6. The clarified action's separate Windows preflight/typed confirmation requirement stays **mandatory**. `research_rescore_clarification` never creates or calls an executor. The actual review still corresponds to the originally bound manually selected proposal, not to a free-form model guess.

### Provenance limitations

A composite transcript is partly assembled from original user input and explicit follow-up answers / grounded option labels. It is **NOT** a human-spoken single utterance, nor independently calibrated real-world evidence. The resulting `Q_sem`/`Q_task` are **research-only diagnostics** and cannot authorize an accept/deny threshold, replace manual confirmation, or validate the task head. The Stage03 independent-domain calibration remains deferred.

## Definitive Stage04 acceptance tests (no 640-case rerun)

From repository root after checking out the Stage04 feature branch:

```powershell
$python = "$env:LOCALAPPDATA\VoiceActionAssistant\runtime\Scripts\python.exe"
& $python -m pytest -q tests/desktop_app/test_v4_clarification_reverification.py tests/desktop_app/test_v2_clarification.py tests/desktop_app/test_v2_contextual_candidates.py tests/desktop_app/test_service.py
```

The new tests assert: (a) a genuinely new bound request carries the score, (b) an exact action mismatch invalidates it, (c) an old/forged request binding never passes, (d) selected options must exist in the approved registry, (e) a two-turn flow still requires exact manual confirmation and does not touch the source file, (f) fallback to UNKNOWN if fresh NLU cannot complete, (g) changed workspace blocks the dialogue as before.

**Stop rule:** after the bounded regression passes and one Windows smoke test reports no regression, Stage04 is implementation-complete. Any unrelated future model performance/real-domain calibration issue is logged separately; it does **not** reopen this Stage. No auto-execution is requested during testing.

## Changes in this branch

- `src/desktop_app/clarification_reverification.py`: fresh bound scorer with strict exact proposal/identity/probability checks
- `src/desktop_app/service.py`: use scorer only after fully bound clarification and preflight, expose provenance/status in trace
- `tests/desktop_app/test_v4_clarification_reverification.py`: isolated and service-level regressions

Do not commit personal transcripts, Windows absolute paths, model weights, or artifacts/local results.
