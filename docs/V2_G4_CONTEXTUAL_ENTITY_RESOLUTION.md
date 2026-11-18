# G4 — Context-aware entity suggestions (approved workspace only)

## Motivation: real microphone error case

The user's 2026-11-18 test reported Whisper text **`copy file loka to dist`**.
Qwen correctly parsed `COPY_FILE` with `SOURCE=loka`, `DESTINATION=dist`.
The user confirmed the actual source filename was **`loca`**. The old exact-only
resolver left `source_id=null` and requested clarification, which was safe but
did not show `loca` as a candidate.

**The new capability is after ASR/NLU; Whisper and all model checkpoints remain
unchanged.** For every unresolved *spoken* source/destination in a file
operation, the application may rank nearby file/folder names from the
approved, freshly enumerated workspace, then show up to five choices.

```text
Whisper ASR: "copy file loka to dist"   [unchanged]
       |
Qwen or T36 joint NLU: SOURCE="loka", DESTINATION="dist"
       |
Exact Resolver: source missing; destination=exact approved "dist"
       |
Contextual candidate lookup: approved files only, lexical rank
       |
"Possible file: loca (location inside your approved folder)?"
       |  Explicit human selection: "option one"
       v
Request/workspace/fingerprint revalidation + fresh candidate re-ranking
       |
New proposal with source=loca; previous verifier score discarded
       |
Independent native Windows preflight -> preview -> typed CONFIRM
       |
OS action (never automatic based on fuzzy/phonetic similarity)
```

## Implementation contract

- `src/desktop_app/contextual_candidates.py` ranks candidates from the
  current **approved Workspace registry**, not from other drives. Alongside
  `Resolver.rank`, file mentions without an extension are also compared with
  the file's **stem** (basename before `.txt`, `.pdf`, etc.). The suggestion-only
  threshold stays at **0.72**; for `loka` versus `loca.txt`, full-name lexical
  score was **0.675** in the real user trace, while `loka` vs `loca` stem
  similarity by SequenceMatcher is **0.75**. Top five suggestions require a
  current typed, no-link approved path. A similarity score is not a calibrated
  probability and NEVER authorizes an action.
- A clarification question now has a **180-second deadline** (previously 60
  seconds); a subsequent source/destination question receives its own fresh
  180-second window. When the time expires, the request still fails closed;
  the user must prepare it again. The GUI clears the previous option input
  when a new clarification question appears.
- A source/destination **spoken mention must exist** in the parser output;
  otherwise no random filenames are suggested. `NO_ACTION` and `OOS`
  continue to have no execution path. The original ASR transcript and Qwen
  spans remain intact and observable.
- `DesktopService` presents candidate IDs, names and locations in the
  bounded clarification UI. `DialogueManager` only accepts exact numbered
  choices. Wrong choices, cancellation and timeout remain fail-closed.
- `complete_proposal` accepts a chosen suggestion only if the service can
  show that it was offered in the original bound dialogue and survives a
  fresh independent ranking of the same approved workspace after request
  re-inference. Duplicated filenames are distinct candidate IDs.
- Exact matches still use the original Resolver contract. Similarity never
  silently changes an entity ID, launches an app or executes file mutations.
- The revised proposal receives a new read-only OS snapshot and the existing
  `ConfirmedExecutor.prepare` review. Exact typed confirmation is still
  required, even when candidate rank is 1.
- Missing/expired/deleted files, junctions, symlinks and path traversal are
  rejected by Workspace and the later native executor guards.
- If `loca` is **not** inside an approved folder, it cannot be proposed. The
  user should approve the relevant test folder and create a new preview,
  rather than widening access to the whole PC.

## Acceptance evidence and remaining limits

Focused tests: `tests/desktop_app/test_v2_contextual_candidates.py` cover
`loka -> loca`, `loka -> loca.txt`, two identical `dist` destinations followed
by a suggested source, new per-question 180s timeout, identical stems/different
extensions, two sequential spelling corrections, wrong option, stale workspace,
missing spoken mention, unapproved path, manual-review-only and comparison-mode
no-execution. They run in the same Windows CI as existing
native executor and NLU tests.

These are disposable-workspace tests with fake parsers, **not** a live-ASR
accuracy result. The user's original `loca` name was **not present in the
old resolver top-five output**; that does not prove it was in the approved
workspace at that moment. To validate the exact user scenario, on the newest
Windows build approve a disposable folder containing a real `loca` file
and `dist` subfolder, then test the observed voice phrase. Check candidate
selection, unchanged ASR transcript, new preview, and no copy before confirm.

For G5/G6, compare original exact-only resolver versus contextual top-5
candidate recall, number of clarification turns, unsupported suggestions,
wrong-action rate and measured stage latency on a frozen held-out dataset.
No novelty or improved performance is asserted until these measurements exist.
