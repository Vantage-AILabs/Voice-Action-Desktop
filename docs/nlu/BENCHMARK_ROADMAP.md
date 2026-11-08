# Adapted benchmark roadmap (no new data collection)

User constraint: NO human data collection or new voice recording. Use existing public datasets and synthetic derivatives only.

## Priority
1. **NL2Bash** — https://github.com/TellinaTool/nl2bash — English descriptions paired with shell commands. Adapt only semantically unambiguous cp/mv/mkdir/find cases. Reconstruct actual SOURCE/DESTINATION spans from NL text, not just shell operands. 'mv' may be MOVE or RENAME; filter ambiguous cases. Preserve official split and label source provenance.
2. **SLURP** — https://github.com/pswietojanski/slurp — text annotations, intents, slots and released audio. Use speech/audio pipeline plus relevant intent mapping and OOS cases; do not pretend arbitrary SLURP intents equal desktop actions. The project Drive already has historical SLURP assets.
3. **MASSIVE (English)** — https://huggingface.co/datasets/AmazonScience/massive — broad NLU intent/slot coverage. Useful for natural-language/OOS stress; may overlap semantically with SLURP since derived from it. Deduplicate/keep cross-dataset comparisons separate.
4. **CLINC150** — https://github.com/clinc/oos-eval — strong OOS intent stress test; classification only; no gold desktop destination spans. Explicitly report intent/OOS metrics, not joint slot exact.
5. **SNIPS / NLU++** — semantic style and compositional slot stress; only limited native mapping to desktop schema. Any rewritten examples are **derived synthetic** and are reported separately, never as official benchmark accuracy.

## Adapter contract
- Source fields: dataset, source_id, official_split, original_text, original_intent, original_slots, provenance/license.
- Adapted fields: desktop_intent, gold character spans (role,start,end,value), conversion_rule_id, is_rewritten, confidence/status, exclusion_reason.
- Never invent file entities/spans not present in original text without marking the example as synthetic rewrite.
- Keep 'unmappable' distinct from OOS: an unrecognized schema is not automatically ground-truth OOS.
- Freeze deterministic rules on source train/development, preserve uninspected test set until rules locked.
- Fail closed: if two role interpretations are plausible, exclude and count reason.
- No executing any shell commands, desktop operations, or OS actions. This is text mapping only.
- Report coverage and rejected counts per intent BEFORE comparing accuracy.

## Sequence
NL2Bash adapter inventory -> split/licensing audit -> mapping validation -> adapted test results -> SLURP (clean text and existing audio) -> MASSIVE -> CLINC150 -> optional SNIPS/NLU++.
