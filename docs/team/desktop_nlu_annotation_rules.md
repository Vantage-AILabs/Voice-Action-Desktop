
# Desktop NLU Annotation Rules — v0.1

## 1. Label Space
Use the fixed intent and BIO tag ordering from:
configs/nlu/desktop_labels.json

## 2. Text Labels
Annotate the meaning of the actual NLU input text.
Never copy the original-goal intent onto a changed ASR transcript.

## 3. Original Goal
Keep the independently known user goal separate from
the observed-text label.

## 4. Character Spans
Use zero-based Unicode character offsets.
The start index is inclusive and the end index is exclusive.
The substring text[start:end] must match the slot value exactly.
Preserve capitalization, spelling, and punctuation.

## 5. Slot Types
Allowed slots:
APP, SOURCE, DESTINATION, NEW_NAME, QUERY.

## 6. Missing Fields
Record required arguments that are absent from the text.
Do not invent missing file names, destinations, or applications.

## 7. Ambiguous Entities
A mentioned name can have multiple matching registry objects.
Keep the observed slot text.
Resolve ambiguity later using the Entity Resolver.

## 8. Negation
Preserve "not" and other meaning-changing negation.
A prohibited action maps to NO_ACTION when supported by context.

## 9. Out-of-Scope Requests
Unsupported requests use the OOS intent.
Do not convert unsupported requests into executable actions.

## 10. ASR Errors
Review changes to action words, negation, numbers, names, and roles.
Label checked ASR text according to its observed meaning.
Unknown or unreliable text labels must not be used as valid supervision.

## 11. Training vs Offline Scoring
The NLU model receives only the permitted text input.
Original goals, hidden registry IDs, scorer answers, and test
metadata must never be supplied as privileged model inputs.

## 12. Data Splits
Keep related requests in the same family.
Assign families to partitions before training or TTS generation.
Never move reserve or test examples into upstream training.

## 13. Separate SLURP Profile
SLURP uses its own intent and entity label mapping.
Do not merge SLURP labels with Desktop labels.
