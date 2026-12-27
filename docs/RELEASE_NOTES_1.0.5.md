# Voice Action Desktop — 1.0.5 source and historical installer inventory

Windows x64 research software by Vantage Labs. A separate 1.0.5 binary release is not planned for this publication stage.

## Highlights

- Local voice and typed English commands using Whisper ASR.
- Explicit choice of Qwen3-4B-Instruct-2507 LoRA or DistilBERT T36 for intent and slot inference.
- Entity resolution against approved apps and workspace objects.
- Neural semantic/task verification, clarification and decision policy.
- Reviewed file changes, controlled execution and postcondition checks.
- Integrated original development history and reorganized English documentation.

## Source and installation

See README.md for the Windows Python 3.11 source setup. The integrated
source includes publication-review fixes and repository layout changes
after the historical 1.0.5 installer build. The existing installer bytes
must not be described as built from this newer source without evidence.

## Historical 1.0.5 installer inventory

The tracked historical manifest at
packaging/windows/release105/release-source-manifest.json records:

| Package | Bytes | SHA-256 |
| --- | ---: | --- |
| Lite | 2250569110 | 9480704f4b5705627849c61f00468a2897e9ec8a631659f8e3ca7de6efea5bec |
| Full | 11116575911 | 297969d4d7283450203c59528a4dce15eac4694ab217dfd9b75bce576fa4950d |

These are manifest-reported historical hashes, not newly verified
downloads. Both packages exceed the GitHub release per-file limit of
2 GiB. These packages are not being distributed in this publication stage.
The existing windows-v2026.11.21.1 online installer is separately available
at its original release commit. No download URLs have been confirmed for
these historical 1.0.5 offline packages.

## Attribution and citation

Amirhossein Beigi, Barbod Borhani and Mansoureh Fahimi.
See AUTHORS.md, CONTRIBUTORS.md, CITATION.cff and CITATION.txt.

Original authorized team source is licensed under Apache-2.0; see
LICENSE_STATUS.md for scope and separately licensed materials.

## Release status

The repository administrator reports phases 4, 6 and 7 complete.
No new runtime or binary verification was performed for these notes.
The earlier Windows release has been migrated and its four asset digests
match the original. No 1.0.5 tag, binary release or DOI is asserted.
The team administrator chose to retain the existing installer release
and proceed with repository publication rather than build another installer.
