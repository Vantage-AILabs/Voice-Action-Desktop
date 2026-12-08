# Repository map

This guide organizes navigation without moving or removing existing files. The organization main branch preserves the integrated product and original research history.

## Product development

| Location | Purpose |
| --- | --- |
| [src/desktop_app/](../src/desktop_app/) | Qt interface, audio, model setup, service, clarification and executor |
| [src/asr/](../src/asr/) | Acoustic research and ASR utilities |
| [src/nlu/](../src/nlu/) | Qwen and T36 backends, normalization and trusted T36 helper |
| [src/resolver/](../src/resolver/) | Grounded entity resolution |
| [src/verifier/](../src/verifier/) · [src/policy/](../src/policy/) | Verification, evidence and policy |
| [src/integration/](../src/integration/) · [v33_integration/](../v33_integration/) | Integration and research diagnostic adapters |
| [configs/](../configs/) · [schemas/](../schemas/) | Settings, labels and contracts |
| [tests/](../tests/) · [acceptance/](../acceptance/) | Unit, integration and Windows validation |
| [packaging/windows/](../packaging/windows/) | Launcher and offline build recipes |

The source entry point is `python -m src.desktop_app.entrypoint`. General desktop requirements are in [requirements-desktop-app.txt](../requirements-desktop-app.txt). Root launch/build commands and release scripts are retained for compatibility; do not assume older scripts match the integrated version.

## Research and historical evidence

| Location | Purpose |
| --- | --- |
| [notebooks/asr/](../notebooks/asr/) | ASR training, preparation and session records |
| [notebooks/nlu/](../notebooks/nlu/) | Joint NLU, Qwen and entity resolution experiments |
| [research/](../research/) | Research-specific implementation and evaluation |
| [results/](../results/) | Historical experiment outputs |
| [data/](../data/) · [models/](../models/) · [manifests/](../manifests/) · [artifacts/](../artifacts/) | Retained historical inputs, outputs and identifiers |
| [scripts/](../scripts/) | Research and development entry points |

Historical files may contain private storage references, model archives, data or unapproved experiments. They are not all runnable, independently validated or licensed for redistribution. Keep them private pending review. The current runtime does not automatically promote all past experiments.

## Documentation

- [Windows source setup](WINDOWS_EASY_SETUP.md) and [Persian user guide](WINDOWS_USER_GUIDE_FA.md)
- [Architecture](WINDOWS_VOICE_ASSISTANT_APP.md), [models and data](MODELS_AND_DATA.md)
- [Validation status](VALIDATION_STATUS.md), [reproducibility](REPRODUCIBILITY.md), [release gates](RELEASE_REVIEW.md)
- [Authors](../AUTHORS.md), [contributors](../CONTRIBUTORS.md), [provenance](../PROVENANCE.md), [citation](../CITATION.cff)
- [Security](../SECURITY.md), [privacy](../PRIVACY.md), [license status](../LICENSE_STATUS.md), [third-party notices](../THIRD_PARTY_NOTICES.md)

## Migration record

Imported main: `44eaefd221817f9ca84d0840cb9768df9b8af2a8`; tree `756723227951b67f086308c1b65984b72cb9ec39`. At verification the organization had one branch, 427 tracked files and 586 reachable commits. These figures refer to the imported snapshot, not a running contribution leaderboard. The original private repository and its branch refs remain intact.

Public release is a separate decision. Review the full reachable Git history, commit metadata, asset rights and all historical contents before changing visibility. A reviewed filtered export may be necessary; ordinary file removal from main does not remove earlier Git objects.
