# Repository map

The private organization repository keeps the original development history and integrated Desktop 1.0.5 source. Related files are grouped below without rewriting historical commits.

| Area | Location | Purpose |
| --- | --- | --- |
| Application | [src/desktop_app/](../src/desktop_app/) | Qt UI, audio, model setup, review and executor |
| AI runtime | [src/asr/](../src/asr/), [src/nlu/](../src/nlu/), [src/resolver/](../src/resolver/), [src/verifier/](../src/verifier/) | Speech, understanding, resolution and verification |
| Integration | [src/integration/](../src/integration/), [src/integration/v33/](../src/integration/v33/) | Runtime contracts and V3.3 research diagnostics |
| Configuration | [configs/](../configs/), [schemas/](../schemas/) | Settings, labels and interface contracts |
| Dependencies | [requirements/](../requirements/) | Desktop and research environment specifications |
| Utilities | [scripts/](../scripts/), [scripts/windows/](../scripts/windows/) | Research entry points and Windows setup/build shortcuts |
| Distribution | [packaging/](../packaging/) | Windows launcher and installer recipes |
| Validation | [tests/](../tests/), [acceptance/](../acceptance/) | Regression tests and native checks |
| Research | [research/notebooks/](../research/notebooks/), [research/results/](../research/results/), [research/verifier/](../research/verifier/) | Historical notebooks, results and reports |
| Assets and evidence | [data/](../data/), [models/](../models/), [manifests/](../manifests/) | Data, model materials and historical manifests |
| Local output | [artifacts/](../artifacts/) | Local runtime and experiment output locations |
| Documentation | [docs/](./), [docs/archive/](archive/) | Current guides and historical runbooks |

## Start here

- [Windows source setup](WINDOWS_EASY_SETUP.md)
- [Desktop architecture](WINDOWS_VOICE_ASSISTANT_APP.md)
- [Models and data](MODELS_AND_DATA.md)
- [Validation status](VALIDATION_STATUS.md) and [reproducibility](REPRODUCIBILITY.md)
- [Release gates](RELEASE_REVIEW.md)

## Compatibility and historical records

The current Python entry point is `python -m src.desktop_app.entrypoint`. Install from `requirements/desktop-app.txt`. Windows shortcuts are in `scripts/windows/`; invoke the scripts from there rather than using old root paths. V3.3 implementation now uses the package `src.integration.v33`.

Original notebook and result bytes have been retained under `research/`. Historic reports, notebook cells and immutable release manifests may refer to original paths or snapshots; use the matching original commit when reproducing a historical run. The original private repository still retains those paths and branch histories. The reference `release_launcher.py`, `release_health.py` and icon at the root are retained for the historical Windows installer contract; they are not the general source entry point.

The two superseded Persian guides were removed from the current organization tree; their historical commits and original repository remain intact. No current source release is approved for publication. Historical assets and full reachable history still require a privacy, rights and validation review.
