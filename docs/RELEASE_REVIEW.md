# Historical release review

This checklist records the original clean export review. Its decisions apply to that snapshot. See the [release inventory](RELEASE_NOTES_1.0.5.md) for the published source and the existing Windows installer, and [license scope](../LICENSE_STATUS.md) for distribution terms.

| Gate | Status / required evidence |
| --- | --- |
| Source selection | Approved as starting baseline; final export inventory pending |
| Security | T36 trusted-helper and Qwen Hub pin source changes implemented; parity, local identity, negative tests, vulnerability scan and final secret scan pending |
| Privacy | Temporary audio and local logs documented; native cleanup/network verification pending |
| Source rights | Rights-holder and university/course IP review; final LICENSE pending |
| Attribution | AUTHORS, CONTRIBUTORS and CITATION drafts; team confirmation pending |
| Models/data | Exact manifests, rights and consent approvals pending |
| Binary redistribution | Exact SBOM, notices, DLL licenses and signing checks pending |
| Native Windows | CPU/CUDA, all supported actions, clean install/uninstall and offline acceptance pending |
| Research | Independent evaluation and release-matched metrics pending |
| Public release | Not authorized |

The general launcher builder is python packaging/windows/build_bundle.py. Offline Lite and Full 1.0.5 use the separate packaging/windows/release105 builder and require original R2 stages, locked wheels, models, Inno Setup and accepted WAV fixtures. Neither installer is reproduced by this source snapshot alone.

Preserve historical installer hashes and source provenance; produce a distinct final export inventory and release receipt once fixes are merged and tests run. Do not label an old installer as matching a new source commit without verification.

Finalize release version, public repository URL, release date and DOI only from actual approved artifacts. Keep software and paper citations separate. See [reproducibility](REPRODUCIBILITY.md), [license status](../LICENSE_STATUS.md) and [third-party notices](../THIRD_PARTY_NOTICES.md).
