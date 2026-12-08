# Release review

Source review only. Team approval of code and asset redistribution, attribution,
and release metadata is pending.

- Proposed license for team-owned code: Apache-2.0, after the rights holders
  approve it. Then add the official text as root `LICENSE` and include applicable
  upstream and binary notices. Track assets separately in an SPDX SBOM and a
  redistribution register. Approve an alternative with the same review if needed.
- The launcher/package builder is `python packaging/windows/build_bundle.py`.
  It builds a Windows launcher and ZIP and requires runtime setup. Build 1.0.5
  Lite and Full through the separate Inno Setup entry point, which needs the
  original R2 staged inputs, wheels/models, compiler and accepted WAVs. The
  tagged source alone does not reproduce either existing offline archive.
- Provide team-approved locked inputs with SHA-256 and upstream revisions, validate
  clean Windows x64 CPU and supported CUDA installs, and record the exact source,
  asset digests, signed installer status and native acceptance results before release.
- Evaluate ASR on an independent consented or approved split, NLU intent and BIO
  slots including joint accuracy, verifier calibration/risk–coverage and unknowns,
  and native postconditions independently for each action. Include live microphone,
  denied and stale targets, conflicts, and CPU/GPU plus offline/no-network cases.
- Approve software authors, names and order, ORCIDs and affiliations. Finalize the
  version, public repository URL, release date and version DOI in `CITATION.cff`
  once assigned. Cite the software and paper separately in the paper and README.
