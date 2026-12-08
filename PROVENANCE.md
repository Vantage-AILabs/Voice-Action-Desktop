# Source provenance

| Scope | Original commit |
| --- | --- |
| Product source, tag `v1.0.5` | `fdb553146ad52f6076397752096d66ecdb21b777` |
| Team-history consolidation on `main` | `276d6042a67c1a39e65b49f206ae94f9c1ba819e` |
| ASR / Control750 | `b7eb071c5f515214d6370e46dac7b552bc60d787` |
| Unified NLU | `8fc67b393b71c54167b0940c14988c7ac5ab4b6e` |
| Verifier development/synchronization | `db184460f72e89aad478a2f68a16408747e0b399` |
| Desktop 1.0.3 | `5222373a28983420cf47368a7695d4eb20ab9062` |

A new Git root records the reviewed export. The existing private development
repository retains the original commit metadata, branch tips, and pull requests.
No historical commit authors were assigned to the export commit. The historical source inventory records the initial export's claimed source identities. It is not an inventory of later documentation changes.

## Documentation review

The review branch begins at clean export commit `1a579ea824f534cf4f701d5cf426ed343508f799`. Documentation edits are tracked as subsequent commits; no original development authorship is rewritten. Keep the historical source inventory and 1.0.5 installer manifest intact. Regenerate the final public inventory only after approved remediation and release selection. The initial manifest comparison identified line-ending differences and a genuine UI change; it does not establish binary equivalence. The original R2 build inputs and installer verification remain pending.

## Organization migration

The private integrated main commit `44eaefd221817f9ca84d0840cb9768df9b8af2a8` has three parents: original main, Desktop 1.0.5 and publication candidate. The identical commit and tree were verified in Vantage-AILabs/Voice-Action-Desktop after migration. All imported commit identities were retained, including the original contributors. No branch refs or pull requests from the original repository were deleted or transferred. The organization repository is a private collaborative copy, not a sanitized public export. The earlier manifests/source-inventory.json applies to the historical clean candidate, not the entire merged repository.

## Repository layout refactor

Root launchers and requirements have moved to scripts/windows and requirements; historical notebooks and results are grouped in research, and the V3.3 Python integration is now src/integration/v33. Old manifest paths and payload hashes describe their original snapshots and are intentionally unchanged. No historical author identities or source evidence were rewritten. The historical Windows installer reference files remain at their original paths where the package contract requires them.
