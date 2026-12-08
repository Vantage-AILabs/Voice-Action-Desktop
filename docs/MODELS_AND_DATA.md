# Models and data — provenance and release register

The earlier clean source candidate excluded trained weights, raw datasets and offline installers. The integrated private organization repository retains historical research data and a model adapter archive; these are not approved release assets. All model selections must come from trusted, authorized releases. The base-model license does not establish redistribution rights for trained artifacts.

| Component | Runtime / format | Identity to verify | Release status |
| --- | --- | --- | --- |
| Whisper Control750 | CPU, CTranslate2 model.bin/config.json | Step 750, export metadata and archive/file SHA-256 | Rights and payload validation pending |
| DistilBERT T36-B | CPU, model/model.pt and tokenizer/config | Exact trained weights and vetted portable helper | Rights, trusted-weight integrity and helper parity tests pending |
| Qwen | CUDA NF4, Qwen3-4B-Instruct-2507 base and LoRA adapter | Base revision, adapter hash and local completeness | Rights and actual local-base identity verification pending; Hub revision pinned |
| R2 verifier | CPU, safetensors and encoder/tokenizer | R2 checkpoint identity; calibration/overlay compatibility | Rights and evidence review pending |

Consult the original source identities in PROVENANCE.md and historical packaging manifest in packaging/windows/release105/release-source-manifest.json. Those manifests do not prove possession or redistribution permission. Do not load arbitrary model archives; the validation-branch T36 loader uses repository-controlled Python instead of the selected folder's legacy helper. Test parity and model integrity before release. Do not publish models until the release-specific manifest and approvals are complete.

## Data and audio sources to verify

| Resource | Upstream reference | Pending action |
| --- | --- | --- |
| SLURP | https://github.com/pswietojanski/slurp | Verify text/audio license scope, actual splits and use; audio has noncommercial terms |
| EdAcc | https://doi.org/10.7488/ds/7914 | Verify exact release and applicable terms if used |
| MUSAN | https://www.openslr.org/17 | Verify actual noise subset and attribution if used |
| Kokoro | https://huggingface.co/hexgrad/Kokoro-82M | Verify exact weights, voice assets and generated-audio terms if used |
| MeloTTS | https://github.com/myshell-ai/MeloTTS | Verify code, weights, voices and generated-audio terms if used |

This is a source-review register, not a claim that all resources were used for final training. Do not distribute raw speech or private data without clearance. Prefer official source links and preparation instructions.

For each final artifact record: owner, source URL and immutable revision, license and notice, training data/split manifest, consent and restrictions, artifact format/size/SHA-256, intended use, redistribution decision, approver and date. No entry is approved yet. Actual training manifests and independent benchmark data are required in Phase 6.
