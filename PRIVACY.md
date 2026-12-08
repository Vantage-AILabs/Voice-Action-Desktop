# Privacy and local data handling — review draft

Voice Action Desktop is designed for local speech recognition, command interpretation and Windows execution. This describes inspected source, not an independently verified no-network guarantee.

## Data processed

| Data | Handling in the inspected source |
| --- | --- |
| Microphone audio | Captured into a temporary file, read in bounded chunks and normally closed after transcription; crash cleanup and OS storage behavior require testing |
| Text and ASR output | Used to interpret commands, resolve entities and display action previews |
| Workspace and application approvals | Stored locally in desktop configuration |
| Model selections | Local paths and device choices stored in configuration |
| Diagnostics and error logs | Local reports may expose paths, model identities, errors and other environment details |

The desktop application does not intentionally send command audio or text to a cloud inference service in the inspected runtime. Setup can contact package providers and the Hugging Face Hub for dependencies and a Qwen base model. Research utilities are separate and may fetch approved assets. Network behavior must be independently checked before making an offline/privacy guarantee.

## User controls

Use the microphone only when needed, cancel unwanted commands, and approve dedicated test folders rather than sensitive directories. Revoke app and workspace permissions in the interface. Do not share local configuration, raw recordings, logs, registry exports or screenshots containing personal data. Redact diagnostics before reporting problems.

## Publication and research

The earlier clean source candidate excluded raw recordings and private model checkpoints. The integrated organization repository retains historical research data and a model adapter archive; its contents and reachable history require a separate privacy and rights review. Any future collected speech or evaluation data requires documented consent or another appropriate lawful basis, approved retention and access rules, and separate redistribution clearance. Contributor names and profile links require team sign-off.

Open checks: temporary-file cleanup on cancellation/crash, network capture, retention/deletion instructions, final public-file and commit-metadata review. This draft is not a legal privacy compliance certification.
