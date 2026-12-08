# Voice Action Desktop

Private review candidate derived from Desktop 1.0.5. The project turns English
audio or text into a proposed Windows action using Whisper ASR, intent and BIO
slot extraction, entity resolution, and a confirmation and execution layer.
The dual-head Verifier provides research diagnostics where supported.

The Qt entry point is `python -m src.desktop_app.entrypoint`. Use Windows x64
and Python 3.11, install the desktop requirements into a virtual environment,
then select authorized compatible local releases in **Models**. See
[build and validation notes](docs/RELEASE_REVIEW.md) and the
[Persian user guide](docs/WINDOWS_USER_GUIDE_FA.md). The upstream model links
in the UI describe base projects. Trained project checkpoints require separate
authorization and remain outside this source snapshot.

See [team contributions](CONTRIBUTORS.md) and [source provenance](PROVENANCE.md).
