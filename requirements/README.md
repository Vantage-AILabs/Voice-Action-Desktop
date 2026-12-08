# Python environments

| File | Purpose |
| --- | --- |
| [desktop-app.txt](desktop-app.txt) | General Windows desktop runtime |
| [asr-pilot.txt](asr-pilot.txt) | Optional ASR inference pilot |
| [desktop-prep.txt](desktop-prep.txt) | Desktop preparation utilities |
| [verifier-pilot.txt](verifier-pilot.txt) | Historical verifier pilot specification |
| [local.txt](local.txt) | Historical placeholder; not an installable dependency list |
| [train.txt](train.txt) | Historical empty training placeholder |

Use the desktop file for the application. Research environments need their own validated versions; the older pilot files are preserved as evidence and are not all tested. The offline Windows wheel locks remain in packaging/windows. Install an appropriate PyTorch CPU/CUDA wheel separately.
