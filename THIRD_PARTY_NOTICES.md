# Third-party notices — review register

This is an initial inventory, not a complete legal notice file or SBOM. Verify the exact versions, license texts, copyright notices and bundled native libraries before distribution. The current source review does not include third-party model weights or the offline installer payloads.

| Component | Upstream license or terms to verify | Source |
| --- | --- | --- |
| Whisper | MIT | https://github.com/openai/whisper |
| Qwen3-4B-Instruct-2507 | Apache-2.0 | https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507 |
| DistilBERT base | Apache-2.0 | https://huggingface.co/distilbert/distilbert-base-uncased |
| Faster Whisper | MIT | https://github.com/SYSTRAN/faster-whisper |
| CTranslate2 | MIT | https://github.com/OpenNMT/CTranslate2 |
| Transformers / PEFT / Accelerate | Apache-2.0 | https://github.com/huggingface |
| PyTorch | BSD-style; bundled components separate | https://github.com/pytorch/pytorch |
| bitsandbytes | MIT | https://github.com/bitsandbytes-foundation/bitsandbytes |
| PySide6 / Qt | LGPLv3, GPLv3 or commercial terms; module-specific | https://doc.qt.io/qtforpython-6/licenses.html |
| PyAV / FFmpeg | PyAV BSD; FFmpeg build-specific LGPL/GPL or other restrictions | https://www.ffmpeg.org/legal.html |
| NVIDIA CUDA | Version-specific EULA and redistributable components | https://docs.nvidia.com/cuda/eula/ |
| Microsoft VC++ runtime | Microsoft redistribution terms | https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files |
| Python | PSF license and bundled notices | https://docs.python.org/3/license.html |
| PyInstaller | GPL with distribution exception for generated programs; verify exact terms | https://pyinstaller.org/en/stable/license.html |
| Inno Setup | Version-specific license | https://jrsoftware.org/isinfo.php |

These entries are upstream leads, not a verified inventory of exact binaries. The release105 CPU and CUDA lock files record 46 and 47 hashed wheel entries respectively; test lock records six. Extract the actual wheels and installers to inventory every license and DLL, preserve required notices, assess source/relink obligations where applicable, and generate an SPDX or CycloneDX SBOM. Run a vulnerability scan against the same payload. No redistribution decision is recorded here.

Model and dataset rights are tracked separately in docs/MODELS_AND_DATA.md.
