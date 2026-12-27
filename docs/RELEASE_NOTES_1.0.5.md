# Voice Action Desktop 1.0.5 for Windows

[Windows 1.0.5 offline packages](https://github.com/Vantage-AILabs/Voice-Action-Desktop/releases/tag/windows-v1.0.5-offline) · [Download helper](https://github.com/Vantage-AILabs/Voice-Action-Desktop/releases/download/windows-v1.0.5-offline/download.py) · [SHA-256 checksums](https://github.com/Vantage-AILabs/Voice-Action-Desktop/releases/download/windows-v1.0.5-offline/SHA256SUMS.txt)

The [earlier online installer](https://github.com/Vantage-AILabs/Voice-Action-Desktop/releases/tag/windows-v2026.11.21.1) belongs to a different source revision.

| Edition | ZIP size | Models | Recommended RAM |
| --- | ---: | --- | ---: |
| Lite | 2.10 GiB | Whisper, DistilBERT T36 and verifier on CPU | 8 GiB |
| Full | 10.35 GiB | Lite models plus Qwen on compatible NVIDIA GPUs | 16 GiB |

Use Windows 10 22H2 or Windows 11 x64. Whisper runs on CPU in both editions. Full checks CUDA 12.8, compute capability 6.0 or above, 4 GiB of free VRAM and an NF4 operation before enabling Qwen.

## Download and verify

The offline ZIPs exceed the size limit for individual GitHub release assets. Save the [Python downloader](https://github.com/Vantage-AILabs/Voice-Action-Desktop/releases/download/windows-v1.0.5-offline/download.py) in an empty folder and keep its name as `download.py`. With Python 3.10 or newer, run one command in that folder.

```powershell
py download.py Lite
```

For Full, replace Lite with Full. The script downloads the numbered parts in order, verifies the complete ZIP against the SHA-256 below and stops before installation. It requires no GitHub login. The downloader may stay on the same line while it transfers a large part. Keep the terminal open until it prints `Verified`. If the connection fails, rerun the command in an empty folder. The helper starts from the first part on each attempt.

### Manual download without Python

Open [release assets](https://github.com/Vantage-AILabs/Voice-Action-Desktop/releases/tag/windows-v1.0.5-offline) and save all numbered parts for **one** edition together with their original names. In Command Prompt, change to the folder and run the matching command. Start with a folder that contains no assembled ZIP.

```bat
copy /b VoiceActionDesktop-1.0.5-Lite-x64.zip.part001+VoiceActionDesktop-1.0.5-Lite-x64.zip.part002 VoiceActionDesktop-1.0.5-Lite-x64.zip
```

```bat
copy /b VoiceActionDesktop-1.0.5-Full-x64.zip.part001+VoiceActionDesktop-1.0.5-Full-x64.zip.part002+VoiceActionDesktop-1.0.5-Full-x64.zip.part003+VoiceActionDesktop-1.0.5-Full-x64.zip.part004+VoiceActionDesktop-1.0.5-Full-x64.zip.part005+VoiceActionDesktop-1.0.5-Full-x64.zip.part006 VoiceActionDesktop-1.0.5-Full-x64.zip
```

Allow enough space for both the parts and the ZIP. In PowerShell, run the command below, replacing Lite with Full if needed. Compare the output with the matching checksum below. If it differs, discard the ZIP and download the parts again.

```powershell
Get-FileHash .\VoiceActionDesktop-1.0.5-Lite-x64.zip -Algorithm SHA256
```

## Install

1. Close Voice Action and extract the complete ZIP. Keep Setup.exe and all Setup-*.bin files together.
2. Launch Setup.exe and follow the installer prompts.
3. Open Voice Action Desktop 1.0.5 from Start. Review application permissions and choose a workspace before testing commands.

To change editions, uninstall the current edition first. The packages correspond to the [1.0.5 source revision](https://github.com/Vantage-AILabs/Voice-Action-Desktop/commit/fdb553146ad52f6076397752096d66ecdb21b777). Later changes to main are separate.

## Package integrity

[Original release manifest](../packaging/windows/release105/release-source-manifest.json)

| Package | Bytes | SHA-256 |
| --- | ---: | --- |
| Lite | 2250569110 | 9480704f4b5705627849c61f00468a2897e9ec8a631659f8e3ca7de6efea5bec |
| Full | 11116575911 | 297969d4d7283450203c59528a4dce15eac4694ab217dfd9b75bce576fa4950d |

## Attribution and citation

Amirhossein Beigi, Barbod Borhani and Mansoureh Fahimi.
See AUTHORS.md, CONTRIBUTORS.md, CITATION.cff and CITATION.txt.

Original authorized team source is licensed under Apache-2.0; see
LICENSE_STATUS.md for scope and separately licensed materials.
