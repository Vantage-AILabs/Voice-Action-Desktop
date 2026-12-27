# Voice Action Desktop 1.0.5 for Windows

Look for **windows-v1.0.5-offline** on the [Releases page](https://github.com/Vantage-AILabs/Voice-Action-Desktop/releases). If only the earlier online installer appears, the offline assets are unavailable. The earlier release uses a different source revision.

| Edition | ZIP size | Models | Recommended RAM |
| --- | ---: | --- | ---: |
| Lite | 2.10 GiB | Whisper, DistilBERT T36 and verifier on CPU | 8 GiB |
| Full | 10.35 GiB | Lite models plus Qwen on compatible NVIDIA GPUs | 16 GiB |

Use Windows 10 22H2 or Windows 11 x64. Whisper runs on CPU in both editions. Full checks CUDA 12.8, compute capability 6.0 or above, 4 GiB of free VRAM and an NF4 operation before enabling Qwen.

## Download and verify

The offline ZIPs exceed the size limit for individual GitHub release assets. Save the [Python downloader](../scripts/windows/download.py) in an empty folder or use the copy in the offline release. With Python 3.10 or newer, run one command in that folder.

```powershell
py download.py Lite
```

For Full, replace Lite with Full. The script downloads the numbered parts in order, verifies the complete ZIP against the SHA-256 below and stops before installation. It requires no GitHub login. For manually joined packages, verify the archive before extracting it.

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
