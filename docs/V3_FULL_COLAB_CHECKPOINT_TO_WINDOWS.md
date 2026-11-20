# V3 trained Colab Q_sem + Q_task -> Windows Model Lab (2026-11-20)

**Status:** Five GPU epochs FINISHED, selected checkpoint epoch **2**, the full encoder and BOTH heads changed, and the saved full neural checkpoint was reloaded with identical logits. This is not a claim of Windows deployment validation, only of training/reloading an actual model. Inference of this final trained checkpoint in the user's Windows runtime still needs to be run on the user's PC.

## Grounded outputs saved in Google Drive

Training notebook: https://colab.research.google.com/drive/1EeVSDEqJSl94PEdUlHF4FwgyZSNpo-k3

Full release: https://drive.google.com/drive/folders/18VMTvWEEEUl-iFpU2wIgRjhAFbtc1JIe

**Portable ZIP** (extract on Windows): https://drive.google.com/file/d/1kJ7EvXUtpSeHYl2YTdr_CaNntwxWVDXv/view

ZIP SHA256 (from completed notebook): \`f837d5d4ff8014057cf94dd87b3d0ac0c5a4382572fe1415438288a7e47f417e\`

Full model file SHA256: \`f8a641248eeb68946bccbb041a1840801edc0785def40e360120a4623b7d4a33\`

Full release contains \`model.safetensors\`, \`tokenizer/\`, \`encoder_config/\`, \`TRAINING_COMPLETE.json\`, \`TWO_HEAD_RELOAD_VERIFIED.json\`, \`FINAL_REPORT.json\`, \`SYNTHETIC_CALIBRATION_ONLY.json\`. Read-only SHA, schema, training flags and research-only calibration guard protect the new loader from silent artifact swaps.

The test report is clearly **generated synthetic**: 1,520 generated original goal seeds and 6,080 programmatic semantic candidates plus virtual-resource failures. The training run does NOT contain actual local Qwen/T36 predictions, real ASR, observed Windows task successes or human-author original requests. On final synthetic split the research-only values are:
- Q_sem NLL \`0.152279\`, Brier \`0.030715\`, ECE \`0.096834\`, threshold \`0.9\`, accepted \`345/630\`, zero proxy false accepts in that selected subset.
- Q_task NLL \`0.048887\`, Brier \`0.008976\`, ECE \`0.025063\`, threshold \`0.5\`, accepted \`156/540\`, **6 proxy false accepts**, conditional proxy risk \`6/156 = 3.85%\`. The 90 task-unknown final examples are excluded from task-class metrics. This is NOT deployment risk.

## What was added to V3 Windows source

- \`src/verifier/full_research_runtime.py\` loads the COMPLETE new weights directly, checks lineage and score-domain flags, binds a new registry to the same loaded model and computes **both** Q_sem and Q_task logits on actual observed text + proposal + runtime evidence. It enforces existing request/slot/exact-ID proof and leaves unknown OS-existence features **masked**, never inventing an OS success signal.
- \`src/desktop_app/models.py\` auto-detects the new release by \`FINAL_REPORT.json\`; old V3.1 base + task-overlay stays supported. The new release requires ONLY its folder; old overlay/calibration GUI fields may remain blank.
- \`src/desktop_app/gui.py\` labels the two old fields as **V3.1 legacy only**. \`src/desktop_app/verifier_diagnostics.py\` labels the new profile.
- \`tests/desktop_app/test_v3_full_colab_verifier.py\` checks hash locks, nondeployable flags, bound two-head inference on a fixture and OS-neutral model reuse.
- All research scores remain advisory. \`task_head_validated=false\`, \`execution_authorized=false\` and the existing deterministic executor's preflight and confirmation remain separate. **The model is trained; real-world calibration and authorization are not.**

## Exact operator steps (GitHub Desktop, no re-training)

1. Leave any existing \`v3_synthetic_auto\` run alone. In GitHub Desktop, select \`v3\` -> **Fetch origin** -> **Pull origin**. The new integration code does NOT change the running inference script or its output files.
2. Download the **portable ZIP** link above in the browser and extract its contents to a **new, separate** folder, for example \`%LOCALAPPDATA%\VoiceActionAssistant\models\verifier-v3-full-colab-R1\`. Do not overlay the older \`verifier-role-blend\` folder or task-overlay.
3. Use your existing confirmed model Python, in PowerShell opened in the checked-out repository:
   \`\`\`powershell
   $modelPython = (Get-Content "$env:LOCALAPPDATA\VoiceActionAssistant\runtime-location.json" -Raw | ConvertFrom-Json).python
   & $modelPython -m src.desktop_app.entrypoint
   \`\`\`
   This launches the updated **source GUI**. An already installed EXE is a frozen old build and does NOT automatically update just because GitHub Desktop fetched new source. Rebuild installer separately when ready to ship.
4. In **Model Lab -> Verifier**, use **Choose folder** and select the extracted folder containing \`model.safetensors\` and \`FINAL_REPORT.json\`; leave **legacy task overlay** and **legacy calibration** blank. Set Verifier device to **CPU** if the active Qwen dataset run is using GPU. Press **Inspect** (full SHA) and **Load** or **Save/Load Daily** according to UI. If both NLU models are running simultaneously and GPU memory is low, don't start a second Qwen until memory becomes available. The verifier itself supports CPU.
5. With NLU and Workspace Approvals loaded, run ONE normal grounded text/microphone command (not an additional 6,080-case benchmark), and inspect the **Verifier [research only]** status and the Observation trace. The result should include \`semantic_logit\`, \`task_logit\`, \`q_sem\`, \`q_task\`, \`task_head_validated=false\`, and a model SHA starting with \`f8a641\`. Because real OS existence is not verified as a model feature, task scores are only synthetic-domain research diagnostics.
6. Preserve existing Windows safety: do not auto-accept based on these proxy probabilities. Future research work: capture full *real* parser proposals/features, compare against independent goal/postconditions, fit production-calibrated thresholds, and update policy with checked evidence. None of this requires re-training the already finished synthetic checkpoint to show both head computations locally.

**Important:** Loading full checkpoint in the newly pulled SOURCE is different from launching your old installed EXE. If the old EXE only prompts for a task overlay, that is expected; use the updated source runner above or rebuild an EXE after source integration.
