# Stage 01 — Standalone Neural Q_sem/Q_task Challenge (one Colab notebook)

**2026-11-20. Notebook successfully constructed, source/label generator locally tested, and uploaded to the user's Google Drive. The GPU inference has NOT been run; do not claim benchmark accuracy yet.**

## Colab
- [Open One-click Notebook](https://colab.research.google.com/drive/1An2boB-I2zTAuI4YhR2Xxft6hQxEGZvU)
- [Verified Drive file](https://drive.google.com/file/d/1An2boB-I2zTAuI4YhR2Xxft6hQxEGZvU/view)
- Drive path: `MyDrive/Colab Notebooks/V3_STAGE01_ONE_CLICK_NEURAL_CHALLENGE_20261120.ipynb`
- Local notebook SHA256: `dac12bb189518e94c959a1f35d3cfa5d0def62ccac0ef29a044062c15c90798a`
- Embedded code SHA256: `ee4ce3faf035d3ae9ab4cbc1b9dafcbf212f3d4da3df9f0cece01a64a841f2dc`.

Run **Runtime → Change runtime type → T4/L4/A100 GPU → Run all**. This is a standalone frozen-model evaluation: NO Qwen/T36/Whisper inference, no private Github access token, no new model training, and NO Windows OS execution. It loads the **already trained** full dual-head verifier release from the existing Google Drive at:
`MyDrive/Whisper-Powered-Voice-to-Action-Desktop-Assistant/02-experiments/verifier/02-runs/V3_FULL_DualHead_Colab_20261120_R1_portable.zip`
and SHA-checks the exact full checkpoint `f8a641248eeb68946bccbb041a1840801edc0785def40e360120a4623b7d4a33`.

## What is actually evaluated
The original 6,080 Qwen/T36 pipeline result is preserved unchanged. This SECOND benchmark uses frozen V2 **original goals** embedded with SHA proof and generates new **counterfactual** proposals from its 1,520 source families, keeping their six splits separate.

- **11,400 generated challenge rows**, 5 supported neural intents; **9,500 valid direct neural scoring rows**.
- **1,900 structurally malformed** challenge rows test the offline structural/alias/slot Guard proxy only and are not falsely counted as neural negatives. In addition, 1,140 generated texts from FIND_FILE/NO_ACTION/OOS are counted as presently unsupported by the five-intent neural head.
- The four Q_sem/Q_task target quadrants (1/1, 1/0, 0/1, 0/0) have explicit generated-goal supervision.
- Scenarios: correct proposal; mentioned-but-negated wrong entity; simulated ASR negation error; simulated virtual resource missing with explicit numerical existence evidence; SAME virtual failure with source/destination feature missing (intrinsically unobservable); COPY/MOVE wrong-intent swap; malformed missing required slot.
- **Important:** Guard comparison is a `v32_guard`-style structural/registry/span **proxy**, not actual OS safety or the full Windows executor. The simulated availability feature `source_exists`/`destination_exists` is **not currently supplied to the Neural Verifier in Windows runtime**; report present vs missing feature scenario separately.
- Never imply all 11,400 are neural observations, never conflate synthetics with human/real audio/Windows outcomes. The same source generator grammar as trained models is reused; the `final_test` family partition has already been seen by researchers, not a fresh independent natural blind test.

The notebook's **single full run** performs actual frozen inference, live batch progress and Drive resume, validates both head scores, prints confusion matrices and F1/Brier/ECE/false-accept Risk–Coverage by split/intent/scenario, computes separate research-only temperature and threshold recommendations from `temperature_calibration` and `policy_tuning` splits, tests unchanged `final_test`, compares Guard-only with Guard+Neural, writes errors and conservative synthetic challenge gate.

**No auto training.** Recalibration is the only automated correction; if new errors require fine-tuning architecture/heads, the notebook produces `REPAIR_PLAN.json` rather than making up a successful validation.

## Resumable Drive output

```text
MyDrive/Whisper-Powered-Voice-to-Action-Desktop-Assistant/02-experiments/verifier/02-runs/
  V3_STAGE01_STANDALONE_NEURAL_CHALLENGE_20261120_R1/
    RUN_LOCK.json
    CHALLENGE_MANIFEST.json
    CHALLENGE_CASES.jsonl
    NEURAL_RESULTS.jsonl
    FINAL_REPORT.json
    REPAIR_PLAN.json
    SUMMARY.md
    RISK_COVERAGE_SEM.png
    RISK_COVERAGE_TASK.png
  V3_STAGE01_STANDALONE_NEURAL_CHALLENGE_20261120_R1_RESULTS_READY_FOR_WINDOWS.zip
```

Download ZIP, extract in local `artifacts/local/v3/verifier/stage01-standalone-challenge-20261120-R1/`, and preserve original Colab 6,080 run. Only a sanitized research summary/hash should be committed to GitHub. Stage 01 closes in the **synthetic-neural** scope only if predeclared Challenge criteria pass; stage 02 is the controlled real Windows Task Benchmark and still remains necessary for operational task outcomes.

## Local checks performed before delivery
- Jupyter nbformat JSON schema validation and compile of all code cells: PASS.
- Entire 1,520-family generator: PASS, 11,400 rows / 9,500 neural / 1,900 malformed.
- Every generated row's 24 numeric feature layout, family-split lineage and 4 y_sem/y_task quadrants: PASS.
- Complete-report functions using deliberately simulated logits (NOT model results): PASS.
- Fake neural inference API with 131 rows, Drive-like line append and interrupted-run resume: PASS.

**User must run the actual trained checkpoint on GPU via linked Colab.** No results from this Challenge have been produced or claimed at authoring time.
