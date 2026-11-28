# V3 Stage 01 R2 — Actual Colab results audit (2026-11-20)

**Status:** R2 corrective fine-tuning and all five available neural evaluation JSONL splits completed. ZIP CRC PASS, row and candidate checkpoint-ID consistency PASS. Report's confusion matrices directly recomputed from R2 raw head logits, calibrated temperatures and selected thresholds **MATCH EXACTLY** in the fresh holdout, previously inspected final test and verifier-reserve splits.

**Uploaded source**: `V3_STAGE01_QSEM_QTASK_REPAIR_20261120_R2_RESULTS_READY_FOR_WINDOWS.zip` (11 files, no model weights included). The candidate portable checkpoint is a **separate file already available in Google Drive**: `V3_STAGE01_QSEM_QTASK_REPAIR_20261120_R2_CANDIDATE_VERIFIER_PORTABLE.zip`. Its internal model bytes were **not** audited here; reported candidate model SHA is `7332cb41790fa7baa93289855d2c35d939c5fad36f806b0096a06758da8f7732`. Original R1 SHA is `f8a641248eeb68946bccbb041a1840801edc0785def40e360120a4623b7d4a33`.

## Frozen actual training outcome
Four predetermined R2 training epochs completed; best selected on `model_select` = epoch 4 (selection BCE 0.9833765). Synthetic corrected data contract: observable request; simulated visible source/destination existence; unavailable resource evidence becomes task **UNKNOWN**, not an arbitrary binary false.

## Fresh synthetic family-disjoint holdout (N=4080)
| Metric | Original R1 | R2 |
|---|---:|---:|
| Semantic accuracy (n=4080) | 82.11% | **92.65%** |
| Task accuracy (n=3600 labeled; 480 UNKNOWN) | 67.89% | **95.00%** |
| Semantic FP | 308 | **0** |
| Task FP | 959 | **0** |
| Semantic FN | 422 | **300** |
| Task FN | 197 | **180** |
| Semantic Brier | 0.18768 | 0.07353 |
| Task Brier | 0.26737 | 0.05049 |
| Semantic acceptance coverage | 61.91% | 57.35% |
| Task acceptance coverage (labeled) | 67.83% | 41.67% |

Thresholds: R1 sem=0.9/task=0.5; R2 both=0.5, selected on `policy_tuning`. R2 research-only temperatures sem **0.0500002** (near minimum limit; strong saturation warning), task 1.13690.

**CRITICAL per-intent fresh test flaw:** R2 COPY_FILE semantic accuracy **68.75%** (300 FNs, 0 FPs), task accuracy **78.57%** (180 FNs, 0 FPs). Distinct fresh text variants reveal **systematic** failure, not random: on `COPY_FILE`, among 600 sem-positive examples, **variant 0: 0/300 accepted, variant 1: 300/300 accepted**; among 360 task-positive examples, **variant 0: 0/180, variant 1: 180/180**. Investigate the actual variant-0 phrasing and tokenization; the uploaded results ZIP includes logits and case IDs but **does not include `R2_CORRECTED_CASES.jsonl` or the actual sentence/feature input**, so root cause cannot be established solely from this ZIP. Four other intents happen to show 100% synthetic accuracy on this particular fresh templated set; do not generalize.

## Additional held-out audits
| Split | Q_sem accuracy | Q_task accuracy | Q_sem FP | Q_task FP |
|---|---:|---:|---:|---:|
| Fresh synthetic holdout | 92.65% | 95.00% | 0 | 0 |
| Verifier reserve | **96.89%** | **93.43%** | 0 | **77** |
| Previously inspected final test (not clean blind) | **96.96%** | **94.00%** | **29** | **54** |

Remaining Task FPs in reserve are all 77 from **observable resource-missing** scenarios. In previously inspected final, Task FPs = **25 observable resource-missing** + **29 observed-negated-action**. Semantic FPs on inspected final = **29 observed-negated-action**. The absence of FPs on the fresh synthetically generated templated holdout is not proof of zero production false accepts.

**Runtime gap:** Existing Windows Verifier runtime does NOT supply trusted actual source/destination file-existence features the same way R2 synthetic examples do. Must connect trusted read-only OS evidence or mark Task evidence missing; never fabricate values. Synthetic PASS gate is not equivalent to validating real Windows task outcomes.

## Decision
The notebook records `stage01_quality_gate.gate = PASS_SYNTHETIC` and there is clear, reproducible, substantial improvement on same new challenge cases. **Accept Stage 01 *R2 experimental candidate and synthetic-domain progress*, not blanket ready-to-deploy accuracy.** Prior to switching Windows default Verifier, examine systematic COPY_FILE fresh variant-0 false rejects, confirm model portable ZIP integrity, and establish evidence compatibility. Stage 02 controlled Windows Task Benchmark can be designed concurrently; existing user data/runner not rerun.

Raw upload ZIP file hash of `EVALUATION_REPORT.json`: `db7a3eedd02a8fe5892f9f82b783d3f8ff2a755223aa5f704c7228e884cfefea`, `R2_FRESH_SYNTHETIC_HOLDOUT_LOGITS.jsonl`: `1c02e9a3131f55ac1a4f4c1ffc0c3040ce3f415dc5654429fc8b2778d9dc5d0d`.

**Do not invent deployment validation or auto promote; keep both neural heads active for observational/research scores and retain separate hard checks and user confirmation.**
