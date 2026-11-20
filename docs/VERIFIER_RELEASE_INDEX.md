# Verifier V3–V3.3 research release index (2026-11-12)

All lightweight reports and executable integration code are committed in this branch; source notebooks, complete scores and large weights remain in Google Drive. SHA256 hashes in the manifests bind the references.

| Stage | Drive source / run | Evaluation / output | Reproducibility state |
| --- | --- | --- | --- |
| V3 | [OneClick notebook](https://drive.google.com/file/d/1xiAVRtv5qa86rR4ORGvH-0bCugGDoHi1/view) | [summary](https://drive.google.com/file/d/1C9ay3v1a3aT1QBWyAjygOnBi8wrhCYuE/view) | Original synthetic fit, task overlay and temp scaling |
| V3.1 | [Task-gate notebook](https://drive.google.com/file/d/1WG7qm6j4xyCak3U0u2lEpRofAGDz8LPy/view) | [summary](https://drive.google.com/file/d/1h49OdVrdcpXjmxVyVCe7F4I0t1l5VEhy/view) | Selected overlay; synthetic PASS only; no OS evidence |
| V3.2 | [Evidence-policy notebook](https://drive.google.com/file/d/1lkeurZXGvQAEX4u1M5KbzutScc19hLX4/view) | [audit](https://drive.google.com/file/d/19w_y1XMJQNr7M1XILb1r1J2Wfyr11P8H/view) | 0/144 threshold pairs supported for auto-accept |
| V3.3 | [Runtime notebook](https://drive.google.com/file/d/1xJ9tFLYsykPJ0eUT1oau34Eecu2VB3XA/view) | [checkpoint smoke](https://drive.google.com/file/d/1ZuU2AKUIP7Yto40H90KriwSJSpPnnNN3/view) | 7/7 scripted cases, not live Qwen |

**Model lineage:** role-blend base SHA256 `531e3fdb4d8628c4c133abec3985b3ee61a7bef147c68350f552a544df73376e`; V3.1 task overlay SHA256 `7d757eed618dd7c6cbd603b0fb16dfe33e2a9ae492f30f07ce1659eba5f8cbf0`. Source Qwen adapter is tracked separately in Drive; it is not committed here.

### Results that must not be misrepresented

- V3.1 task head on *synthetic eligible final_test*: accuracy ~95.09%; semantic ~82.29%; final_test previously inspected and **not a new independent holdout**.
- V3.2 cross-split reanalysis of 5,169 saved V3.1 rows: 2,090 eligible, 144 threshold pairs, zero accepted for promotion to live auto-accept.
- V3.3 real-checkpoint scripted five-intent `q_sem`/`q_task` smoke is functional, but is **not** a prediction accuracy benchmark and does not run live Qwen.
- Registry unique exact alias validates a snapshot, not current Windows filesystem existence or app-launch rights. `FIND_FILE` task scoring unsupported.
- `execution_authorized=false` throughout these experimental releases.

Complete raw data remain in Working Master. Continue development and commits on **`integration/desktop-e2e-v1`** without creating more integration branches.
