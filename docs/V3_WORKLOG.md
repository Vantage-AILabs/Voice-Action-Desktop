# V3 Persistent Worklog & Evidence Register
This file is the durable continuity index for V3. Future session work should start by reading:
1) `docs/V3_MASTER_PLAN.md`
2) `docs/V3_VERIFIER_EVIDENCE_PROTOCOL.md`
3) this worklog, plus linked run artifacts.
Add entries chronologically; never silently rewrite experimental results. When changing interpretation, append a dated correction.

## Entry V3-0001 — 2026-11-19 — Branch and research/product scope lock
**Type:** project setup, evidence planning only
**Branch:** `v3`
**Branch base SHA:** `980ac693806c1e9cb364c901c068e0167816bcd1`
**Reason for base:** descends from V2 product branch and includes original pre–Train T36 Calibration Lab, corrected 256/800 synthetic benchmark infrastructure and revised Entity/Safe Abstention/Unsafe Selection metrics. Does not import subsequent T36 training experiments.
**User priorities:** freeze current DistilBERT NLU and cease NO_ACTION/OOS retraining; Qwen default with user-selectable T36; complete real Verifier, especially Q_task; retain product/research split, restore proposal PySide6+SQLite, record all future experiments. Await explicit user confirmation before executing Stage 1 tests/changes.
**Proposal anchors:** Original Project 13 report sections 3.3 (semantic/task heads, calibration, utility, safeguards), 4.3 (12 numerical features/missing flags, public SLURP vs Desktop 8/5), 4.6 (upstream freeze, group split and independent test).
**Evidence status:** BRANCH_CREATED + PLAN_COMMITTED; no new weights trained, no new local model benchmark or Windows UI acceptance.
**Files:** `docs/V3_MASTER_PLAN.md`, `docs/V3_VERIFIER_EVIDENCE_PROTOCOL.md`, `docs/V3_WORKLOG.md`.
**Next gate:** user approval to start Stage 1 (Qwen-first selection + old Lab paths/config + non-executing smoke, baseline evaluation).
**Known blocker:** local model paths and actual Qwen/CUDA inference on user computer not verified this session. No independently calibrated live Q_task labels/results.

## Required template for every subsequent entry
```markdown
## Entry V3-XXXX — YYYY-MM-DD — <short, concrete change>
**Track:** Product / Research / Shared
**Stage + original-issue IDs:**
**Why:**
**Branch/commit and parent SHA:**
**Exact model IDs/SHA (ASR, Qwen, T36, resolver, verifier):**
**Input manifest/hash/family split/profile/license:**
**Run ID, UTC timestamp and environment/device/seed:**
**Changes made:**
**Tests and gold-label protocol (human/ASR/synthetic; never conflate):**
**Metrics with numerators/denominators (including failures/latency):**
**Artifacts/CI/Drive or local evidence paths:**
**Gate passed? Evidence category and limitations:**
**Next:**
```
Training and benchmark run directories are immutable and separate. Outputs should be versioned and privacy-filtered; no raw user voice/audio/private workspace paths in GitHub.
