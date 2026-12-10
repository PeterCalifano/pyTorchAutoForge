# PTAF research extensions — revised planning addendum

Status, 2026-12-10:

- State: open. Planning only. The owner's design review (E01) is pending.
- Done: E00, the design refresh of 2026-11-07. Nothing is implemented.
- Depends on: the owner's review of this design, and a stable training engine baseline. The engine rework
  plan (`ptaf_training_engine_rework_plan.md`, on hold) changes the engine API that the contracts below
  refer to: for example `TaskAdapter` becomes `Task`, and `CheckpointConfig`, `run(resume=...)` and
  `load_training_state` replace the recovery API. E01 must rebase this design on that plan.

Updated 2026-11-07 after inspecting the current isolated training implementation and canonical plan. **Planning only; design review and implementation approval remain pending.** It neither applies the old amendment nor changes the implementation owner's plan, goals or detector decisions.

## Accepted direction

The owner confirmed all four choices:

| Decision | Required outcome |
|---|---|
| P01 | Independently usable precision, optimizer-update, metrics and checkpoint services; ordinary Python loops need no managed trainer or subclass. Managed training uses those same services. |
| P02 | Both episodic-reset and persistent ordered-stream adaptation, separately qualified and distinct from ordinary validation. |
| P03 | Working teacher/student and adaptation recipes with integration tests, not just future interfaces. |
| P04 | First realistic consumer: existing frame centroiding, using teacher/student regression and geometric-consistency adaptation. Generic structured/sequence/non-centroiding coverage remains required. |

The intended architecture remains narrow services and functions, optional session composition, then managed drivers. Do not replace `ModelTrainingManager` with an equally broad mandatory session. Computational changes use explicit task/update policies; hooks are primarily observational. Keep one optimizer and one device as the initial implemented scope, with honest boundaries for closures, multiple optimizers and distributed execution.

## What changed since the November 6 proposal

This addendum supersedes the dated implementation-status assumptions of the November 6 proposal and of its unapplied plan amendment. Rebase a future executable plan against the actual adopted baseline.

The engine source studied here is on branch `feature/generic-training-engine`, base commit `5fd58b123ef0`, with uncommitted work at the time of this addendum.

Source anchors below refer to the files of that branch as read on 2026-11-07. Recheck the source and the tests before any edit.

| Current evidence | Revised interpretation and action |
|---|---|
| `engine.py:235-363` still exposes whole-epoch training/evaluation and keeps forward/window/update coordination private. `phase.py:20-66` still takes an engine. | The independent-service extension is still needed. Extract existing mechanisms with parity; do not reimplement generic objectives or introduce a second loop implementation. |
| `updates.py:35-66` already provides commit/abort notification and an update policy; `engine.py:311-327` orders counter, `after_update`, then adapter listener. | Preserve that ordering during extraction and make operation ownership explicit. It is a foundation for EMA, not complete teacher-role support. |
| `phase.py:30-32` still puts all auxiliaries in the phase's training mode. | Per-module modes and buffer/update policies remain necessary for teachers. Parameter freezing, input autograd and target detachment must be separate. |
| `modes.py:62-101` still isolates primary buffers and auxiliary/registered state, without primary parameter/optimizer snapshots. | Keep evaluation observational. Add a separate adaptation driver and explicit reset/carry semantics rather than mutating validation. |
| Public model/recovery functions still take `TrainingEngine`: `artifacts.py:309,390`, `recovery.py:301,423`. | Extract explicit model/state-bundle inputs while retaining current dependency prevalidation, fresh-stage defaults, fidelity labels and BEST distinctions. |
| `examples/space_segmentation/task.py:33-111` supplies native SegFormer inputs, support-counted cross entropy and worker policy checks. Its training path constructs an engine/plan runner (`training.py:299,395`). | Reuse the existing transformer/segmentation example as a second consumer and a managed/manual parity case. Do not schedule a duplicate generic transformer example as though none exists. |
| `examples/motion_field/task.py:39-171` supplies observed-pair self-supervised losses and explicit temporal state/reset/detach; its training path uses an engine/runner (`training.py:196,265`). | Reuse this temporal example for extraction regressions, especially full BPTT, TBPTT and state isolation. Explicit clip resets are not evidence of persistent TTA support. |
| `pyTorchAutoForge/py.typed` now exists; the canonical plan reports installed typing and later recovery/QAT corrections. | Preserve current packaging/type gates. Do not reopen the old installed-typing decision or treat metadata as missing. Source typing and installed-package typing remain distinct checks. |
| Current supervised frame `adapter.py:144-224` still consumes labels, constructs conditioning from label fields and computes residuals. | First frame TTA still needs an observation-only adapter. Hidden target coordinates/priors cannot pass through the adaptation payload. |

The canonical engine plan on that branch reports bounded segmentation and MemFlow integration results, including parameter/gradient and recovery checks. This refresh inspected code and documents; it did not repeat those tests or certify their scientific quality. Those receipts are reusable baseline evidence, with new tests required where extraction changes behavior.

The eventual implementation must use an agreed stable baseline. A successful service extraction does not mean that the open trained-QAT accuracy gate is solved.

## Refined extension contracts

1. **Public services and research control.** Precision scopes, update groups, reductions, metrics and model I/O can be used independently. Optional lifecycle/session composition supplies additional guards. Managed and manual paths invoke the same primitives. Expose enough operations to change inputs, losses, augmentation application and gradient policies without editing PTAF. Keep settings changes at approved epoch/stage boundaries and preserve prefetch/source policy versions.
2. **One owner for each side effect.** Make group finish/skip explicit. Keep zeroing, backward, unscale/clip, optimizer/scaler step, counters and ordered participants under one declared owner. Source consumption differs from optimizer success. Failure after weights change invalidates continuation; it is not atomic rollback. Raw PyTorch escape routes remain possible but cannot silently claim coordinated recovery guarantees.
3. **Teacher/student roles.** Support fixed and EMA teachers plus trainable projections with one optimizer. Separate parameters, forward autograd, mode, buffers, target detach and artifact selection. Permit input gradients through frozen references. EMA updates follow successful student steps with explicit mappings; reject undeclared QAT/EMA mappings and never average integer counters. Rebind after stage graph replacement. Bound/version caches and replay.
4. **Adaptation protocols.** Explicitly declare prediction order, observation unit/lookahead, labels, mutable state, budgets and reset/carry policies. Episodic reset restores required parameters, buffers, optimizer/scaler, teacher/replay, temporal state, algorithm RNG and local schedule/EMA progress. Lifetime reporting and source progress remain separate. Persistent streams retain declared state. Buffer-only updates are adaptation events, not optimizer commits.
5. **Continual learning.** Keep bounded replay, eviction/sampling RNG and delayed-label identity explicit. Ordinary supervised continual updates and unlabeled TTA are different protocols. A replay store that acts as a source must meet the applicable replay contract for exact continuation; split mixed raw-data/model-derived state for BEST/recovery.
6. **Frame reference recipes.** Start with a pinned frame teacher/student regression case and an EMA consistency case. For TTA, paired geometric transforms compare predictions in a common coordinate system using observation-derived validity. Score outside adaptation on fixed IDs; distinguish pre/post-update predictions. Controlled ordered independent frames are a stream fixture, not a physically qualified motion sequence. Meaningful updates must be demonstrated; zero-support/no-op runs do not pass as adaptation.
7. **Ownership and limits.** PTAF owns generic mechanics/QAT preparation/export; consumers own geometry, labels, radiometry, objectives, reconstruction and scientific evaluation; ptaf-deploy owns target conversions/runtime/kernels. Initial TTA runs on trainable PyTorch graphs, not converted inference artifacts. LBFGS/SAM closures, higher-order optimization, multi-optimizer/distributed execution and on-device TTA need their own implemented contracts and tests before support claims.

An external design review of the November 6 proposal supports this architectural direction. It did not review this addendum.

## Revised staged checklist

- [x] **E00 — Bootstrap/design refresh:** record P01-P04, inspect current core and new consumer examples, preserve source evidence and write this main-folder addendum.
- [ ] **E01 — User review and baseline adoption:** review the design, then reconcile against the implementation owner's adopted source/schemas and current decisions. Regenerate the plan amendment only after approval; preserve owner boundaries.
- [ ] **E02 — Public service extraction:** narrow dependencies, explicit ownership/failure outcomes, independent model/recovery I/O and ordinary-loop examples. Preserve the existing engine behavior through independent numerical/state oracles.
- [ ] **E03 — Existing-consumer parity:** use frame, SegFormer and MemFlow paths to test managed/manual equivalence, support/tails, sequence gradients/detach, source acknowledgement, worker/prefetch policy, AMP skip, stage/BEST/recovery and post-step failures. Retain lightweight 3D/structured contract fixtures. Do not duplicate existing example projects.
- [ ] **E04 — Teacher/student recipes:** fixed/EMA teachers, trainable projection, frozen-reference input gradients, explicit buffers/QAT mapping, stage rebinding, bounded caches and fresh/model-only versus full/selective recovery. Include real frame integration.
- [ ] **E05 — Episodic adaptation:** observation-only frame adapter, actual consistency updates, full declared reset, private RNG policy, two explicit prediction orders, label-boundary checks, buffer-only behavior and finite budgets.
- [ ] **E06 — Persistent adaptation/continual learning:** ordered carry, bounded replay/delayed labels, reset rules, interrupted recovery and source/state consistency. Qualify separately from episodic behavior; report order-sensitive quality/coverage and retention where meaningful.
- [ ] **E07 — Integrated review:** installed-package/Ruff/strict-typing/runnable-example gates; affected staged/QAT/renderer lifecycle checks; slow opt-in recipes with missing prerequisites reported as skips; independent review and timestamped issue/resolution records.

No implementation checkbox is complete. Reusing existing examples changes the planned workload, not the requirement for new regression evidence. Later per-recipe model selection, objectives, prediction order, trainable subset and scientific quality limits remain explicit choices; none is inferred from a passing mechanics test.
